# vs-upstream.ps1 - Meteor Lake or Lunar Lake: the fork against upstream's latest release
#
# For the next rebase: upstream now has its own IQ1/IQ2 integer dot MMQ (#34096), Xe2 int8 coopmat matmuls (#35560),
# a GATED_DELTA_NET change (#35618), fused MoE expert kernels (#33745) and the xe_fa prefill for a quantized cache
# (#34246). This shows where the fork is still ahead on each GPU.
#   fork     : D:\a\igpu-rt (built by rebase1-check.ps1, igpu b1bb8a5f0)
#   upstream : the official Windows Vulkan build of b13725 (= upstream 3bc92c891), unzipped to D:\a\upstream-b13725
#              https://github.com/ggml-org/llama.cpp/releases/tag/b13725 , llama-b13725-bin-win-vulkan-x64.zip
# Tests: pp512 / tg128 at depth 0 ($Rounds rounds), pp512 / tg32 at depth 16384 with -fa 1 and a q8_0 cache
# ($LongRounds rounds), alternating, order swapped every round.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\vs-upstream.ps1
# About 1.5-2 hours, on AC power. Send back the result folder as a zip.

param(
    [string]$Fork     = "D:\a\igpu-rt",
    [string]$Upstream = "D:\a\upstream-b13725",
    [string]$ModelDir = "D:\LLM\models",
    [string[]]$Models = @("Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf", "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
                          "Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",
                          "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf", "gpt-oss-20b-UD-Q4_K_XL.gguf"),
    [string[]]$LongModels = @("Qwen3.6-35B-A3B-UD-IQ3_S.gguf", "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf", "gpt-oss-20b-UD-Q4_K_XL.gguf"),
    [int]$Rounds     = 3,
    [int]$LongRounds = 2,
    [int]$Depth      = 16384,
    [switch]$SkipLong
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "vs-upstream-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
$Csv     = Join-Path $OutDir "results.csv"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Find-Bin([string]$dir, [string]$exe) {
    foreach ($d in @("", "build\bin\Release", "build\bin")) { $p = Join-Path $dir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}
function Find-Model([string]$name) {
    $p = Join-Path $ModelDir $name
    if (Test-Path $p) { return $p }
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { return $f.FullName } else { return $null }
}
function Power-Mode {
    $map = @{ "ded574b5-45a0-4f42-8737-46345c09c238" = "best performance"; "00000000-0000-0000-0000-000000000000" = "balanced";
              "961cc777-2547-4f9d-8174-7d86181b8a7a" = "best power efficiency"; "3af9b8d9-7c97-431d-ad78-34a8bfea439f" = "better battery" }
    try {
        $k = Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes" -ErrorAction Stop
        $ac = [string]$k.ActiveOverlayAcPowerScheme
        if ($map.ContainsKey($ac)) { return $map[$ac] } elseif ($ac) { return $ac }
    } catch {}
    return "unknown"
}

Clear-VkEnv
Log "# the fork vs upstream's latest release $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- CPU: $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name)"
Log "- power plan: $((powercfg /getactivescheme) -replace '.*\((.*)\).*','$1'), Windows power mode (AC): $(Power-Mode), on AC: $((Get-CimInstance -ClassName BatteryStatus -Namespace root/wmi -ErrorAction SilentlyContinue | Select-Object -First 1).PowerOnline)"

$Sets = [ordered]@{
    "fork" = @{ Bin = (Find-Bin $Fork "llama-bench.exe"); Dir = $Fork }
    "upstream" = @{ Bin = (Find-Bin $Upstream "llama-bench.exe"); Dir = $Upstream }
}
foreach ($k in $Sets.Keys) {
    if (-not $Sets[$k].Bin) { Log "llama-bench.exe not found for $k"; exit 1 }
    $h = "release build"
    if (Test-Path (Join-Path $Sets[$k].Dir ".git")) { Push-Location $Sets[$k].Dir; $h = git log -1 --format="%h %s"; Pop-Location }
    $v = [regex]::Match((& $Sets[$k].Bin --version 2>&1 | Out-String), 'version: [^\r\n]*').Value
    Log ("- " + $k + " : " + $Sets[$k].Bin + ", " + $h + " (" + $v + ")")
}
Log ""

"model,test,setting,round,value" | Set-Content -Encoding UTF8 $Csv
function Run([string]$cn, [string]$model, [string[]]$extra, [string]$tag, [int]$round, [hashtable]$store) {
    Clear-VkEnv
    $a = @("-m", $model, "-ngl", "99", "-r", "1") + $extra
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $out = & $Sets[$cn].Bin @a 2>&1 | Out-String
    $sw.Stop()
    $short = (Split-Path $model -Leaf) -replace '\.gguf$', '' -replace '[^\w\-\.]', '_'
    $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("raw-{0}-{1}-{2}.log" -f $short, $tag, $cn))
    $res = @{ "wall s" = $sw.Elapsed.TotalSeconds }
    foreach ($m in [regex]::Matches($out, '\|\s+((?:pp|tg)\d+(?: @ d\d+)?)\s+\|\s+([\d\.]+)')) { $res[$m.Groups[1].Value] = [double]$m.Groups[2].Value }
    foreach ($test in $res.Keys) {
        $key = "$test|$cn"
        if (-not $store.ContainsKey($key)) { $store[$key] = @() }
        $store[$key] += $res[$test]
        "$((Split-Path $model -Leaf)),$test,$cn,$round,$($res[$test])" | Add-Content -Encoding UTF8 $Csv
        Write-Host ("  {0} {1} {2}: {3:N1}" -f (Split-Path $model -Leaf), $cn, $test, $res[$test])
    }
}
function Median($v) { if (-not $v -or -not $v.Count) { return $null }; $s = @($v | Sort-Object); $c = $s.Count; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Cell($v) { if ($v -and $v.Count) { "{0:N1} ({1})" -f (Median $v), (($v | ForEach-Object { "{0:N1}" -f $_ }) -join " ") } else { "-" } }
function Rat($a, $b) { $x = Median $a; $y = Median $b; if ($x -and $y) { "{0:N2}x" -f ($x / $y) } else { "-" } }
function Table([string]$title, [string[]]$models, [string[]]$extra, [string[]]$tests, [int]$rounds, [string]$tag) {
    $rows = @()
    foreach ($p in $models) {
        $st = @{}
        for ($r = 0; $r -lt $rounds; $r++) {
            $ord = @("fork", "upstream")
            if ($r % 2 -eq 1) { [array]::Reverse($ord) }
            foreach ($k in $ord) { Write-Host ("round " + ($r + 1) + " " + (Split-Path $p -Leaf) + " " + $k); Run $k $p $extra $tag $r $st }
        }
        foreach ($t in $tests) {
            $rows += "| $(Split-Path $p -Leaf) | $t | " + (Cell $st["$t|fork"]) + " | " + (Cell $st["$t|upstream"]) + " | " + (Rat $st["$t|upstream"] $st["$t|fork"]) + " |"
        }
    }
    Log $title
    Log ""
    Log "| model | test | fork | upstream | upstream / fork |"
    Log "|---|---|---|---|---|"
    foreach ($l in $rows) { Log $l }
    Log ""
}

$found = @()
foreach ($n in $Models) { $p = Find-Model $n; if ($p) { $found += $p } else { Log "- $n not found, skipped" } }
if (-not $found.Count) { Log "No models found under $ModelDir"; exit 1 }

Table "## Depth 0 (llama-bench defaults), t/s median (each round)" $found @("-p", "512", "-n", "128") @("pp512", "tg128") $Rounds "d0"
if (-not $SkipLong) {
    $lm = @()
    foreach ($n in $LongModels) { $p = Find-Model $n; if ($p) { $lm += $p } }
    if ($lm.Count) {
        Table "## Depth $Depth, -fa 1 -ctk q8_0 -ctv q8_0, t/s median (each round)" $lm @("-p", "512", "-n", "32", "-d", "$Depth", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0") @("pp512 @ d$Depth", "tg32 @ d$Depth") $LongRounds "d$Depth"
    }
}
Clear-VkEnv
Log "Done. Output folder: $OutDir. Send it back as a zip."
