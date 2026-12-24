# lunar-vs-upstream.ps1 - Lunar Lake: latest upstream vs this fork, the models and tests of the README chart
#
# Three settings, run one after another in every round (order swapped every round), llama-bench -r 1 each:
#   upstream  : upstream's latest build (e.g. the b13685 release, llama-b13685-bin-win-vulkan-x64.zip)
#   fork      : igpu as is
#   fork-xe2off: the same fork build with its Lunar Lake (Xe2) changes turned off by their knobs:
#               GGML_VK_XE2_MMVQ_LEGACY=1 (upstream MMVQ selection and shapes), GGML_VK_XE2_FA_PH2_OLD_SHAPE=1,
#               GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1, GGML_VK_XE_FA_DECODE_MAX_N=8, GGML_VK_GDN_TB=1,
#               GGML_VK_GDN_COPY_V=-1. MXFP4 word loads and the gpt-oss f32 accumulator stay on (no Xe2-only
#               knob for the IQ MMVQ shaders, the Gated DeltaNet variant and the mask skip: they stay too).
# Tests: every model pp512 / tg128 at depth 0 ($Rounds rounds); Qwen3.6 UD-IQ3_S pp512 / tg128 at depth 16384 with
# -fa 1 -ctk q8_0 -ctv q8_0 ($LongRounds rounds). gpt-oss t/s is valid on upstream too (its nan shows in perplexity,
# not in speed). The first run of each build is a warm-up (upstream compiles its shaders at first use).
# Usage (on AC, best performance, the same power mode the whole run):
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-vs-upstream.ps1 -Upstream D:\a\upstream-b13685
# About 70-90 min. Send back the folder as a zip.

param(
    [string]$Upstream = "D:\a\upstream-b13685",
    [string]$Fork     = "D:\a\igpu-latest",
    [string]$ModelDir = "D:\LLM\models",
    [string[]]$Models = @("Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf", "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
                          "Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",
                          "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf", "gpt-oss-20b-UD-Q4_K_XL.gguf"),
    [string]$LongModel = "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
    [int]$Rounds     = 3,
    [int]$LongRounds = 2,
    [int]$Depth      = 16384,
    [switch]$NoXe2Off,
    [switch]$SkipLong
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-vs-upstream-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
$Csv     = Join-Path $OutDir "results.csv"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Find-Bin([string]$dir, [string]$exe) {
    foreach ($d in @("", "build\bin\Release", "Build\bin\Release", "build\bin")) { $p = Join-Path $dir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}
function Mean($v) { if ($v.Count) { ($v | Measure-Object -Average).Average } else { $null } }
function Fmt($v) { if ($v.Count) { "{0:N1} ({1:N1}-{2:N1})" -f (Mean $v), (($v | Measure-Object -Minimum).Minimum), (($v | Measure-Object -Maximum).Maximum) } else { "-" } }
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
$Xe2Off = @{ GGML_VK_XE2_MMVQ_LEGACY = "1"; GGML_VK_XE2_FA_PH2_OLD_SHAPE = "1"; GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT = "1";
            GGML_VK_XE_FA_DECODE_MAX_N = "8"; GGML_VK_GDN_TB = "1"; GGML_VK_GDN_COPY_V = "-1" }
$Cfg = [ordered]@{
    "upstream"    = @{ Bin = (Find-Bin $Upstream "llama-bench.exe"); E = @{} }
    "fork"        = @{ Bin = (Find-Bin $Fork "llama-bench.exe"); E = @{} }
}
if (-not $NoXe2Off) { $Cfg["fork-xe2off"] = @{ Bin = $Cfg["fork"].Bin; E = $Xe2Off } }
foreach ($k in $Cfg.Keys) { if (-not $Cfg[$k].Bin) { Write-Host "llama-bench.exe not found for $k"; exit 1 } }
Push-Location $Fork
$forkHead = git log -1 --format="%h %s"
$forkDirty = @(git status --short --untracked-files=no)
Pop-Location
if ($forkDirty.Count -gt 0) { Write-Host ("local changes in " + $Fork + ": " + ($forkDirty -join ", ") + " - the fork must be igpu as is"); exit 1 }

Log "# Lunar Lake: latest upstream vs llama.cpp-igpu $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- CPU: $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name)"
Log "- power plan: $((powercfg /getactivescheme) -replace '.*\((.*)\).*','$1'), Windows power mode (AC): $(Power-Mode), on AC: $((Get-CimInstance -ClassName BatteryStatus -Namespace root/wmi -ErrorAction SilentlyContinue | Select-Object -First 1).PowerOnline)"
foreach ($k in @("upstream", "fork")) {
    $v = (& $Cfg[$k].Bin --version 2>&1 | Out-String)
    $m = [regex]::Match($v, 'version: [^\r\n]*')
    Log "- $k : $($Cfg[$k].Bin) ($($m.Value))"
}
Log "- fork tree: $forkHead"
if (-not $NoXe2Off) { Log ("- fork-xe2off: " + (($Xe2Off.Keys | Sort-Object | ForEach-Object { $_ + "=" + $Xe2Off[$_] }) -join " ")) }
Log "- rounds: $Rounds at depth 0, $LongRounds at depth $Depth; llama-bench -r 1 per run, order swapped every round"
Log ""
"model,test,setting,round,tps" | Set-Content -Encoding UTF8 $Csv

function Run([string]$cn, [string]$model, [string[]]$extra, [string]$tag, [int]$round, [hashtable]$store) {
    Clear-VkEnv
    foreach ($e in $Cfg[$cn].E.Keys) { Set-Item "Env:$e" $Cfg[$cn].E[$e] }
    $args_ = @("-m", $model, "-ngl", "99", "-r", "1") + $extra
    $exe = $Cfg[$cn].Bin
    $out = & $exe @args_ 2>&1 | Out-String
    Clear-VkEnv
    $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("raw-{0}-{1}-{2}.log" -f ((Split-Path $model -Leaf) -replace '\.gguf$', '' -replace '[^\w\-\.]', '_'), $tag, $cn))
    foreach ($m in [regex]::Matches($out, '\|\s+((?:pp|tg)\d+(?: @ d\d+)?)\s+\|\s+([\d\.]+)')) {
        $test = $m.Groups[1].Value; $tps = [double]$m.Groups[2].Value
        if ($round -ge 0) {
            $key = "$test|$cn"
            if (-not $store.ContainsKey($key)) { $store[$key] = @() }
            $store[$key] += $tps
            "$((Split-Path $model -Leaf)),$test,$cn,$round,$tps" | Add-Content -Encoding UTF8 $Csv
        }
        Write-Host ("  {0} {1} {2}: {3}" -f (Split-Path $model -Leaf), $cn, $test, $tps)
    }
}
function Median($v) { if (-not $v -or -not $v.Count) { return $null }; $s = @($v | Sort-Object); $c = $s.Count; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Cell($v) { if ($v -and $v.Count) { "{0:N1} ({1})" -f (Median $v), (($v | ForEach-Object { "{0:N1}" -f $_ }) -join " ") } else { "-" } }
function Rat($a, $b) { $x = Median $a; $y = Median $b; if ($x -and $y) { "{0:N2}x" -f ($x / $y) } else { "-" } }
function Table([string]$title, [string[]]$models, [string[]]$extra, [string[]]$tests, [int]$rounds, [string]$tag) {
    $names = @($Cfg.Keys)
    $hdr = "| model | test | " + ($names -join " | ") + " | fork / upstream |" + $(if ($names -contains "fork-xe2off") { " fork / fork-xe2off | fork-xe2off / upstream |" } else { "" })
    $sep = "|---|---|" + ("---|" * $names.Count) + "---|" + $(if ($names -contains "fork-xe2off") { "---|---|" } else { "" })
    $rows = @()
    foreach ($n in $models) {
        $p = Join-Path $ModelDir $n
        $st = @{}
        for ($r = 0; $r -lt $rounds; $r++) {
            $ord = @($names)
            if ($r % 2 -eq 1) { [array]::Reverse($ord) }
            foreach ($k in $ord) { Write-Host ("round " + ($r + 1) + " " + $n + " " + $k); Run $k $p $extra $tag $r $st }
        }
        foreach ($t in $tests) {
            $line = "| $n | $t | " + (($names | ForEach-Object { Cell $st["$t|$_"] }) -join " | ") + " | " + (Rat $st["$t|fork"] $st["$t|upstream"]) + " |"
            if ($names -contains "fork-xe2off") { $line += " " + (Rat $st["$t|fork"] $st["$t|fork-xe2off"]) + " | " + (Rat $st["$t|fork-xe2off"] $st["$t|upstream"]) + " |" }
            $rows += $line
        }
    }
    Log $title
    Log ""
    Log $hdr
    Log $sep
    foreach ($l in $rows) { Log $l }
    Log ""
}

$found = @()
foreach ($n in $Models) { if (Test-Path (Join-Path $ModelDir $n)) { $found += $n } else { Log "- $n not found, skipped" } }
if (-not $found.Count) { Log "No models found under $ModelDir"; exit 1 }

Write-Host "warm-up"
$dummy = @{}
foreach ($k in $Cfg.Keys) { Run $k (Join-Path $ModelDir $found[0]) @("-p", "512", "-n", "64") "warmup" -1 $dummy }

Table "## Depth 0 (llama-bench defaults), t/s median (each round)" $found @("-p", "512", "-n", "128") @("pp512", "tg128") $Rounds "d0"
if (-not $SkipLong -and ($found -contains $LongModel)) {
    Table "## Depth $Depth, -fa 1 -ctk q8_0 -ctv q8_0, t/s median (each round)" @($LongModel) @("-p", "512", "-n", "128", "-d", "$Depth", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0") @("pp512 @ d$Depth", "tg128 @ d$Depth") $LongRounds "d$Depth"
}
Clear-VkEnv
Log "Done. Output folder: $OutDir. Send it back as a zip."
