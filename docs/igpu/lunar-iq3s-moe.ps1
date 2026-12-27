# lunar-iq3s-moe.ps1 - Lunar Lake: Gemma-4 pp512, the IQ3_S MoE gate_up matmul old vs new, with the MMQ ID knobs
#
# next-ops.ps1 showed Gemma-4 26B-A4B pp512 0.967x on igpu-next, and in the perf logger only the IQ3_S MoE gate_up
# matmul (MUL_MAT_ID iq3_s m=1408, integer dot MMQ) slower, 6962 -> 8130 us per call. This runs old and new with:
#   default
#   ksg32 : GGML_VK_MMQID_K_SG=32      (MoE MMQ for K-quants / IQ1-IQ3 at subgroup size 32 instead of 16)
#   bk2   : GGML_VK_MMQID_BK=2         (2 K blocks per shared memory load)
#   w8    : GGML_VK_MMQID_REG=1 GGML_VK_MMQID_W8_MIN_ROWS=16 (IQ3_S converted to int8, then the register matmul)
# t/s: all settings alternating, $Rounds rounds, no perf logger. Then once each with GGML_VK_PERF_LOGGER=1, the
# per-call time of the IQ3_S and IQ4_NL MoE matmuls (last graph). Uses the builds from rebase2-check.ps1
# (D:\a\igpu-rt = old, D:\a\igpu-next = new).
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-iq3s-moe.ps1
# About 25-35 min, on AC power. Send back the result folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 3
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-iq3s-moe-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Find-Bin([string]$dir, [string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $dir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Find-Model([string]$name) {
    $p = Join-Path $ModelDir $name
    if (Test-Path $p) { return $p }
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { return $f.FullName } else { return $null }
}

Clear-VkEnv
$Builds = [ordered]@{
    "old" = @{ Bin = (Find-Bin (Join-Path $Root "igpu-rt") "llama-bench.exe"); Dir = (Join-Path $Root "igpu-rt") }
    "new" = @{ Bin = (Find-Bin (Join-Path $Root "igpu-next") "llama-bench.exe"); Dir = (Join-Path $Root "igpu-next") }
}
$Knobs = [ordered]@{
    "default" = @{}
    "ksg32"   = @{ "GGML_VK_MMQID_K_SG" = "32" }
    "bk2"     = @{ "GGML_VK_MMQID_BK" = "2" }
    "w8"      = @{ "GGML_VK_MMQID_REG" = "1"; "GGML_VK_MMQID_W8_MIN_ROWS" = "16" }
}

Log "# Lunar Lake, Gemma-4 pp512, IQ3_S MoE matmul with the MMQ ID knobs $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
foreach ($b in $Builds.Keys) {
    if (-not $Builds[$b].Bin) { Log "llama-bench.exe not found for $b"; exit 1 }
    Push-Location $Builds[$b].Dir
    $h = git log -1 --format="%h %s"
    Pop-Location
    Log "- $b : $h"
}
foreach ($k in $Knobs.Keys) {
    $e = ($Knobs[$k].Keys | ForEach-Object { $_ + "=" + $Knobs[$k][$_] }) -join " "
    if (-not $e) { $e = "(no GGML_VK_* set)" }
    Log "- $k : $e"
}
Log ""

$mp = Find-Model "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf"
if (-not $mp) { Log "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf not found"; exit 1 }
$bargs = @("-m", $mp, "-ngl", "99", "-r", "1", "-p", "512", "-n", "0")
$rx = '\|\s+pp512\s+\|\s+([\d\.]+)'

$Runs = @()
foreach ($k in $Knobs.Keys) { foreach ($b in $Builds.Keys) { $Runs += ,@($b, $k) } }
$st = @{}
foreach ($r in $Runs) { $st[$r[0] + "/" + $r[1]] = @() }

function Set-Knob([string]$k) {
    Clear-VkEnv
    foreach ($n in $Knobs[$k].Keys) { Set-Item -Path ("Env:" + $n) -Value $Knobs[$k][$n] }
}

for ($i = 0; $i -lt $Rounds; $i++) {
    $ord = @($Runs)
    if ($i % 2 -eq 1) { [array]::Reverse($ord) }
    foreach ($r in $ord) {
        $key = $r[0] + "/" + $r[1]
        Write-Host ("round " + ($i + 1) + " " + $key)
        Set-Knob $r[1]
        $out = & $Builds[$r[0]].Bin @bargs 2>&1 | Out-String
        Clear-VkEnv
        $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("raw-" + $r[0] + "-" + $r[1] + ".log"))
        $m = [regex]::Match($out, $rx)
        if ($m.Success) { $st[$key] += [double]$m.Groups[1].Value; Write-Host ("  " + $m.Groups[1].Value) }
        else { Write-Host "  no result" }
    }
}

Log "## pp512 t/s, median (each round)"
Log ""
Log "| setting | old | new | new / old | new / old default |"
Log "|---|---|---|---|---|"
$base = Median $st["old/default"]
foreach ($k in $Knobs.Keys) {
    $o = Median $st["old/" + $k]; $n = Median $st["new/" + $k]
    $fo = ($st["old/" + $k] | ForEach-Object { "{0:N1}" -f $_ }) -join " "
    $fn = ($st["new/" + $k] | ForEach-Object { "{0:N1}" -f $_ }) -join " "
    $r1 = if ($o -and $n) { "{0:N3}x" -f ($n / $o) } else { "" }
    $r2 = if ($base -and $n) { "{0:N3}x" -f ($n / $base) } else { "" }
    Log ("| " + $k + " | " + ("{0:N1}" -f $o) + " (" + $fo + ") | " + ("{0:N1}" -f $n) + " (" + $fn + ") | " + $r1 + " | " + $r2 + " |")
}
Log ""

# per-call us of an op from the last perf logger block
function Op-Us([string]$text, [string]$pat) {
    $ms = [regex]::Matches($text, [regex]::Escape($pat) + '[^\r\n]*?:\s+(\d+) x ([\d\.]+) us')
    if ($ms.Count -eq 0) { return $null }
    return [double]$ms[$ms.Count - 1].Groups[2].Value
}
Log "## perf logger, us per call (last graph)"
Log ""
Log "| setting | build | MoE IQ3_S gate_up | MoE IQ4_NL down | pp512 t/s (slowed by the logger) |"
Log "|---|---|---|---|---|"
foreach ($r in $Runs) {
    Write-Host ("perf " + $r[0] + "/" + $r[1])
    Set-Knob $r[1]
    $env:GGML_VK_PERF_LOGGER = "1"
    $out = & $Builds[$r[0]].Bin @bargs 2>&1 | Out-String -Width 8192
    Clear-VkEnv
    $out | Set-Content -Encoding UTF8 (Join-Path $OutDir ("perf-" + $r[0] + "-" + $r[1] + ".log"))
    $a = Op-Us $out "MUL_MAT_ID iq3_s m=1408"
    $d = Op-Us $out "MUL_MAT_ID iq4_nl m=2816"
    $m = [regex]::Match($out, $rx)
    $t = if ($m.Success) { $m.Groups[1].Value } else { "" }
    $fa = if ($a) { "{0:N0}" -f $a } else { "-" }
    $fd = if ($d) { "{0:N0}" -f $d } else { "-" }
    Log ("| " + $r[1] + " | " + $r[0] + " | " + $fa + " | " + $fd + " | " + $t + " |")
}
Log ""
Log "Done. Output folder: $OutDir. Send it back as a zip."
