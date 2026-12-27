# mtl-rt-qwen.ps1 - Meteor Lake: is Qwen3.6 IQ3_S pp512 at depth 16384 slower after the runtime shader compile?
#
# rebase1-check gave 0.93x (new 200.5 209.9, old 218.8 222.4). The new build compiles the shaders with the shaderc
# built from source instead of the Vulkan SDK's glslc, so one shader may have come out slower.
#   Part 1  pp512 at depth 16384, -fa 1 -ctk q8_0 -ctv q8_0, old and new alternating, $Rounds rounds, no perf logger
#   Part 2  the same once each with GGML_VK_PERF_LOGGER=1: per-op times of the last graph (raw logs perf-*.log)
# Uses the builds from rebase1-check.ps1 (D:\a\igpu-latest = old, D:\a\igpu-rt = new).
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-rt-qwen.ps1
# About 40 min, on AC power. Send back the result folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [string]$Model    = "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
    [int]$Rounds      = 4,
    [int]$Depth       = 16384
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-rt-qwen-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Find-Bin([string]$dir, [string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $dir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }

Clear-VkEnv
$Sets = [ordered]@{
    "old" = @{ Bin = (Find-Bin (Join-Path $Root "igpu-latest") "llama-bench.exe"); Dir = (Join-Path $Root "igpu-latest") }
    "new" = @{ Bin = (Find-Bin (Join-Path $Root "igpu-rt") "llama-bench.exe"); Dir = (Join-Path $Root "igpu-rt") }
}
$mp = Join-Path $ModelDir $Model
if (-not (Test-Path $mp)) { $f = Get-ChildItem -Path $ModelDir -Filter $Model -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1; if ($f) { $mp = $f.FullName } }
if (-not (Test-Path $mp)) { Write-Host "$Model not found under $ModelDir"; exit 1 }

Log "# Meteor Lake: Qwen3.6 IQ3_S pp512 at depth $Depth, before and after the runtime shader compile $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
foreach ($k in $Sets.Keys) {
    if (-not $Sets[$k].Bin) { Log "llama-bench.exe not found for $k"; exit 1 }
    Push-Location $Sets[$k].Dir
    $h = git log -1 --format="%h %s"
    Pop-Location
    Log "- $k : $h"
}
Log ""

$bargs = @("-m", $mp, "-ngl", "99", "-r", "1", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-d", "$Depth", "-p", "512", "-n", "0")
$st = @{ "old" = @(); "new" = @() }
for ($r = 0; $r -lt $Rounds; $r++) {
    $ord = @("old", "new")
    if ($r % 2 -eq 1) { [array]::Reverse($ord) }
    foreach ($k in $ord) {
        Write-Host ("round " + ($r + 1) + " " + $k)
        Clear-VkEnv
        $out = & $Sets[$k].Bin @bargs 2>&1 | Out-String
        $out | Add-Content -Encoding UTF8 (Join-Path $OutDir "raw-$k.log")
        $m = [regex]::Match($out, '\|\s+pp512 @ d\d+\s+\|\s+([\d\.]+)')
        if ($m.Success) { $st[$k] += [double]$m.Groups[1].Value; Write-Host ("  " + $m.Groups[1].Value) }
    }
}
Log "## Part 1: pp512 @ d$Depth, t/s"
Log ""
Log "| | median | rounds |"
Log "|---|---|---|"
foreach ($k in @("old", "new")) { Log ("| " + $k + " | " + ("{0:N1}" -f (Median $st[$k])) + " | " + (($st[$k] | ForEach-Object { "{0:N1}" -f $_ }) -join " ") + " |") }
if ((Median $st["old"]) -and (Median $st["new"])) { Log ("- new / old: {0:N3}x" -f ((Median $st["new"]) / (Median $st["old"]))) }
Log ""

Log "## Part 2: perf logger, last graph (raw logs perf-old.log, perf-new.log)"
Log ""
foreach ($k in @("old", "new")) {
    Write-Host ("perf " + $k)
    Clear-VkEnv
    $env:GGML_VK_PERF_LOGGER = "1"
    $out = & $Sets[$k].Bin @bargs 2>&1 | Out-String -Width 8192
    Clear-VkEnv
    $out | Set-Content -Encoding UTF8 (Join-Path $OutDir "perf-$k.log")
    $blocks = $out -split "Vulkan Timings:"
    $tm = [regex]::Match($blocks[$blocks.Count - 1], 'Total time: ([\d\.e\+]+) us')
    Log ("- " + $k + ": total " + $(if ($tm.Success) { "{0:N0} us" -f [double]$tm.Groups[1].Value } else { "-" }))
}
Log ""
Log "Done. Output folder: $OutDir. Send it back as a zip."
