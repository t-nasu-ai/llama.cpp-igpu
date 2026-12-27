# next-ops.ps1 - Meteor Lake or Lunar Lake: the rows of rebase2-check that came out slower with igpu-next
#
#   Meteor Lake: gpt-oss tg32 at depth 16384 (0.92x) and pp512 at depth 0 (0.96x)
#   Lunar Lake : Gemma-4 pp512 at depth 0 (0.96x)
# For each: old and new alternating, $Rounds rounds, no perf logger; then once each with GGML_VK_PERF_LOGGER=1 (per-op
# times of the last graph, raw logs perf-*.log). Uses the builds from rebase2-check.ps1 (D:\a\igpu-rt = old,
# D:\a\igpu-next = new).
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\next-ops.ps1
# About 40-60 min, on AC power. Send back the result folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 4
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "next-ops-$Stamp"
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
    "old" = @{ Bin = (Find-Bin (Join-Path $Root "igpu-rt") "llama-bench.exe"); Dir = (Join-Path $Root "igpu-rt") }
    "new" = @{ Bin = (Find-Bin (Join-Path $Root "igpu-next") "llama-bench.exe"); Dir = (Join-Path $Root "igpu-next") }
}
function Find-Model([string]$name) {
    $p = Join-Path $ModelDir $name
    if (Test-Path $p) { return $p }
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { return $f.FullName } else { return $null }
}
Log "# igpu-next vs igpu-rt, the slower rows $Stamp"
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

$Q8 = @("-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0")
if ($gpu.Name -like "*140V*" -or $gpu.Name -like "*130V*") {
    $Cases = @(
        @{ Title = "Gemma-4 pp512, depth 0"; Model = "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf"; Args = @("-p", "512", "-n", "0"); Test = "pp512"; Tag = "gemma-pp512" }
    )
} else {
    $Cases = @(
        @{ Title = "gpt-oss tg32, depth 16384, q8_0 cache"; Model = "gpt-oss-20b-UD-Q4_K_XL.gguf"; Args = @("-p", "0", "-n", "32", "-d", "16384") + $Q8; Test = "tg32 @ d16384"; Tag = "oss-tg32-d16k" },
        @{ Title = "gpt-oss pp512, depth 0"; Model = "gpt-oss-20b-UD-Q4_K_XL.gguf"; Args = @("-p", "512", "-n", "0"); Test = "pp512"; Tag = "oss-pp512" }
    )
}
foreach ($c in $Cases) {
    $mp = Find-Model $c.Model
    if (-not $mp) { Log ("- " + $c.Model + " not found, skipped"); continue }
    $bargs = @("-m", $mp, "-ngl", "99", "-r", "1") + $c.Args
    $rx = '\|\s+' + [regex]::Escape($c.Test) + '\s+\|\s+([\d\.]+)'
    $st = @{ "old" = @(); "new" = @() }
    for ($r = 0; $r -lt $Rounds; $r++) {
        $ord = @("old", "new")
        if ($r % 2 -eq 1) { [array]::Reverse($ord) }
        foreach ($k in $ord) {
            Write-Host ($c.Tag + " round " + ($r + 1) + " " + $k)
            Clear-VkEnv
            $out = & $Sets[$k].Bin @bargs 2>&1 | Out-String
            $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("raw-" + $c.Tag + "-" + $k + ".log"))
            $m = [regex]::Match($out, $rx)
            if ($m.Success) { $st[$k] += [double]$m.Groups[1].Value; Write-Host ("  " + $m.Groups[1].Value) }
        }
    }
    Log ("## " + $c.Title + ", t/s")
    Log ""
    Log "| | median | rounds |"
    Log "|---|---|---|"
    foreach ($k in @("old", "new")) { Log ("| " + $k + " | " + ("{0:N1}" -f (Median $st[$k])) + " | " + (($st[$k] | ForEach-Object { "{0:N1}" -f $_ }) -join " ") + " |") }
    if ((Median $st["old"]) -and (Median $st["new"])) { Log ("- new / old: {0:N3}x" -f ((Median $st["new"]) / (Median $st["old"]))) }
    Log ""
    foreach ($k in @("old", "new")) {
        Write-Host ($c.Tag + " perf " + $k)
        Clear-VkEnv
        $env:GGML_VK_PERF_LOGGER = "1"
        $out = & $Sets[$k].Bin @bargs 2>&1 | Out-String -Width 8192
        Clear-VkEnv
        $out | Set-Content -Encoding UTF8 (Join-Path $OutDir ("perf-" + $c.Tag + "-" + $k + ".log"))
    }
}
Log ""
Log "Done. Output folder: $OutDir. Send it back as a zip."
