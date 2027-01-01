# qwen4-kvrows.ps1 - Meteor Lake / Lunar Lake: Qwen4 attention over K/V row lists (QSA, since the rebase onto
# b13725) against the n_kv-wide mask of the older builds (LLAMA_KV_ROWS_DISABLE=1)
#
# No build: uses llama-bench of D:\a\igpu-main (if built) or of the newest release in D:\a\rel (-Bench to choose).
# pp512 and tg64 at depth 0 / 8192 / 32768, -b 2048 -ub 512, -fa 1, q8_0 cache, -lm none, -lzm on.
# $Rounds rounds, the two settings in alternating order, -r 1. Each depth first fills its tokens.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\qwen4-kvrows.ps1  [-Model <file>] [-Bench <llama-bench.exe>]
# About 30-40 min on Meteor Lake, less on Lunar Lake, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [string]$Bench    = "",
    [string]$Depths   = "0,8192,32768",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "qwen4-kvrows-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv {
    Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -eq "LLAMA_KV_ROWS_DISABLE" } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }

Clear-VkEnv
if (-not $Bench) {
    foreach ($d in @("igpu-main\build\bin\Release", "igpu-main\build\bin")) {
        $p = Join-Path $Root (Join-Path $d "llama-bench.exe"); if (Test-Path $p) { $Bench = $p; break }
    }
}
if (-not $Bench) {
    $rel = Get-ChildItem (Join-Path $Root "rel") -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    if ($rel) { $f = Get-ChildItem $rel.FullName -Filter llama-bench.exe -Recurse | Select-Object -First 1; if ($f) { $Bench = $f.FullName } }
}
Log "# Qwen4 attention: row lists against the n_kv-wide mask $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- llama-bench: $Bench"
Log "- model: $Model"
if (-not $Bench -or -not (Test-Path $Bench)) { Log "llama-bench not found (-Bench)"; exit 1 }
if (-not (Test-Path $Model)) { Log "model not found"; exit 1 }
Log ""

$Args0 = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-lzm", "on",
           "-b", "2048", "-ub", "512", "-p", "512", "-n", "64", "-d", $Depths, "-r", "1", "-o", "json")
$Cfgs = [ordered]@{ rows = @{}; dense = @{ LLAMA_KV_ROWS_DISABLE = "1" } }
$Res = @{}
for ($i = 0; $i -lt $Rounds; $i++) {
    $ord = $(if ($i % 2) { @("dense", "rows") } else { @("rows", "dense") })
    foreach ($c in $ord) {
        Write-Host ("round " + ($i + 1) + " " + $c)
        Set-VkEnv (@{ GGML_VK_EARLY_POOL_MB = "$PoolMB" } + $Cfgs[$c])
        $o = Join-Path $OutDir ($c + "-r" + ($i + 1) + ".json"); $e = Join-Path $OutDir ($c + "-r" + ($i + 1) + ".log")
        $a = @($Args0 | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })
        Start-Process -FilePath $Bench -ArgumentList $a -NoNewWindow -Wait -RedirectStandardOutput $o -RedirectStandardError $e
        Clear-VkEnv
        try {
            $dj = Get-Content $o -Raw -Encoding UTF8 | ConvertFrom-Json
            foreach ($x in $dj) {
                $key = $c + "|" + $(if ($x.n_prompt -gt 0) { "pp" + $x.n_prompt } else { "tg" + $x.n_gen }) + " d" + $x.n_depth
                if (-not $Res.ContainsKey($key)) { $Res[$key] = @() }
                $Res[$key] += @($x.avg_ts)
            }
        } catch { Log ("- " + $c + " round " + ($i + 1) + ": no result, see " + $e) }
    }
}

Log "## t/s (median of $Rounds rounds)"
Log ""
Log "| test | row lists (now) | n_kv-wide mask (LLAMA_KV_ROWS_DISABLE=1) | mask / rows |"
Log "|---|---|---|---|"
foreach ($t in @("pp512", "tg64")) {
    foreach ($d in ($Depths -split ',')) {
        $s = $t + " d" + $d.Trim()
        $a0 = Median $Res[("rows|" + $s)]; $a1 = Median $Res[("dense|" + $s)]
        Log ("| " + $s + " | " + $(if ($a0) { "{0:N2}" -f $a0 } else { "-" }) + " | " + $(if ($a1) { "{0:N2}" -f $a1 } else { "-" }) + " | " +
             $(if ($a0 -and $a1) { "{0:N3}x" -f ($a1 / $a0) } else { "-" }) + " |")
    }
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
