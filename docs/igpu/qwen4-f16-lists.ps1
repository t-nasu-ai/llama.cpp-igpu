# qwen4-f16-lists.ps1 - Lunar Lake: Qwen4 with an f16 KV cache, prompts through the row lists (the Xe decode kernel
# reads f16 row lists directly; a q8_0 cache takes the scalar kernel, 3.2x slower per call in test-backend-ops)
#
# Uses llama-bench of D:\a\igpu-faprobe (qwen4-fa-probe.ps1 built it; igpu 37a18c926 + probes). Three settings:
#   q8 mask:   -ctk q8_0 -ctv q8_0, prompts with the n_kv-wide mask (igpu default)
#   f16 mask:  -ctk f16 -ctv f16, prompts with the mask
#   f16 lists: -ctk f16 -ctv f16, LLAMA_QSA_PROMPT_ROWS=1
# pp512 and tg64 at depth 0 / 8192 / 32768, -b 2048 -ub 512, -fa 1, -lm none, -lzm on. $Rounds rounds, rotating, -r 1.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\qwen4-f16-lists.ps1  [-Model <file>]
# About 30-40 min on Lunar Lake, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [string]$Depths   = "0,8192,32768",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "qwen4-f16-lists-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv {
    Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -eq "LLAMA_KV_ROWS_DISABLE" -or $_.Name -eq "LLAMA_QSA_PROMPT_ROWS" } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }

$ForkDir = Join-Path $Root "igpu-faprobe"
Clear-VkEnv
$head = ""; $code = 0
if (Test-Path (Join-Path $ForkDir ".git")) { Push-Location $ForkDir; $head = git log -1 --format="%h %s"; Pop-Location }
$Bench = $null
foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $ForkDir (Join-Path $d "llama-bench.exe"); if (Test-Path $p) { $Bench = $p; break } }
Log "# Qwen4 f16 cache and row lists $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
Log "- llama-bench: $Bench"
Log "- model: $Model"
if (-not $Bench -or -not (Test-Path $Bench)) { Log "llama-bench not found in $ForkDir (run qwen4-fa-probe.ps1 first)"; exit 1 }
if (-not (Test-Path $Model)) { Log "model not found"; exit 1 }
Log ""

$Args0 = @("-m", $Model, "-ngl", "99", "-fa", "1", "-lm", "none", "-lzm", "on",
           "-b", "2048", "-ub", "512", "-p", "512", "-n", "64", "-d", $Depths, "-r", "1", "-o", "json")
$Cfgs = [ordered]@{ q8mask = @{}; f16mask = @{}; f16lists = @{ LLAMA_QSA_PROMPT_ROWS = "1" } }
$KvArgs = @{ q8mask = @("-ctk", "q8_0", "-ctv", "q8_0"); f16mask = @("-ctk", "f16", "-ctv", "f16"); f16lists = @("-ctk", "f16", "-ctv", "f16") }
$Res = @{}
for ($i = 0; $i -lt $Rounds; $i++) {
    $names = @($Cfgs.Keys)
    $ord = @(for ($j = 0; $j -lt $names.Count; $j++) { $names[($j + $i) % $names.Count] })
    foreach ($c in $ord) {
        Write-Host ("round " + ($i + 1) + " " + $c)
        Set-VkEnv (@{ GGML_VK_EARLY_POOL_MB = "$PoolMB" } + $Cfgs[$c])
        $o = Join-Path $OutDir ($c + "-r" + ($i + 1) + ".json"); $e = Join-Path $OutDir ($c + "-r" + ($i + 1) + ".log")
        $a = @(($Args0 + $KvArgs[$c]) | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })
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
Log "| test | q8_0, mask (igpu) | f16, mask | f16, lists | f16 mask / q8 | f16 lists / q8 |"
Log "|---|---|---|---|---|---|"
foreach ($t in @("pp512", "tg64")) {
    foreach ($d in ($Depths -split ',')) {
        $s = $t + " d" + $d.Trim()
        $a0 = Median $Res[("q8mask|" + $s)]; $a1 = Median $Res[("f16mask|" + $s)]; $a2 = Median $Res[("f16lists|" + $s)]
        $row = "| " + $s
        foreach ($v in @($a0, $a1, $a2)) { $row += " | " + $(if ($v) { "{0:N2}" -f $v } else { "-" }) }
        foreach ($v in @($a1, $a2)) { $row += " | " + $(if ($a0 -and $v) { "{0:N3}x" -f ($v / $a0) } else { "-" }) }
        Log ($row + " |")
    }
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
