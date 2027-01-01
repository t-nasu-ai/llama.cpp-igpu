# qwen4-qsa-mask.ps1 - Meteor Lake / Lunar Lake: Qwen4 prompts with the n_kv-wide mask, decode with the K/V row
# lists (branch igpu-qsa-prompt-mask)
#
# Builds branch igpu-qsa-prompt-mask in D:\a\igpu-qsa (llama-bench only). Three settings of the same build:
#   rows:  LLAMA_QSA_PROMPT_ROWS=1, the lists for prompts too (igpu today)
#   new:   the branch default, the mask for prompts, the lists for decode
#   mask:  LLAMA_KV_ROWS_DISABLE=1, the mask for both (the builds up to b13418)
# pp512 and tg64 at depth 0 / 8192 / 32768, -b 2048 -ub 512, -fa 1, q8_0 cache, -lm none, -lzm on.
# $Rounds rounds, the settings in rotating order, -r 1. Each depth first fills its tokens.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\qwen4-qsa-mask.ps1  [-Model <file>]
# About 45-60 min on Meteor Lake, less on Lunar Lake, plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [string]$Depths   = "0,8192,32768",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "qwen4-qsa-mask-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv {
    Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -eq "LLAMA_KV_ROWS_DISABLE" -or $_.Name -eq "LLAMA_QSA_PROMPT_ROWS" } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }

$ForkDir = Join-Path $Root "igpu-qsa"
$VcVars = $null
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $vsw = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vsw) {
        $vs = & $vsw -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) { $p = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"; if (Test-Path $p) { $VcVars = $p } }
    }
}
Clear-VkEnv
$GitLog = Join-Path $OutDir "git.log"
if (-not (Test-Path (Join-Path $ForkDir ".git"))) {
    git clone --filter=blob:none -b igpu-qsa-prompt-mask https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu-qsa-prompt-mask 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
Write-Host "building $head"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target llama-bench"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location
$Bench = $null
foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $ForkDir (Join-Path $d "llama-bench.exe"); if (Test-Path $p) { $Bench = $p; break } }
Log "# Qwen4 prompts with the n_kv-wide mask $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
Log "- llama-bench: $Bench"
Log "- model: $Model"
if (-not $Bench -or -not (Test-Path $Bench)) { Log "llama-bench not found, see build.log"; exit 1 }
if (-not (Test-Path $Model)) { Log "model not found"; exit 1 }
Log ""

$Args0 = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-lzm", "on",
           "-b", "2048", "-ub", "512", "-p", "512", "-n", "64", "-d", $Depths, "-r", "1", "-o", "json")
$Cfgs = [ordered]@{ rows = @{ LLAMA_QSA_PROMPT_ROWS = "1" }; new = @{}; mask = @{ LLAMA_KV_ROWS_DISABLE = "1" } }
$Res = @{}
for ($i = 0; $i -lt $Rounds; $i++) {
    $names = @($Cfgs.Keys)
    $ord = @(for ($j = 0; $j -lt $names.Count; $j++) { $names[($j + $i) % $names.Count] })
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
Log "| test | rows (igpu today) | new (branch) | mask (up to b13418) | new / rows | mask / rows |"
Log "|---|---|---|---|---|---|"
foreach ($t in @("pp512", "tg64")) {
    foreach ($d in ($Depths -split ',')) {
        $s = $t + " d" + $d.Trim()
        $a0 = Median $Res[("rows|" + $s)]; $a1 = Median $Res[("new|" + $s)]; $a2 = Median $Res[("mask|" + $s)]
        $row = "| " + $s
        foreach ($v in @($a0, $a1, $a2)) { $row += " | " + $(if ($v) { "{0:N2}" -f $v } else { "-" }) }
        foreach ($v in @($a1, $a2)) { $row += " | " + $(if ($a0 -and $v) { "{0:N3}x" -f ($v / $a0) } else { "-" }) }
        Log ($row + " |")
    }
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
