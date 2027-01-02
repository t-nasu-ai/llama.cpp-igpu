# mtl-qsa-rows-min.ps1 - Meteor Lake: Qwen4 with the Xe-LPG row-list kernel (branch igpu-lpg-rows-merge = igpu +
# the kernel + LLAMA_QSA_PROMPT_ROWS=<n>), where prompts should switch to the row lists, and decode on the new kernel
#
# Builds branch igpu-lpg-rows-merge in D:\a\igpu-lpgmerge (llama-bench only). Settings of the same build:
#   mask:    default, prompts with the n_kv-wide mask (the kernel skips blocks no query sees)
#   r16k:    LLAMA_QSA_PROMPT_ROWS=16384, prompts through the lists from 16384 cache cells on
#   lists:   LLAMA_QSA_PROMPT_ROWS=1, prompts always through the lists
#   dec-old: default, and GGML_VK_LPG_FA_ROWS=0 (decode lists on the generic kernel, as igpu today)
# pp512 at depth 8192 / 16384 / 32768 and tg64 at depth 0 / 32768, -b 2048 -ub 512, -fa 1, q8_0 cache, -lm none,
# -lzm on. $Rounds rounds, rotating, -r 1.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-qsa-rows-min.ps1  [-Model <file>]
# About 60-80 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [string]$Depths   = "8192,16384,32768",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-qsa-rows-min-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv {
    Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -like "LLAMA_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }

$ForkDir = Join-Path $Root "igpu-lpgmerge"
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
    git clone --filter=blob:none -b igpu-lpg-rows-merge https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu-lpg-rows-merge 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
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
Log "# Meteor Lake: Qwen4 prompt lists from n cells, decode on the Xe-LPG kernel $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
Log "- llama-bench: $Bench"
Log "- model: $Model"
if (-not $Bench -or -not (Test-Path $Bench)) { Log "llama-bench not found, see build.log"; exit 1 }
if (-not (Test-Path $Model)) { Log "model not found"; exit 1 }
Log ""

$Args0 = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-lzm", "on",
           "-b", "2048", "-ub", "512", "-r", "1", "-o", "json")
$Tests = @(@("-p", "512", "-n", "0", "-d", $Depths), @("-p", "0", "-n", "64", "-d", "0,32768"))
$Cfgs = [ordered]@{ mask = @{}; r16k = @{ LLAMA_QSA_PROMPT_ROWS = "16384" }; lists = @{ LLAMA_QSA_PROMPT_ROWS = "1" }; "dec-old" = @{ GGML_VK_LPG_FA_ROWS = "0" } }
$Res = @{}
for ($i = 0; $i -lt $Rounds; $i++) {
    $names = @($Cfgs.Keys)
    $ord = @(for ($j = 0; $j -lt $names.Count; $j++) { $names[($j + $i) % $names.Count] })
    foreach ($c in $ord) {
        Write-Host ("round " + ($i + 1) + " " + $c)
        foreach ($tst in $Tests) {
            Set-VkEnv (@{ GGML_VK_EARLY_POOL_MB = "$PoolMB" } + $Cfgs[$c])
            $tag = $c + "-r" + ($i + 1) + "-" + $tst[1] + "-" + $tst[3]
            $o = Join-Path $OutDir ($tag + ".json"); $e = Join-Path $OutDir ($tag + ".log")
            $a = @(($Args0 + $tst) | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })
            Start-Process -FilePath $Bench -ArgumentList $a -NoNewWindow -Wait -RedirectStandardOutput $o -RedirectStandardError $e
            Clear-VkEnv
            try {
                $dj = Get-Content $o -Raw -Encoding UTF8 | ConvertFrom-Json
                foreach ($x in $dj) {
                    $key = $c + "|" + $(if ($x.n_prompt -gt 0) { "pp" + $x.n_prompt } else { "tg" + $x.n_gen }) + " d" + $x.n_depth
                    if (-not $Res.ContainsKey($key)) { $Res[$key] = @() }
                    $Res[$key] += @($x.avg_ts)
                }
            } catch { Log ("- " + $tag + ": no result, see " + $e) }
        }
    }
}

Log "## t/s (median of $Rounds rounds)"
Log ""
$names = @($Cfgs.Keys)
Log ("| test | " + ($names -join " | ") + " | r16k / mask | lists / mask |")
Log ("|---" + ("|---" * $names.Count) + "|---|---|")
$TestNames = @(($Depths -split ',' | ForEach-Object { "pp512 d" + $_.Trim() }) + @("tg64 d0", "tg64 d32768"))
foreach ($s in $TestNames) {
    $row = "| " + $s
    foreach ($n in $names) { $v = Median $Res[($n + "|" + $s)]; $row += " | " + $(if ($v) { "{0:N2}" -f $v } else { "-" }) }
    $m0 = Median $Res[("mask|" + $s)]
    foreach ($n in @("r16k", "lists")) { $v = Median $Res[($n + "|" + $s)]; $row += " | " + $(if ($m0 -and $v) { "{0:N3}x" -f ($v / $m0) } else { "-" }) }
    Log ($row + " |")
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
