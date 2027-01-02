# qwen4-fa-probe.ps1 - Meteor Lake / Lunar Lake: where the Qwen4 row-list flash attention spends its time
#
# Builds branch igpu-qsa-fa-probe (measurement only, not for igpu) in D:\a\igpu-faprobe: test-backend-ops and
# llama-bench.
# 1. test-backend-ops perf, FLASH_ATTN_EXT at the Qwen4 prompt shape (head size 256, 2 KV heads x 8, 64 lists of
#    8 tokens, 2048 kept cells per token), q8_0 and f16: lists of 18432 with 2304 / 8448 / 18432 live cells, a list of
#    2304 with 2304 live, and the n_kv-wide mask at 8448 and 33280 cells with 512 tokens
# 2. llama-bench pp512 at depth 8192 and 32768 with the lists (LLAMA_QSA_PROMPT_ROWS=1) and with the mask, -r 1
# GGML_VK_PROBE_FA_LOG=1 prints the path of every new flash attention shape (tile, split, mask_opt, copies).
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\qwen4-fa-probe.ps1  [-Model <file>]
# About 20-30 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "qwen4-fa-probe-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv {
    Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -like "LLAMA_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
$ForkDir = Join-Path $Root "igpu-faprobe"
function Find-Bin([string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $ForkDir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}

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
    git clone --filter=blob:none -b igpu-qsa-fa-probe https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu-qsa-fa-probe 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
Write-Host "building $head"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) +
       "cmake --build build --config Release -j --target test-backend-ops llama-bench"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Qwen4 row-list flash attention probe $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$Tbo   = Find-Bin "test-backend-ops.exe"
$Bench = Find-Bin "llama-bench.exe"
if (-not $Tbo -or -not $Bench) { Log "binaries missing, see build.log"; exit 1 }
Log ""

function Run([string]$exe, [string[]]$a, [hashtable]$vars, [string]$tag) {
    Set-VkEnv $vars
    $a = @($a | ForEach-Object { if ($_ -match '[\s|]') { '"' + $_ + '"' } else { $_ } })
    $o = Join-Path $OutDir ($tag + ".out"); $e = Join-Path $OutDir ($tag + ".log")
    Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -Wait -RedirectStandardOutput $o -RedirectStandardError $e
    Clear-VkEnv
    return ((Get-Content $o -Raw) + "`n" + (Get-Content $e -Raw)) -replace "`r", ""
}

# 1. op perf
Write-Host "test-backend-ops perf"
$t = Run $Tbo @("perf", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT", "-p", "n_keep=2048|kv=33280,nb=512|kv=8448,nb=512") @{ GGML_VK_PROBE_FA_LOG = "1" } "tbo-perf"
Log "## 1. FLASH_ATTN_EXT per call (test-backend-ops perf)"
Log ""
Log "| case | us per call | rate as counted |"
Log "|---|---|---|"
foreach ($m in [regex]::Matches($t, '(?m)^\s*FLASH_ATTN_EXT\((.*?)\):\s*(\d+) runs -\s*([\d\.]+) us/run -(.*)$')) {
    $v = $m.Groups[1].Value
    $short = $v -replace 'hsk=256,hsv=256,', '' -replace 'hs=256,', '' -replace ',prec=f32', '' -replace ',(sinks|max_bias|logit_softcap|permute|kv_view|v_is_view_of_k|n_kv_max|q_head_padding|mask_heads|mask_padded)=[^,]*', ''
    $rate = ($m.Groups[4].Value -replace "\x1b\[[0-9;]*m", "").Trim()
    $rate = ($rate -split ' - ')[-1]
    Log ("| " + $short + " | " + ("{0:N0}" -f [double]$m.Groups[3].Value) + " | " + $rate + " |")
}
Log ""
Log "Paths:"
Log ""
Log '```'
foreach ($m in [regex]::Matches($t, '(?m)^probe-fa .*$')) { Log $m.Value }
Log '```'
Log ""

# 2. the model
if (Test-Path $Model) {
    $Common = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-lzm", "on",
                "-b", "2048", "-ub", "512", "-p", "512", "-n", "0", "-r", "1", "-o", "json")
    Log "## 2. llama-bench pp512 (probe log on, -r 1)"
    Log ""
    Log "| prompts | depth | t/s |"
    Log "|---|---|---|"
    $paths = @()
    foreach ($c in @(@{ N = "lists"; V = @{ LLAMA_QSA_PROMPT_ROWS = "1" } }, @{ N = "mask"; V = @{} })) {
        $vars = @{ GGML_VK_PROBE_FA_LOG = "1"; GGML_VK_EARLY_POOL_MB = "$PoolMB" } + $c.V
        Write-Host ("llama-bench " + $c.N)
        $t = Run $Bench ($Common + @("-d", "8192,32768")) $vars ("bench-" + $c.N)
        $j = Join-Path $OutDir ("bench-" + $c.N + ".out")
        try {
            $raw = Get-Content $j -Raw
            $raw = $raw.Substring($raw.IndexOf('['))
            foreach ($x in ($raw | ConvertFrom-Json)) { Log ("| " + $c.N + " | " + $x.n_depth + " | " + ("{0:N1}" -f $x.avg_ts) + " |") }
        } catch { Log ("| " + $c.N + " | | no result |") }
        foreach ($m in [regex]::Matches($t, '(?m)^probe-fa .*$')) { $paths += ("[" + $c.N + "] " + $m.Value) }
    }
    Log ""
    Log "Paths (model):"
    Log ""
    Log '```'
    foreach ($l in $paths) { Log $l }
    Log '```'
    Log ""
} else { Log "- model not found, part 2 skipped" }
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
