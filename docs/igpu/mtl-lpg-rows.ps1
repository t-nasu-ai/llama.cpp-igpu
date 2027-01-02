# mtl-lpg-rows.ps1 - Meteor Lake: Qwen4 row-list attention on the Xe-LPG kernel (branch igpu-lpg-rows)
#
# Builds branch igpu-lpg-rows in D:\a\igpu-lpgrows: flash_attn_lpg.comp reads the K/V row lists and skips blocks
# of 64 keys that no query of a workgroup sees (the mask path gets the skip too). Test branch, not for igpu.
# 1. test-backend-ops perf at the Qwen4 prompt shape (as qwen4-fa-probe.ps1), the new kernel against
#    GGML_VK_LPG_FA_ROWS=0 (the generic kernel)
# 2. llama-bench pp512 at depth 8192 / 32768 and tg64 at depth 32768, -r 1, $Rounds rounds rotating:
#      lists:     LLAMA_QSA_PROMPT_ROWS=1, prompts through the lists on the new kernel
#      mask:      igpu default, prompts with the mask (the kernel now skips blocks)
#      lists-old: LLAMA_QSA_PROMPT_ROWS=1 and GGML_VK_LPG_FA_ROWS=0
#      mask-old:  the build of qwen4-fa-probe.ps1 in D:\a\igpu-faprobe (no block skip), if it is there
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-lpg-rows.ps1  [-Model <file>]
# About 40-50 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-lpg-rows-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv {
    Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -like "LLAMA_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
$ForkDir = Join-Path $Root "igpu-lpgrows"
$OldBench = Join-Path $Root "igpu-faprobe\build\bin\Release\llama-bench.exe"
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
    git clone --filter=blob:none -b igpu-lpg-rows https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu-lpg-rows 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
Write-Host "building $head"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) +
       "cmake --build build --config Release -j --target test-backend-ops llama-bench"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Meteor Lake: row lists on the Xe-LPG kernel $Stamp"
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
$Filter = "n_keep=2048|kv=33280,nb=512|kv=8448,nb=512"
$Perf = [ordered]@{}
foreach ($c in @(@{ N = "new"; V = @{} }, @{ N = "generic"; V = @{ GGML_VK_LPG_FA_ROWS = "0" } })) {
    Write-Host ("test-backend-ops perf " + $c.N)
    $t = Run $Tbo @("perf", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT", "-p", $Filter) (@{ GGML_VK_PROBE_FA_LOG = "1" } + $c.V) ("tbo-" + $c.N)
    foreach ($m in [regex]::Matches($t, '(?m)^\s*FLASH_ATTN_EXT\((.*?)\):\s*(\d+) runs -\s*([\d\.]+) us/run')) {
        $v = $m.Groups[1].Value -replace 'hsk=256,hsv=256,', '' -replace 'hs=256,', '' -replace ',prec=f32', '' -replace ',(sinks|max_bias|logit_softcap|permute|kv_view|v_is_view_of_k|n_kv_max|q_head_padding|mask_heads|mask_padded)=[^,]*', ''
        if (-not $Perf.Contains($v)) { $Perf[$v] = @{} }
        $Perf[$v][$c.N] = [double]$m.Groups[3].Value
    }
    Log ("Paths, " + $c.N + ":")
    Log ""
    Log '```'
    foreach ($m in [regex]::Matches($t, '(?m)^probe-fa .*$')) { Log $m.Value }
    Log '```'
    Log ""
}
Log "## 1. FLASH_ATTN_EXT per call, us (test-backend-ops perf)"
Log ""
Log "| case | new kernel | generic (GGML_VK_LPG_FA_ROWS=0) | generic / new |"
Log "|---|---|---|---|"
foreach ($k in $Perf.Keys) {
    $a = $Perf[$k]["new"]; $g = $Perf[$k]["generic"]
    Log ("| " + $k + " | " + $(if ($a) { "{0:N0}" -f $a } else { "-" }) + " | " + $(if ($g) { "{0:N0}" -f $g } else { "-" }) + " | " +
         $(if ($a -and $g) { "{0:N2}x" -f ($g / $a) } else { "-" }) + " |")
}
Log ""

# 2. the model
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
if (Test-Path $Model) {
    $Common = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-lzm", "on",
                "-b", "2048", "-ub", "512", "-r", "1", "-o", "json")
    $Cfgs = [ordered]@{
        lists       = @{ Exe = $Bench; V = @{ LLAMA_QSA_PROMPT_ROWS = "1" } }
        mask        = @{ Exe = $Bench; V = @{} }
        "lists-old" = @{ Exe = $Bench; V = @{ LLAMA_QSA_PROMPT_ROWS = "1"; GGML_VK_LPG_FA_ROWS = "0" } }
    }
    if (Test-Path $OldBench) { $Cfgs["mask-old"] = @{ Exe = $OldBench; V = @{} } }
    $Res = @{}
    $names = @($Cfgs.Keys)
    for ($i = 0; $i -lt $Rounds; $i++) {
        $ord = @(for ($j = 0; $j -lt $names.Count; $j++) { $names[($j + $i) % $names.Count] })
        foreach ($n in $ord) {
            Write-Host ("round " + ($i + 1) + " " + $n)
            $vars = @{ GGML_VK_EARLY_POOL_MB = "$PoolMB" } + $Cfgs[$n].V
            foreach ($tst in @(@("-p", "512", "-n", "0", "-d", "8192,32768"), @("-p", "0", "-n", "64", "-d", "32768"))) {
                $tag = "bench-" + $n + "-r" + ($i + 1) + "-" + $tst[1] + "-" + $tst[3]
                $null = Run $Cfgs[$n].Exe ($Common + $tst) $vars $tag
                try {
                    $raw = Get-Content (Join-Path $OutDir ($tag + ".out")) -Raw
                    $raw = $raw.Substring($raw.IndexOf('['))
                    foreach ($x in ($raw | ConvertFrom-Json)) {
                        $key = $n + "|" + $(if ($x.n_prompt -gt 0) { "pp" + $x.n_prompt } else { "tg" + $x.n_gen }) + " d" + $x.n_depth
                        if (-not $Res.ContainsKey($key)) { $Res[$key] = @() }
                        $Res[$key] += @($x.avg_ts)
                    }
                } catch { Log ("- " + $tag + ": no result") }
            }
        }
    }
    Log "## 2. llama-bench t/s (median of $Rounds rounds, -r 1)"
    Log ""
    Log ("| test | " + ($names -join " | ") + " | lists / mask |")
    Log ("|---" + ("|---" * $names.Count) + "|---|")
    foreach ($tn in @("pp512 d8192", "pp512 d32768", "tg64 d32768")) {
        $row = "| " + $tn
        foreach ($n in $names) { $v = Median $Res[($n + "|" + $tn)]; $row += " | " + $(if ($v) { "{0:N2}" -f $v } else { "-" }) }
        $l = Median $Res[("lists|" + $tn)]; $mk = Median $Res[("mask|" + $tn)]
        $row += " | " + $(if ($l -and $mk) { "{0:N3}x" -f ($l / $mk) } else { "-" })
        Log ($row + " |")
    }
    Log ""
} else { Log "- model not found, part 2 skipped" }
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
