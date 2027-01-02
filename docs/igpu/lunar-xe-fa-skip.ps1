# lunar-xe-fa-skip.ps1 - Lunar Lake: the Xe FA prefill kernel skips blocks of keys that no query row of a workgroup
# sees (branch igpu-xe-fa-skip)
#
# Builds branch igpu-xe-fa-skip in D:\a\igpu-xeskip: test-backend-ops and llama-bench. Test branch, not for igpu.
# 1. test-backend-ops test FLASH_ATTN_EXT on Vulkan0, three times: with the skip, with GGML_VK_XE_FA_NO_SKIP=1, and
#    with GGML_VK_XE_FA_SKIP_BREAK=1 (wrong blocks marked: this run must fail)
# 2. llama-bench, the skip against GGML_VK_XE_FA_NO_SKIP=1, $Rounds rounds alternating, -r 1:
#    Qwen4 (q8_0 cache, -lm none -lzm on, prompts with the mask): pp512 at depth 0 / 8192 / 32768, tg64 at 32768
#    Qwen3.6 (if found): pp512 and pp2048 at depth 0, pp512 at depth 8192
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-xe-fa-skip.ps1  [-Model <file>] [-Model2 <file>]
# About 40-60 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [string]$Model2   = "D:\LLM\models\mtp-Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-xe-fa-skip-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv {
    Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -like "LLAMA_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
$ForkDir = Join-Path $Root "igpu-xeskip"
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
    git clone --filter=blob:none -b igpu-xe-fa-skip https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu-xe-fa-skip 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
Write-Host "building $head"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) +
       "cmake --build build --config Release -j --target test-backend-ops llama-bench"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Lunar Lake: Xe FA prefill block skip $Stamp"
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
    return @{ Out = $o; Err = $e; Text = (((Get-Content $o -Raw) + "`n" + (Get-Content $e -Raw)) -replace "`r", "") }
}

# 1. tests
Log "## 1. test-backend-ops -o FLASH_ATTN_EXT (Vulkan0)"
Log ""
Log "| run | result |"
Log "|---|---|"
foreach ($c in @(@{ N = "skip"; V = @{} }, @{ N = "no skip"; V = @{ GGML_VK_XE_FA_NO_SKIP = "1" } }, @{ N = "break (must fail)"; V = @{ GGML_VK_XE_FA_SKIP_BREAK = "1" } })) {
    Write-Host ("test-backend-ops " + $c.N)
    $r = Run $Tbo @("test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT") $c.V ("tbo-" + ($c.N -replace '[^a-z]', ''))
    $m = [regex]::Match($r.Text, '(\d+)/(\d+) tests passed')
    $fails = @([regex]::Matches($r.Text, '(?m)^\s*FLASH_ATTN_EXT\((.*)\): .*FAIL') | Select-Object -First 3 | ForEach-Object { $_.Groups[1].Value })
    Log ("| " + $c.N + " | " + $(if ($m.Success) { $m.Groups[1].Value + "/" + $m.Groups[2].Value + " passed" } else { "no summary, see log" }) + " |")
    foreach ($f in $fails) { Log ("|  | FAIL " + $f + " |") }
}
Log ""

# 2. llama-bench
$Cases = @()
if (Test-Path $Model) {
    $q4 = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-lzm", "on", "-b", "2048", "-ub", "512", "-r", "1", "-o", "json")
    $Cases += @{ N = "qwen4"; Runs = @(($q4 + @("-p", "512", "-n", "0", "-d", "0,8192,32768")), ($q4 + @("-p", "0", "-n", "64", "-d", "32768"))) }
} else { Log "- $Model not found" }
if (Test-Path $Model2) {
    $q36 = @("-m", $Model2, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "1024", "-r", "1", "-o", "json")
    $Cases += @{ N = "qwen36"; Runs = @(($q36 + @("-p", "512,2048", "-n", "0", "-d", "0")), ($q36 + @("-p", "512", "-n", "0", "-d", "8192"))) }
} else { Log "- $Model2 not found, skipped" }
$Cfgs = [ordered]@{ skip = @{}; "no skip" = @{ GGML_VK_XE_FA_NO_SKIP = "1" } }
$Res = @{}
for ($i = 0; $i -lt $Rounds; $i++) {
    $ord = @($Cfgs.Keys); if ($i % 2) { [array]::Reverse($ord) }
    foreach ($cs in $Cases) {
        foreach ($n in $ord) {
            $j = 0
            foreach ($a in $cs.Runs) {
                $j++
                Write-Host ($cs.N + " " + $n + " round " + ($i + 1) + " run " + $j)
                $tag = "bench-" + $cs.N + "-" + ($n -replace ' ', '') + "-r" + ($i + 1) + "-" + $j
                $r = Run $Bench $a (@{ GGML_VK_EARLY_POOL_MB = "$PoolMB" } + $Cfgs[$n]) $tag
                try {
                    $raw = Get-Content $r.Out -Raw
                    $raw = $raw.Substring($raw.IndexOf('['))
                    foreach ($x in ($raw | ConvertFrom-Json)) {
                        $key = $cs.N + "|" + $n + "|" + $(if ($x.n_prompt -gt 0) { "pp" + $x.n_prompt } else { "tg" + $x.n_gen }) + " d" + $x.n_depth
                        if (-not $Res.ContainsKey($key)) { $Res[$key] = @() }
                        $Res[$key] += @($x.avg_ts)
                    }
                } catch { Log ("- " + $tag + ": no result") }
            }
        }
    }
}
Log "## 2. llama-bench t/s (median of $Rounds rounds, -r 1)"
Log ""
Log "| model | test | skip | no skip | skip / no skip |"
Log "|---|---|---|---|---|"
$keys = @($Res.Keys | Where-Object { $_ -match '\|skip\|' } | Sort-Object)
foreach ($k in $keys) {
    $parts = $k -split '\|'
    $a0 = Median $Res[$k]; $a1 = Median $Res[($parts[0] + "|no skip|" + $parts[2])]
    Log ("| " + $parts[0] + " | " + $parts[2] + " | " + ("{0:N2}" -f $a0) + " | " + $(if ($a1) { "{0:N2}" -f $a1 } else { "-" }) + " | " +
         $(if ($a0 -and $a1) { "{0:N3}x" -f ($a0 / $a1) } else { "-" }) + " |")
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
