# mtl-qwen4-deep.ps1 - Meteor Lake: Qwen4-35B-A3B at the depth an agent uses (32k), and GGML_VK_GDN_COPY_V
#
# Builds branch igpu in D:\a\igpu-main (incremental). Settings as for llama-server: -fa 1, q8_0 cache, -lm none,
# -lzm on, one sequence (QSA row-list attention on).
# 1. per op (perf logger), depth 0 and $Depth: pp512 (-ub 512, the last graph of the run) and decode (the last 12 of
#    16 tokens); ops grouped into MoE matmul, dense matmul, attention, top-k, DeltaNet, other
# 2. t/s without the logger: pp512 and tg64 at depth 0 and $Depth, -r 2
# 3. GGML_VK_GDN_COPY_V unset (Meteor Lake default: never) against 512, pp512 and pp2048 at depth 0, $Rounds rounds
#    alternating
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-qwen4-deep.ps1  [-Model <file>] [-Depth 32768]
# About 40-60 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [int]$Depth       = 32768,
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-qwen4-deep-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
$ForkDir = Join-Path $Root "igpu-main"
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
    git clone --filter=blob:none -b igpu https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target llama-bench"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Meteor Lake: Qwen4-35B-A3B at depth $Depth $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
Log "- model: $Model"
$Bench = Find-Bin "llama-bench.exe"
if (-not $Bench) { Log "llama-bench missing, see build.log"; exit 1 }
if (-not (Test-Path $Model)) { Log "model not found"; exit 1 }
Log ""

$Common = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-lzm", "on")
$Pool = @{ GGML_VK_EARLY_POOL_MB = "$PoolMB" }

# stderr straight to a file, so PowerShell does not wrap long lines
function Bench([string[]]$a, [hashtable]$vars, [string]$tag) {
    Set-VkEnv $vars
    $a = @($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })
    $o = Join-Path $OutDir ($tag + ".out"); $e = Join-Path $OutDir ($tag + ".log")
    Start-Process -FilePath $Bench -ArgumentList $a -NoNewWindow -Wait -RedirectStandardOutput $o -RedirectStandardError $e
    Clear-VkEnv
    return @{ Out = $o; Err = $e }
}
function Blocks([string]$file) {
    $t = (Get-Content $file -Raw) -replace "`r", ""
    $r = @()
    foreach ($b in ($t -split 'Vulkan Timings:' | Select-Object -Skip 1)) {
        $m = [regex]::Match($b, 'Total time: ([\d\.e\+]+) us')
        if (-not $m.Success) { continue }
        $ops = @{}
        foreach ($l in [regex]::Matches($b.Substring(0, $m.Index), '(?m)^([^\n:]+): (\d+) x ([\d\.e\+]+) us = ([\d\.e\+]+) us')) {
            $key = ($l.Groups[1].Value -replace '\s+', ' ').Trim() + " (x" + $l.Groups[2].Value + ")"
            if (-not $ops.ContainsKey($key)) { $ops[$key] = 0.0 }
            $ops[$key] += [double]$l.Groups[4].Value
        }
        $r += @{ T = [double]$m.Groups[1].Value; Ops = $ops }
    }
    return $r
}
function Group-Of([string]$op) {
    if ($op -match '^MUL_MAT_ID') { return "MoE matmul" }
    if ($op -match '^MUL_MAT') { return "dense matmul" }
    if ($op -match 'FLASH_ATTN') { return "attention" }
    if ($op -match 'TOP_K|ARGSORT') { return "top-k" }
    if ($op -match 'GATED_DELTA|SSM|GDN|DELTA') { return "DeltaNet" }
    return "other"
}
$Groups = @("MoE matmul", "dense matmul", "attention", "top-k", "DeltaNet", "other")
# per op and per group: median us per graph over the selected graphs
function Profile($sel) {
    $ops = @{}
    foreach ($g in $sel) { foreach ($k in $g.Ops.Keys) { if (-not $ops.ContainsKey($k)) { $ops[$k] = @() }; $ops[$k] += $g.Ops[$k] } }
    $med = @{}; foreach ($k in $ops.Keys) { $med[$k] = Median $ops[$k] }
    $grp = @{}; foreach ($n in $Groups) { $grp[$n] = 0.0 }
    foreach ($k in $med.Keys) { $grp[(Group-Of $k)] += $med[$k] }
    return @{ T = (Median ($sel | ForEach-Object { $_.T })); Ops = $med; Grp = $grp; N = $sel.Count }
}

# 1. per op
$Prof = [ordered]@{}
foreach ($d in @(0, $Depth)) {
    Write-Host ("perf logger pp512, depth " + $d)
    $r = Bench ($Common + @("-b", "512", "-ub", "512", "-p", "512", "-n", "0", "-d", "$d", "-r", "1")) (@{ GGML_VK_PERF_LOGGER = "1" } + $Pool) ("perf-pp-d" + $d)
    $b = @(Blocks $r.Err)
    if ($b.Count) { $Prof["pp512 d" + $d] = Profile @($b[-1]) }
    Write-Host ("perf logger decode, depth " + $d)
    $r = Bench ($Common + @("-b", "1024", "-ub", "1024", "-p", "0", "-n", "16", "-d", "$d", "-r", "1")) (@{ GGML_VK_PERF_LOGGER = "1" } + $Pool) ("perf-tg-d" + $d)
    $b = @(Blocks $r.Err)
    if ($b.Count -ge 12) { $Prof["tg d" + $d] = Profile @($b[-12..-1]) }
}
Log "## 1. GPU time per graph by group (perf logger)"
Log ""
$hdr = "| group"; $sep = "|---"
foreach ($k in $Prof.Keys) { $hdr += " | " + $k + " ms | share"; $sep += "|---|---" }
Log ($hdr + " |"); Log ($sep + "|")
foreach ($n in $Groups) {
    $row = "| " + $n
    foreach ($k in $Prof.Keys) { $v = $Prof[$k].Grp[$n]; $row += " | " + ("{0:N2}" -f ($v / 1000)) + " | " + ("{0:N1}%" -f (100 * $v / $Prof[$k].T)) }
    Log ($row + " |")
}
$row = "| total (graphs)"
foreach ($k in $Prof.Keys) { $row += " | " + ("{0:N2}" -f ($Prof[$k].T / 1000)) + " | (" + $Prof[$k].N + ")" }
Log ($row + " |")
Log ""
foreach ($k in $Prof.Keys) {
    if ($k -notmatch ('d' + $Depth + '$')) { continue }
    $z = $k -replace ('d' + $Depth + '$'), 'd0'
    Log ("Top ops, " + $k + " (ms per graph; at depth 0 for comparison):")
    Log ""
    Log "| op (calls per graph) | group | ms | share | depth 0 ms |"
    Log "|---|---|---|---|---|"
    $rows = $Prof[$k].Ops.Keys | ForEach-Object { @{ K = $_; V = $Prof[$k].Ops[$_] } } | Sort-Object { $_.V } -Descending | Select-Object -First 18
    foreach ($x in $rows) {
        $v0 = $(if ($Prof.Contains($z) -and $Prof[$z].Ops.ContainsKey($x.K)) { "{0:N2}" -f ($Prof[$z].Ops[$x.K] / 1000) } else { "-" })
        Log ("| " + $x.K + " | " + (Group-Of $x.K) + " | " + ("{0:N2}" -f ($x.V / 1000)) + " | " + ("{0:N1}%" -f (100 * $x.V / $Prof[$k].T)) + " | " + $v0 + " |")
    }
    Log ""
}

# 2. t/s without the logger
Write-Host "t/s at depth 0 and $Depth"
$r = Bench ($Common + @("-b", "512", "-ub", "512", "-p", "512", "-n", "64", "-d", "0,$Depth", "-r", "2", "-o", "json")) $Pool "ts"
Log "## 2. t/s without the logger (-r 2)"
Log ""
Log "| test | depth | t/s |"
Log "|---|---|---|"
try {
    $dj = Get-Content $r.Out -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($x in $dj) {
        $test = $(if ($x.n_prompt -gt 0) { "pp" + $x.n_prompt } else { "tg" + $x.n_gen })
        Log ("| " + $test + " | " + $x.n_depth + " | " + ("{0:N2}" -f $x.avg_ts) + " |")
    }
} catch { Log "- no result, see ts.log" }
Log ""

# 3. GDN_COPY_V
$Ts = @{}
for ($i = 0; $i -lt $Rounds; $i++) {
    $ord = $(if ($i % 2) { @("512", "unset") } else { @("unset", "512") })
    foreach ($g in $ord) {
        foreach ($pp in @(512, 2048)) {
            Write-Host ("GDN_COPY_V " + $g + " pp" + $pp + " round " + ($i + 1))
            $vars = @{} + $Pool
            if ($g -ne "unset") { $vars["GGML_VK_GDN_COPY_V"] = $g }
            $r = Bench ($Common + @("-b", "$pp", "-ub", "$pp", "-p", "$pp", "-n", "0", "-r", "3", "-o", "json")) $vars ("gdn-" + $g + "-pp" + $pp + "-r" + ($i + 1))
            try {
                $dj = Get-Content $r.Out -Raw -Encoding UTF8 | ConvertFrom-Json
                $key = $g + "|" + $pp
                if (-not $Ts.ContainsKey($key)) { $Ts[$key] = @() }
                $Ts[$key] += @($dj[0].samples_ts)
            } catch { }
        }
    }
}
Log "## 3. GGML_VK_GDN_COPY_V (depth 0, -ub = -p, median of the samples)"
Log ""
Log "| test | unset | 512 | 512 / unset |"
Log "|---|---|---|---|"
foreach ($pp in @(512, 2048)) {
    $a0 = Median $Ts[("unset|" + $pp)]; $a1 = Median $Ts[("512|" + $pp)]
    Log ("| pp" + $pp + " | " + $(if ($a0) { "{0:N1}" -f $a0 } else { "-" }) + " | " + $(if ($a1) { "{0:N1}" -f $a1 } else { "-" }) + " | " + $(if ($a0 -and $a1) { "{0:N3}x" -f ($a1 / $a0) } else { "-" }) + " |")
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
