# mtl-qwen4-kv.ps1 - Meteor Lake: Qwen4-35B-A3B prefill at depth 32k with a q8_0 against an f16 KV cache, and
# GGML_VK_GDN_COPY_V at 1024 and 2048 tokens
#
# Builds branch igpu in D:\a\igpu-main (incremental). Settings as for llama-server: -fa 1, -lm none, -lzm on, one
# sequence (QSA row-list attention on). Each run at depth first fills $Depth tokens (2-3 min).
# 1. pp512 at depth $Depth (-ub 512), KV q8_0 / f16, $Rounds rounds alternating, no logger
# 2. tg64 at depth $Depth, KV q8_0 / f16, once each
# 3. perf logger, pp512 at depth $Depth (the last graph), KV q8_0 / f16: the attention and the other groups
# 4. GGML_VK_GDN_COPY_V unset (Meteor Lake default: never) against 512, pp1024 and pp2048 at depth 0 (-ub = -p),
#    $Rounds rounds alternating, KV q8_0
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-qwen4-kv.ps1  [-Model <file>] [-Depth 32768]
# About 35-45 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [int]$Depth       = 32768,
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-qwen4-kv-$Stamp"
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

Log "# Meteor Lake: Qwen4-35B-A3B KV cache type at depth $Depth $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
Log "- model: $Model"
$Bench = Find-Bin "llama-bench.exe"
if (-not $Bench) { Log "llama-bench missing, see build.log"; exit 1 }
if (-not (Test-Path $Model)) { Log "model not found"; exit 1 }
Log ""

$Common = @("-m", $Model, "-ngl", "99", "-fa", "1", "-lm", "none", "-lzm", "on")
function Kv([string]$t) { return @("-ctk", $t, "-ctv", $t) }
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

$Kvs = @("q8_0", "f16")
function Ts-Of([string]$file) {
    try { $dj = Get-Content $file -Raw -Encoding UTF8 | ConvertFrom-Json; return @($dj | ForEach-Object { $_.avg_ts }) } catch { return @() }
}

# 1. pp512 at depth
$PpTs = @{}
for ($i = 0; $i -lt $Rounds; $i++) {
    $ord = @($Kvs); if ($i % 2) { [array]::Reverse($ord) }
    foreach ($kv in $ord) {
        Write-Host ("pp512 d" + $Depth + " kv " + $kv + " round " + ($i + 1))
        $r = Bench ($Common + (Kv $kv) + @("-b", "512", "-ub", "512", "-p", "512", "-n", "0", "-d", "$Depth", "-r", "1", "-o", "json")) $Pool ("pp-" + $kv + "-r" + ($i + 1))
        if (-not $PpTs.ContainsKey($kv)) { $PpTs[$kv] = @() }
        $PpTs[$kv] += @(Ts-Of $r.Out)
    }
}
# 2. tg64 at depth
$Tg = @{}
foreach ($kv in $Kvs) {
    Write-Host ("tg64 d" + $Depth + " kv " + $kv)
    $r = Bench ($Common + (Kv $kv) + @("-b", "1024", "-ub", "1024", "-p", "0", "-n", "64", "-d", "$Depth", "-r", "1", "-o", "json")) $Pool ("tg-" + $kv)
    $Tg[$kv] = @(Ts-Of $r.Out)
}
Log "## 1-2. t/s at depth $Depth (no logger)"
Log ""
Log "| KV cache | pp512 runs | pp512 t/s (median) | tg64 t/s |"
Log "|---|---|---|---|"
foreach ($kv in $Kvs) {
    $p = Median $PpTs[$kv]; $t = Median $Tg[$kv]
    Log ("| " + $kv + " | " + @($PpTs[$kv]).Count + " | " + $(if ($p) { "{0:N1}" -f $p } else { "-" }) + " | " + $(if ($t) { "{0:N2}" -f $t } else { "-" }) + " |")
}
$p0 = Median $PpTs["q8_0"]; $p1 = Median $PpTs["f16"]
if ($p0 -and $p1) { Log ""; Log ("f16 / q8_0, pp512: " + ("{0:N3}x" -f ($p1 / $p0))) }
Log ""

# 3. perf logger
$Prof = [ordered]@{}
foreach ($kv in $Kvs) {
    Write-Host ("perf logger pp512 d" + $Depth + " kv " + $kv)
    $r = Bench ($Common + (Kv $kv) + @("-b", "512", "-ub", "512", "-p", "512", "-n", "0", "-d", "$Depth", "-r", "1")) (@{ GGML_VK_PERF_LOGGER = "1" } + $Pool) ("perf-pp-" + $kv)
    $b = @(Blocks $r.Err)
    if ($b.Count) { $Prof[$kv] = Profile @($b[-1]) }
}
Log "## 3. GPU time of the pp512 graph at depth $Depth by group (perf logger)"
Log ""
$hdr = "| group"; $sep = "|---"
foreach ($k in $Prof.Keys) { $hdr += " | " + $k + " ms | share"; $sep += "|---|---" }
Log ($hdr + " |"); Log ($sep + "|")
foreach ($n in $Groups) {
    $row = "| " + $n
    foreach ($k in $Prof.Keys) { $v = $Prof[$k].Grp[$n]; $row += " | " + ("{0:N2}" -f ($v / 1000)) + " | " + ("{0:N1}%" -f (100 * $v / $Prof[$k].T)) }
    Log ($row + " |")
}
$row = "| total"
foreach ($k in $Prof.Keys) { $row += " | " + ("{0:N2}" -f ($Prof[$k].T / 1000)) + " | " }
Log ($row + " |")
Log ""
foreach ($k in $Prof.Keys) {
    Log ("Attention, top-k and indexer ops, KV " + $k + ":")
    Log ""
    Log "| op (calls per graph) | ms |"
    Log "|---|---|"
    foreach ($op in ($Prof[$k].Ops.Keys | Where-Object { (Group-Of $_) -in @("attention", "top-k") -or $_ -match 'INDEXER|SET_ROWS|CPY' } | Sort-Object { $Prof[$k].Ops[$_] } -Descending)) {
        Log ("| " + $op + " | " + ("{0:N2}" -f ($Prof[$k].Ops[$op] / 1000)) + " |")
    }
    Log ""
}

# 4. GDN_COPY_V
$Gd = @{}
for ($i = 0; $i -lt $Rounds; $i++) {
    $ord = $(if ($i % 2) { @("512", "unset") } else { @("unset", "512") })
    foreach ($g in $ord) {
        foreach ($pp in @(1024, 2048)) {
            Write-Host ("GDN_COPY_V " + $g + " pp" + $pp + " round " + ($i + 1))
            $vars = @{} + $Pool
            if ($g -ne "unset") { $vars["GGML_VK_GDN_COPY_V"] = $g }
            $r = Bench ($Common + (Kv "q8_0") + @("-b", "$pp", "-ub", "$pp", "-p", "$pp", "-n", "0", "-r", "3", "-o", "json")) $vars ("gdn-" + $g + "-pp" + $pp + "-r" + ($i + 1))
            try {
                $dj = Get-Content $r.Out -Raw -Encoding UTF8 | ConvertFrom-Json
                $key = $g + "|" + $pp
                if (-not $Gd.ContainsKey($key)) { $Gd[$key] = @() }
                $Gd[$key] += @($dj[0].samples_ts)
            } catch { }
        }
    }
}
Log "## 4. GGML_VK_GDN_COPY_V (depth 0, -ub = -p, median of the samples)"
Log ""
Log "| test | unset | 512 | 512 / unset |"
Log "|---|---|---|---|"
foreach ($pp in @(1024, 2048)) {
    $a0 = Median $Gd[("unset|" + $pp)]; $a1 = Median $Gd[("512|" + $pp)]
    Log ("| pp" + $pp + " | " + $(if ($a0) { "{0:N1}" -f $a0 } else { "-" }) + " | " + $(if ($a1) { "{0:N1}" -f $a1 } else { "-" }) + " | " + $(if ($a0 -and $a1) { "{0:N3}x" -f ($a1 / $a0) } else { "-" }) + " |")
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
