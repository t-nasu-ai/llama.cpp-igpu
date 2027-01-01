# lunar-pp-releases.ps1 - Lunar Lake: which release made the Qwen4 prefill slower (about 420 -> 300 t/s between
# igpu-b13105 and igpu-b13899)
#
# Downloads the Windows zips of the releases from GitHub into D:\a\rel\<tag> (once) and runs the same llama-bench with
# each: pp512 and pp2048 at depth 0 and 8192, -b 2048 -ub 512 (the llama-server default), -fa 1, q8_0 cache, -lm none
# and -lzm on where the build knows them. $Rounds rounds, the builds in alternating order, -r 2. No build needed.
# Then the perf logger on the first and the last release: pp2048 at depth 0, per op and by group, side by side.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-pp-releases.ps1  [-Model <file>] [-Tags a,b,...]
# About 30-40 min, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
    [string[]]$Tags   = @("igpu-b13105-7436c47", "igpu-b13141-3c79734", "igpu-b13152-726b8f5", "igpu-b13159-e577a2d",
                          "igpu-b13418-c696550", "igpu-b13899-075a068", "igpu-b13907-e4c2c21"),
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-pp-releases-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }

Clear-VkEnv
Log "# Lunar Lake: Qwen4 prefill by release $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- model: $Model"
if (-not (Test-Path $Model)) { Log "model not found"; exit 1 }
Log ""

# 1. releases
$RelDir = Join-Path $Root "rel"
New-Item -ItemType Directory -Force -Path $RelDir | Out-Null
$Bins = [ordered]@{}
foreach ($t in $Tags) {
    $dir = Join-Path $RelDir $t
    $exe = Get-ChildItem -Path $dir -Filter llama-bench.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $exe) {
        $zip = Join-Path $RelDir ($t + ".zip")
        $url = "https://github.com/t-nasu-ai/llama.cpp-igpu/releases/download/" + $t + "/" + $t + "-Windows-x64-Vulkan.zip"
        Write-Host ("download " + $url)
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
            Expand-Archive -Path $zip -DestinationPath $dir -Force
        } catch { Log ("- " + $t + ": download failed: " + $_.Exception.Message) }
        $exe = Get-ChildItem -Path $dir -Filter llama-bench.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    }
    if (-not $exe) { Log ("- " + $t + ": no llama-bench.exe, skipped"); continue }
    $help = (& $exe.FullName --help 2>&1 | Out-String)
    $Bins[$t] = @{ Exe = $exe.FullName; Lzm = ($help -match '-lzm'); Lm = ($help -match '(?m)^\s*-lm[ ,]') }
    Log ("- " + $t + ": " + $exe.FullName + $(if ($Bins[$t].Lzm) { ", -lzm" } else { "" }) + $(if ($Bins[$t].Lm) { ", -lm" } else { "" }))
}
Log ""
if (-not $Bins.Count) { exit 1 }

function Bench([string]$tag, [string[]]$a, [hashtable]$vars, [string]$name) {
    $b = $Bins[$tag]
    $full = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0")
    if ($b.Lm) { $full += @("-lm", "none") }
    if ($b.Lzm) { $full += @("-lzm", "on") }
    $full += $a
    $full = @($full | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })
    Set-VkEnv $vars
    $o = Join-Path $OutDir ($name + ".json"); $e = Join-Path $OutDir ($name + ".log")
    Start-Process -FilePath $b.Exe -ArgumentList $full -NoNewWindow -Wait -RedirectStandardOutput $o -RedirectStandardError $e
    Clear-VkEnv
    return @{ Out = $o; Err = $e }
}
$Pool = @{ GGML_VK_EARLY_POOL_MB = "$PoolMB" }

# 2. t/s
$Res = @{}
$order = @($Bins.Keys)
for ($i = 0; $i -lt $Rounds; $i++) {
    $ord = @($order); if ($i % 2) { [array]::Reverse($ord) }
    foreach ($t in $ord) {
        Write-Host ("round " + ($i + 1) + " " + $t)
        $r = Bench $t @("-b", "2048", "-ub", "512", "-p", "512,2048", "-n", "0", "-d", "0,8192", "-r", "2", "-o", "json") $Pool ("ts-" + $t + "-r" + ($i + 1))
        try {
            $dj = Get-Content $r.Out -Raw -Encoding UTF8 | ConvertFrom-Json
            foreach ($x in $dj) {
                $key = $t + "|pp" + $x.n_prompt + " d" + $x.n_depth
                if (-not $Res.ContainsKey($key)) { $Res[$key] = @() }
                $Res[$key] += @($x.samples_ts)
            }
        } catch { Log ("- " + $t + " round " + ($i + 1) + ": no result, see " + $r.Err) }
    }
}
$Tests = @("pp512 d0", "pp2048 d0", "pp512 d8192", "pp2048 d8192")
Log "## t/s by release (median of the samples, $Rounds rounds x -r 2)"
Log ""
Log ("| release | " + ($Tests -join " | ") + " |")
Log ("|---" + ("|---" * $Tests.Count) + "|")
$first = $order[0]
foreach ($t in $order) {
    $row = "| " + $t
    foreach ($s in $Tests) {
        $v = Median $Res[($t + "|" + $s)]
        $v0 = Median $Res[($first + "|" + $s)]
        $row += " | " + $(if ($v) { ("{0:N1}" -f $v) + $(if ($v0 -and $t -ne $first) { " (" + ("{0:N2}x" -f ($v / $v0)) + ")" } else { "" }) } else { "-" })
    }
    Log ($row + " |")
}
Log ""

# 3. perf logger, first and last release
function Blocks([string]$file) {
    $txt = (Get-Content $file -Raw) -replace "`r", ""
    $r = @()
    foreach ($b in ($txt -split 'Vulkan Timings:' | Select-Object -Skip 1)) {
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
    if ($op -match 'TOP_K|ARGSORT|INDEXER') { return "top-k, indexer" }
    if ($op -match 'GATED_DELTA|SSM|GDN|DELTA') { return "DeltaNet" }
    return "other"
}
$Groups = @("MoE matmul", "dense matmul", "attention", "top-k, indexer", "DeltaNet", "other")
$last = $order[$order.Count - 1]
$Prof = [ordered]@{}
foreach ($t in @($first, $last) | Select-Object -Unique) {
    Write-Host ("perf logger " + $t)
    $r = Bench $t @("-b", "2048", "-ub", "512", "-p", "2048", "-n", "0", "-r", "1") (@{ GGML_VK_PERF_LOGGER = "1" } + $Pool) ("perf-" + $t)
    # the 4 ubatches of the last pp2048 run
    $bl = @(Blocks $r.Err)
    if ($bl.Count -lt 4) { Log ("- " + $t + ": no perf logger output"); continue }
    $sel = @($bl[-4..-1])
    $ops = @{}
    foreach ($g in $sel) { foreach ($k in $g.Ops.Keys) { if (-not $ops.ContainsKey($k)) { $ops[$k] = 0.0 }; $ops[$k] += $g.Ops[$k] } }
    $grp = @{}; foreach ($n in $Groups) { $grp[$n] = 0.0 }
    foreach ($k in $ops.Keys) { $grp[(Group-Of $k)] += $ops[$k] }
    $Prof[$t] = @{ T = (($sel | ForEach-Object { $_.T } | Measure-Object -Sum).Sum); Ops = $ops; Grp = $grp }
}
if ($Prof.Count -ge 1) {
    Log "## GPU time of pp2048 at depth 0 (4 ubatches of 512), perf logger"
    Log ""
    $hdr = "| group"; $sep = "|---"
    foreach ($t in $Prof.Keys) { $hdr += " | " + $t + " ms"; $sep += "|---" }
    Log ($hdr + " |"); Log ($sep + "|")
    foreach ($n in $Groups) {
        $row = "| " + $n
        foreach ($t in $Prof.Keys) { $row += " | " + ("{0:N1}" -f ($Prof[$t].Grp[$n] / 1000)) }
        Log ($row + " |")
    }
    $row = "| total"
    foreach ($t in $Prof.Keys) { $row += " | " + ("{0:N1}" -f ($Prof[$t].T / 1000)) }
    Log ($row + " |")
    Log ""
    foreach ($t in $Prof.Keys) {
        Log ("Top 25 ops, " + $t + " (ms for the 4 ubatches):")
        Log ""
        Log "| op (calls per ubatch) | group | ms |"
        Log "|---|---|---|"
        foreach ($k in ($Prof[$t].Ops.Keys | Sort-Object { $Prof[$t].Ops[$_] } -Descending | Select-Object -First 25)) {
            Log ("| " + $k + " | " + (Group-Of $k) + " | " + ("{0:N1}" -f ($Prof[$t].Ops[$k] / 1000)) + " |")
        }
        Log ""
    }
}
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
