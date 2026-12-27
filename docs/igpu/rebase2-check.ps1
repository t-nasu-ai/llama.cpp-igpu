# rebase2-check.ps1 - Meteor Lake or Lunar Lake: the fork moved onto upstream b13725 (branch igpu-next) against igpu
# on d6d4bb970 (D:\a\igpu-rt, built by rebase1-check.ps1)
#
#   1. D:\a\igpu-next: a worktree of origin/igpu-next, new build dir (first configure downloads shaderc, long build)
#   2. D:\a\igpu-rt stays as it is (old); it is built if llama-bench.exe is missing
#   3. test-backend-ops on the GPU with the new build: MUL_MAT / MUL_MAT_ID (IQ, MXFP4, Q8_0, K-quants), GATED_DELTA_NET,
#      FLASH_ATTN_EXT head size 64 / 256, the mat-mul fusions (MUL_MAT_EPILOGUE, MUL_MAT_ID_FUSION, MOE_DOWN_SUM)
#   4. Load: wall time of a whole llama-bench process (-p 0 -n 16), old and new alternating, $Rounds rounds
#   5. Speed: pp512 / tg128 at depth 0 ($Rounds rounds), pp2048 -ub 2048 -fa 1 for the two Qwen3.6 files ($Rounds rounds),
#      pp512 / tg32 at depth 16384 with -fa 1 and a q8_0 cache ($LongRounds rounds), alternating, order swapped
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\rebase2-check.ps1
# About 2.5-3 hours, on AC power. Send back the result folder as a zip.
# -NoSetup skips steps 1-2 (builds already there), -SkipTests skips step 3, -SkipLong the depth 16384 runs.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [string[]]$Models = @("Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf", "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
                          "Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",
                          "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf", "gpt-oss-20b-UD-Q4_K_XL.gguf"),
    [string[]]$LongModels = @("Qwen3.6-35B-A3B-UD-IQ3_S.gguf", "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf", "gpt-oss-20b-UD-Q4_K_XL.gguf"),
    [int]$Rounds     = 3,
    [int]$LongRounds = 2,
    [int]$Depth      = 16384,
    [switch]$NoSetup,
    [switch]$SkipTests,
    [switch]$SkipLong
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OldDir = Join-Path $Root "igpu-rt"
$NewDir = Join-Path $Root "igpu-next"
$OutDir = Join-Path (Get-Location) "rebase2-check-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
$Csv     = Join-Path $OutDir "results.csv"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Find-Bin([string]$dir, [string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $dir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}
function Find-Model([string]$name) {
    $p = Join-Path $ModelDir $name
    if (Test-Path $p) { return $p }
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { return $f.FullName } else { return $null }
}
function Power-Mode {
    $map = @{ "ded574b5-45a0-4f42-8737-46345c09c238" = "best performance"; "00000000-0000-0000-0000-000000000000" = "balanced";
              "961cc777-2547-4f9d-8174-7d86181b8a7a" = "best power efficiency"; "3af9b8d9-7c97-431d-ad78-34a8bfea439f" = "better battery" }
    try {
        $k = Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes" -ErrorAction Stop
        $ac = [string]$k.ActiveOverlayAcPowerScheme
        if ($map.ContainsKey($ac)) { return $map[$ac] } elseif ($ac) { return $ac }
    } catch {}
    return "unknown"
}

# cmake runs in a Visual Studio developer environment (vcvars64) when it is not on PATH
$VcVars = $null
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $vsw = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vsw) {
        $vs = & $vsw -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) { $p = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"; if (Test-Path $p) { $VcVars = $p } }
    }
}
function Build([string]$dir, [string]$tag) {
    $blog = Join-Path $OutDir ("build-" + $tag + ".log")
    $conf = $(if (Test-Path (Join-Path $dir "build\CMakeCache.txt")) { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " })
    $cmd = $conf + "cmake --build build --config Release -j --target test-backend-ops llama-bench"
    $t0 = Get-Date
    Push-Location $dir
    if ($VcVars) {
        cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 $blog
    } elseif (Get-Command cmake -ErrorAction SilentlyContinue) {
        cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 $blog
    } else {
        Pop-Location
        "cmake not found on PATH and no Visual Studio with C++ tools found" | Out-File -Encoding UTF8 $blog
        return $false
    }
    $code = $LASTEXITCODE
    Pop-Location
    $exe = Find-Bin $dir "llama-bench.exe"
    if (-not $exe) { Log "- build $tag : no llama-bench.exe (exit $code), see build-$tag.log"; return $false }
    Log ("- build " + $tag + ": exit " + $code + ", " + [int]((Get-Date) - $t0).TotalSeconds + " s, llama-bench.exe " + (Get-Item $exe).LastWriteTime.ToString("yyyy-MM-dd HH:mm"))
    return ($code -eq 0)
}

Clear-VkEnv
Log "# the fork on upstream b13725 (igpu-next) vs igpu on d6d4bb970 $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- CPU: $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name)"
Log "- power plan: $((powercfg /getactivescheme) -replace '.*\((.*)\).*','$1'), Windows power mode (AC): $(Power-Mode), on AC: $((Get-CimInstance -ClassName BatteryStatus -Namespace root/wmi -ErrorAction SilentlyContinue | Select-Object -First 1).PowerOnline)"

if (-not $NoSetup) {
    Push-Location $OldDir
    git fetch origin 2>&1 | Out-Null
    if (Test-Path $NewDir) {
        Push-Location $NewDir
        $dirty = @(git status --short --untracked-files=no)
        if ($dirty.Count -gt 0) { Pop-Location; Pop-Location; Log ("local changes in " + $NewDir + ": " + ($dirty -join ", ")); exit 1 }
        git checkout --detach origin/igpu-next 2>&1 | Out-Null
        Pop-Location
    } else {
        git worktree add --detach $NewDir origin/igpu-next 2>&1 | Out-Null
    }
    Pop-Location
    if (-not (Find-Bin $OldDir "llama-bench.exe")) {
        Log "- building igpu-rt"
        if (-not (Build $OldDir "old")) { Log "build of igpu-rt failed"; exit 1 }
    }
    Log "- building igpu-next (first configure downloads shaderc)"
    if (-not (Build $NewDir "new")) { Log "build of igpu-next failed, see build-new.log"; exit 1 }
}

$Sets = [ordered]@{
    "old" = @{ Bin = (Find-Bin $OldDir "llama-bench.exe"); Dir = $OldDir }
    "new" = @{ Bin = (Find-Bin $NewDir "llama-bench.exe"); Dir = $NewDir }
}
foreach ($k in $Sets.Keys) {
    if (-not $Sets[$k].Bin) { Log "llama-bench.exe not found for $k"; exit 1 }
    Push-Location $Sets[$k].Dir
    $h = git log -1 --format="%h %s"
    Pop-Location
    $v = [regex]::Match((& $Sets[$k].Bin --version 2>&1 | Out-String), 'version: [^\r\n]*').Value
    Log "- $k : $h ($v)"
}
Log ""

if (-not $SkipTests) {
    $tb = Find-Bin $NewDir "test-backend-ops.exe"
    Log "## test-backend-ops on the GPU, new build"
    Log ""
    $tests = @(
        @("MUL_MAT",    "type_a=iq"), @("MUL_MAT_ID", "type_a=iq"),
        @("MUL_MAT",    "type_a=mxfp4"), @("MUL_MAT_ID", "type_a=mxfp4"),
        @("MUL_MAT",    "type_a=q8_0"), @("MUL_MAT", "type_a=(q2_K|q4_K|q6_K)"), @("MUL_MAT_ID", "type_a=(q2_K|q3_K)"),
        @("GATED_DELTA_NET", ""), @("FLASH_ATTN_EXT", "hsk=(64|256),"),
        @("MUL_MAT_EPILOGUE", ""), @("MUL_MAT_ID_FUSION", ""), @("MOE_DOWN_SUM", "")
    )
    foreach ($t in $tests) {
        Clear-VkEnv
        $a = @("-o", $t[0], "-b", "Vulkan0")
        if ($t[1]) { $a += @("-p", $t[1]) }
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $out = & $tb @a 2>&1 | Out-String
        $sw.Stop()
        $name = ($t[0] + "-" + ($t[1] -replace '[^\w]', '_')).TrimEnd('-')
        $out | Set-Content -Encoding UTF8 (Join-Path $OutDir "tbo-$name.log")
        $pass = [regex]::Match($out, '\d+/\d+ tests passed').Value
        $fail = ([regex]::Matches($out, 'FAIL')).Count
        Log ("- " + $t[0] + " " + $t[1] + ": " + $pass + ", FAIL lines " + $fail + ", " + [int]$sw.Elapsed.TotalSeconds + " s")
    }
    Log ""
}

"model,test,setting,round,value" | Set-Content -Encoding UTF8 $Csv
function Run([string]$cn, [string]$model, [string[]]$extra, [string]$tag, [int]$round, [hashtable]$store) {
    Clear-VkEnv
    $a = @("-m", $model, "-ngl", "99", "-r", "1") + $extra
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $out = & $Sets[$cn].Bin @a 2>&1 | Out-String
    $sw.Stop()
    $short = (Split-Path $model -Leaf) -replace '\.gguf$', '' -replace '[^\w\-\.]', '_'
    $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("raw-{0}-{1}-{2}.log" -f $short, $tag, $cn))
    $res = @{ "wall s" = $sw.Elapsed.TotalSeconds }
    foreach ($m in [regex]::Matches($out, '\|\s+((?:pp|tg)\d+(?: @ d\d+)?)\s+\|\s+([\d\.]+)')) { $res[$m.Groups[1].Value] = [double]$m.Groups[2].Value }
    foreach ($test in $res.Keys) {
        $key = "$test|$cn"
        if (-not $store.ContainsKey($key)) { $store[$key] = @() }
        $store[$key] += $res[$test]
        "$((Split-Path $model -Leaf)),$test,$cn,$round,$($res[$test])" | Add-Content -Encoding UTF8 $Csv
        Write-Host ("  {0} {1} {2}: {3:N1}" -f (Split-Path $model -Leaf), $cn, $test, $res[$test])
    }
}
function Median($v) { if (-not $v -or -not $v.Count) { return $null }; $s = @($v | Sort-Object); $c = $s.Count; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Cell($v) { if ($v -and $v.Count) { "{0:N1} ({1})" -f (Median $v), (($v | ForEach-Object { "{0:N1}" -f $_ }) -join " ") } else { "-" } }
function Rat($a, $b) { $x = Median $a; $y = Median $b; if ($x -and $y) { "{0:N2}x" -f ($x / $y) } else { "-" } }
function Table([string]$title, [string[]]$models, [string[]]$extra, [string[]]$tests, [int]$rounds, [string]$tag) {
    $rows = @()
    foreach ($p in $models) {
        $st = @{}
        for ($r = 0; $r -lt $rounds; $r++) {
            # the new build goes first in round 1 of the load test, so its first ever run is visible
            $ord = @("new", "old")
            if ($r % 2 -eq 1) { [array]::Reverse($ord) }
            foreach ($k in $ord) { Write-Host ("round " + ($r + 1) + " " + (Split-Path $p -Leaf) + " " + $k); Run $k $p $extra $tag $r $st }
        }
        foreach ($t in $tests) {
            $rows += "| $(Split-Path $p -Leaf) | $t | " + (Cell $st["$t|old"]) + " | " + (Cell $st["$t|new"]) + " | " + (Rat $st["$t|new"] $st["$t|old"]) + " |"
        }
    }
    Log $title
    Log ""
    Log "| model | test | old | new | new / old |"
    Log "|---|---|---|---|---|"
    foreach ($l in $rows) { Log $l }
    Log ""
}

$found = @()
foreach ($n in $Models) { $p = Find-Model $n; if ($p) { $found += $p } else { Log "- $n not found, skipped" } }
if (-not $found.Count) { Log "No models found under $ModelDir"; exit 1 }

Table "## Load: wall time of a whole llama-bench process (-p 0 -n 16), s, median (each round; new runs first in round 1)" $found @("-p", "0", "-n", "16") @("wall s") $Rounds "load"
Table "## Depth 0 (llama-bench defaults), t/s median (each round)" $found @("-p", "512", "-n", "128") @("pp512", "tg128") $Rounds "d0"
$qw = @($found | Where-Object { (Split-Path $_ -Leaf) -like "Qwen3.6-*" })
if ($qw.Count) {
    Table "## pp2048 -ub 2048 -fa 1, t/s median (each round)" $qw @("-p", "2048", "-n", "0", "-ub", "2048", "-fa", "1") @("pp2048") $Rounds "ub2048"
}
if (-not $SkipLong) {
    $lm = @()
    foreach ($n in $LongModels) { $p = Find-Model $n; if ($p) { $lm += $p } }
    if ($lm.Count) {
        Table "## Depth $Depth, -fa 1 -ctk q8_0 -ctv q8_0, t/s median (each round)" $lm @("-p", "512", "-n", "32", "-d", "$Depth", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0") @("pp512 @ d$Depth", "tg32 @ d$Depth") $LongRounds "d$Depth"
    }
}
Clear-VkEnv
Log "Done. Output folder: $OutDir. Send it back as a zip."
