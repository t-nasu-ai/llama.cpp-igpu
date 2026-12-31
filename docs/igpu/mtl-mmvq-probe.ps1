# mtl-mmvq-probe.ps1 - Meteor Lake: token generation with MMVQ for IQ2_XS, IQ3_XXS and Q2_0 (default off, not measured)
#
# Branch igpu-mmvq-probe, built in D:\a\igpu-main (fetched and checked out there, incremental build).
# GGML_VK_PROBE_XE1_MMVQ=<types> turns the q8_1 mat-vec (MMVQ) on for the listed types, the other types keep their
# current choice. The Unsloth UD-IQ2_XXS / UD-IQ3_XXS mixes hold IQ2_XS and IQ3_XXS tensors; Ternary Bonsai is Q2_0.
# 1. test-backend-ops MUL_MAT / MUL_MAT_ID for the three types with the switch on (the n = 1 cases use MMVQ)
# 2. per model: one perf logger run per setting (tg32, -r 3): the mat-vec lines of these types, us per call
# 3. per model: tg128 (llama-bench -p 0 -n 128 -r 5), $Rounds alternating rounds, median t/s, without the logger
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-mmvq-probe.ps1
# About 35-50 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 3
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-mmvq-probe-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Find-Model([string]$name) {
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -notmatch '-0000[2-9]-of-' -and $_.Name -notmatch 'mmproj|-mtp' } | Sort-Object Name | Select-Object -First 1
    if ($f) { return $f } else { return $null }
}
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
git fetch origin igpu-mmvq-probe 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target test-backend-ops llama-bench"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Meteor Lake: MMVQ for IQ2_XS / IQ3_XXS / Q2_0 $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$Bench = Find-Bin "llama-bench.exe"
$Tbo   = Find-Bin "test-backend-ops.exe"
if (-not $Bench -or -not $Tbo) { Log "binaries missing, see build.log"; exit 1 }
Log ""

# 1. correctness with the switch on
Log "## test-backend-ops with GGML_VK_PROBE_XE1_MMVQ=iq2_xs,iq3_xxs,q2_0"
Log ""
foreach ($op in @("MUL_MAT", "MUL_MAT_ID")) {
    Set-VkEnv @{ GGML_VK_PROBE_XE1_MMVQ = "iq2_xs,iq3_xxs,q2_0" }
    $out = & $Tbo -o $op -b Vulkan0 -p "type_a=(iq2_xs|iq3_xxs|q2_0)" 2>&1 | Out-String
    Clear-VkEnv
    $out | Set-Content -Encoding UTF8 (Join-Path $OutDir ("tbo-" + $op + ".log"))
    $m = [regex]::Match($out, '(\d+)/(\d+) tests passed')
    Log ("- " + $op + ": " + $(if ($m.Success) { $m.Value } else { "no summary" }) + ", FAIL lines " + ([regex]::Matches($out, 'FAIL')).Count)
}
Log ""

$Models = @(
    @{ Pat = "Qwen3.6-35B-A3B-UD-IQ2_XXS*.gguf"; Tag = "qwen-iq2xxs"; Sets = @("iq2_xs", "iq3_xxs", "iq2_xs,iq3_xxs") },
    @{ Pat = "Qwen3.6-35B-A3B-UD-IQ3_XXS*.gguf"; Tag = "qwen-iq3xxs"; Sets = @("iq2_xs", "iq3_xxs", "iq2_xs,iq3_xxs") },
    @{ Pat = "*Bonsai*.gguf"; Tag = "bonsai"; Sets = @("q2_0") }
)

foreach ($md in $Models) {
    $mf = Find-Model $md.Pat
    if (-not $mf) { Log ("- " + $md.Pat + " not found, skipped"); Log ""; continue }
    Log ("## " + $mf.Name)
    Log ""
    $Settings = [ordered]@{ "base" = @{} }
    foreach ($t in $md.Sets) { $Settings["+" + $t] = @{ GGML_VK_PROBE_XE1_MMVQ = $t } }

    # 2. perf logger: the mat-vec lines of the probed types
    Log "Perf logger (tg32, -r 3), lines of iq2_xs / iq3_xxs / q2_0 in the last graph, us per call:"
    Log ""
    foreach ($k in $Settings.Keys) {
        $e = @{ GGML_VK_PERF_LOGGER = "1" }; foreach ($x in $Settings[$k].Keys) { $e[$x] = $Settings[$k][$x] }
        Set-VkEnv $e
        $log = Join-Path $OutDir ("perf-" + $md.Tag + "-" + ($k -replace '[+,]', '_') + ".log")
        & $Bench -m $mf.FullName -ngl 99 -p 0 -n 32 -r 3 > $log 2>&1
        Clear-VkEnv
        $t = Get-Content $log -Raw -Encoding UTF8
        $blocks = $t -split 'Vulkan Timings:'
        $last = $blocks[$blocks.Count - 1]
        $lines = [regex]::Matches($last, '(?m)^[^\r\n]*(iq2_xs|iq3_xxs|q2_0)[^\r\n]*: \d+ x [\d\.e\+]+ us[^\r\n]*') | ForEach-Object { $_.Value.Trim() }
        $tot = [regex]::Match($last, 'Total time: ([\d\.e\+]+) us')
        Log ("- " + $k + ": graph " + $(if ($tot.Success) { "{0:N0} us" -f [double]$tot.Groups[1].Value } else { "-" }))
        foreach ($l in $lines) { Log ("  - " + ($l -replace '\s+', ' ')) }
    }
    Log ""

    # 3. tg128 t/s, alternating
    $Ts = @{}
    for ($r = 0; $r -lt $Rounds; $r++) {
        $ord = @($Settings.Keys)
        if ($r % 2 -eq 1) { [array]::Reverse($ord) }
        foreach ($k in $ord) {
            Write-Host ($md.Tag + " tg128 round " + ($r + 1) + " " + $k)
            Set-VkEnv $Settings[$k]
            $j = Join-Path $OutDir ("tg-" + $md.Tag + "-" + ($k -replace '[+,]', '_') + "-r" + ($r + 1) + ".json")
            & $Bench -m $mf.FullName -ngl 99 -p 0 -n 128 -r 5 -o json > $j 2> ($j + ".err")
            Clear-VkEnv
            try {
                $d = Get-Content $j -Raw -Encoding UTF8 | ConvertFrom-Json
                if (-not $Ts.ContainsKey($k)) { $Ts[$k] = @() }
                $Ts[$k] += @($d[0].samples_ts)
            } catch { Log ("- " + $k + " round " + ($r + 1) + ": no result") }
        }
    }
    Log ("tg128 t/s, median of " + $Rounds + " x 5 samples:")
    Log ""
    Log "| setting | samples | t/s | vs base |"
    Log "|---|---|---|---|"
    $b = Median $Ts["base"]
    foreach ($k in $Settings.Keys) {
        if (-not $Ts.ContainsKey($k)) { continue }
        $v = Median $Ts[$k]
        Log ("| " + $k + " | " + $Ts[$k].Count + " | " + ("{0:N2}" -f $v) + " | " + $(if ($b) { "{0:N3}x" -f ($v / $b) } else { "-" }) + " |")
    }
    Log ""
}
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
