# lunar-moe-pp.ps1 - Lunar Lake: MoE prefill, narrow MUL_MAT_ID tiles (A) and the router weights in the matmul store (B)
#
# Branch igpu-moe (measurement build). Settings, all in one build, run alternating:
#   base     : GGML_VK_NO_MOE_W_FUSE=1 (as igpu: 128 x 128 tiles, MUL after the down projection)
#   fuse     : router weights in the store of the down projection (B)
#   t32      : fuse + GGML_VK_XE2_MOE_TILE=32 (128 x 32 MoE tiles, A)
#   t64      : fuse + GGML_VK_XE2_MOE_TILE=64 (128 x 64)
#   auto     : fuse + GGML_VK_XE2_MOE_TILE=auto (32 / 64 / 128 by rows per expert)
# Models Qwen3.6-35B-A3B UD-IQ3_S and Gemma-4 26B-A4B UD-IQ4_NL, pp512 and pp1024 (-ub = p), -r 10 with
# GGML_VK_PERF_LOGGER=1: per graph the GPU total and the us per call of each MUL_MAT_ID / MUL line; medians of the 10
# timed graphs (the warmup graph is dropped). $Rounds rounds, settings alternating.
# Then llama-bench t/s without the logger (-r 5), the same order, for reference only.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-moe-pp.ps1
# Clones branch igpu-moe into D:\a\igpu-moe and builds it first (shaderc is downloaded at the first configure). About 60-80 min, on AC.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 2
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-moe-pp-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Find-Bin([string]$dir, [string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $dir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Find-Model([string]$name) {
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { return $f.FullName } else { return $null }
}

$VcVars = $null
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $vsw = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vsw) {
        $vs = & $vsw -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) { $p = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"; if (Test-Path $p) { $VcVars = $p } }
    }
}
function Build([string]$dir) {
    $blog = Join-Path $OutDir "build.log"
    $conf = $(if (Test-Path (Join-Path $dir "build\CMakeCache.txt")) { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " })
    $cmd = $conf + "cmake --build build --config Release -j --target test-backend-ops llama-bench llama-perplexity"
    Push-Location $dir
    if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 $blog }
    else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 $blog }
    $code = $LASTEXITCODE
    Pop-Location
    return $code
}

Clear-VkEnv
$Dir = Join-Path $Root "igpu-moe"
$GitLog = Join-Path $OutDir "git.log"
# its own clone of branch igpu-moe (the worktrees of D:\a\igpu-next are left alone)
if (-not (Test-Path (Join-Path $Dir ".git"))) {
    if (Test-Path $Dir) { Remove-Item -Recurse -Force $Dir }
    git clone --filter=blob:none -b igpu-moe https://github.com/t-nasu-ai/llama.cpp-igpu $Dir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $Dir ".git"))) { Write-Host "could not clone into $Dir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $Dir
git fetch origin igpu-moe 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
Pop-Location
Log "# Lunar Lake MoE prefill: narrow MUL_MAT_ID tiles and the router weights in the store $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $Dir @ $head"
$code = Build $Dir
Log "- build exit $code"
$Bench = Find-Bin $Dir "llama-bench.exe"
$Tbo   = Find-Bin $Dir "test-backend-ops.exe"
if (-not $Bench) { Log "llama-bench.exe not found"; exit 1 }
Log ""

$Settings = [ordered]@{
    "base" = @{ "GGML_VK_NO_MOE_W_FUSE" = "1" }
    "fuse" = @{}
    "t32"  = @{ "GGML_VK_XE2_MOE_TILE" = "32" }
    "t64"  = @{ "GGML_VK_XE2_MOE_TILE" = "64" }
    "auto" = @{ "GGML_VK_XE2_MOE_TILE" = "auto" }
}
function Set-Setting([string]$k) {
    Clear-VkEnv
    foreach ($n in $Settings[$k].Keys) { Set-Item -Path ("Env:" + $n) -Value $Settings[$k][$n] }
}

# correctness on this GPU with each setting
Log "## test-backend-ops (MUL_MAT_ID, MUL_MAT_ID_FUSION)"
Log ""
foreach ($k in $Settings.Keys) {
    foreach ($op in @("MUL_MAT_ID", "MUL_MAT_ID_FUSION")) {
        Set-Setting $k
        $out = & $Tbo -o $op -b Vulkan0 2>&1 | Out-String
        Clear-VkEnv
        $out | Set-Content -Encoding UTF8 (Join-Path $OutDir ("tbo-" + $k + "-" + $op + ".log"))
        $m = [regex]::Match($out, '(\d+)/(\d+) tests passed')
        Log ("- " + $k + " " + $op + ": " + $(if ($m.Success) { $m.Value } else { "no summary" }) + ", FAIL lines " + ([regex]::Matches($out, 'FAIL')).Count)
    }
}
Log ""

$Models = @(
    @{ File = "Qwen3.6-35B-A3B-UD-IQ3_S.gguf"; Tag = "qwen" },
    @{ File = "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf"; Tag = "gemma" }
)
$Sizes = @(512, 1024)

# one perf logger run: per timed graph the total and the us per call of the MoE lines
function Perf-Run($mp, [int]$p, [string]$k, [string]$tag) {
    Set-Setting $k
    $env:GGML_VK_PERF_LOGGER = "1"
    $out = & $Bench -m $mp -ngl 99 -r 10 -p $p -ub $p -b $p -n 0 2>&1 | Out-String -Width 8192
    Clear-VkEnv
    $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("perf-" + $tag + "-" + $p + "-" + $k + ".log"))
    $blocks = $out -split 'Vulkan Timings:'
    $res = @{ Total = @(); Ops = @{} }
    for ($i = 2; $i -lt $blocks.Count; $i++) {
        $b = $blocks[$i]
        $t = [regex]::Match($b, 'Total time: ([\d\.e\+]+) us')
        if ($t.Success) { $res.Total += [double]$t.Groups[1].Value }
        foreach ($m in [regex]::Matches($b, '(?m)^(MUL_MAT_ID\S* (?:MUL_MAT_ID\S* )?\S+ m=\d+ n=\d+ k=\d+)[^:\r\n]*batch=\d+: (\d+) x ([\d\.]+) us')) {
            $key = $m.Groups[1].Value
            if (-not $res.Ops.ContainsKey($key)) { $res.Ops[$key] = @() }
            $res.Ops[$key] += [double]$m.Groups[3].Value
        }
        foreach ($m in [regex]::Matches($b, '(?m)^MUL: (\d+) x ([\d\.]+) us')) {
            if (-not $res.Ops.ContainsKey("MUL")) { $res.Ops["MUL"] = @() }
            $res.Ops["MUL"] += [double]$m.Groups[2].Value
        }
    }
    return $res
}

$All = @{}
foreach ($md in $Models) {
    $mp = Find-Model $md.File
    if (-not $mp) { Log ("- " + $md.File + " not found"); continue }
    foreach ($p in $Sizes) {
        for ($r = 0; $r -lt $Rounds; $r++) {
            $ord = @($Settings.Keys)
            if ($r % 2 -eq 1) { [array]::Reverse($ord) }
            foreach ($k in $ord) {
                Write-Host ($md.Tag + " pp" + $p + " round " + ($r + 1) + " " + $k)
                $res = Perf-Run $mp $p $k $md.Tag
                $key = $md.Tag + "|" + $p + "|" + $k
                if (-not $All.ContainsKey($key)) { $All[$key] = @{ Total = @(); Ops = @{} } }
                $All[$key].Total += $res.Total
                foreach ($o in $res.Ops.Keys) {
                    if (-not $All[$key].Ops.ContainsKey($o)) { $All[$key].Ops[$o] = @() }
                    $All[$key].Ops[$o] += $res.Ops[$o]
                }
            }
        }
        Log ("## " + $md.Tag + " pp" + $p + ": perf logger medians (" + (10 * $Rounds) + " timed graphs per setting)")
        Log ""
        $base = Median $All[$md.Tag + "|" + $p + "|base"].Total
        Log "| setting | GPU ms per graph | vs base | MoE lines, us per call |"
        Log "|---|---|---|---|"
        foreach ($k in $Settings.Keys) {
            $e = $All[$md.Tag + "|" + $p + "|" + $k]
            $tot = Median $e.Total
            $ops = ($e.Ops.Keys | Sort-Object | ForEach-Object { $_ + " " + ("{0:N0}" -f (Median $e.Ops[$_])) }) -join "; "
            $rel = if ($base -and $tot) { "{0:N3}x" -f ($tot / $base) } else { "" }
            Log ("| " + $k + " | " + ("{0:N1}" -f ($tot / 1000)) + " | " + $rel + " | " + $ops + " |")
        }
        Log ""
    }
}

Log "## llama-bench t/s without the logger (-r 5, mean as printed; reference only)"
Log ""
Log "| model | p | " + (($Settings.Keys) -join " | ") + " |"
Log "|---|---|" + (($Settings.Keys | ForEach-Object { "---|" }) -join "")
foreach ($md in $Models) {
    $mp = Find-Model $md.File
    if (-not $mp) { continue }
    foreach ($p in $Sizes) {
        $cells = @()
        foreach ($k in $Settings.Keys) {
            Set-Setting $k
            $out = & $Bench -m $mp -ngl 99 -r 5 -p $p -ub $p -b $p -n 0 2>&1 | Out-String
            Clear-VkEnv
            $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("bench-" + $md.Tag + "-" + $p + "-" + $k + ".log"))
            $m = [regex]::Match($out, '\|\s+pp' + $p + '\s+\|\s+([\d\.]+)')
            $cells += $(if ($m.Success) { $m.Groups[1].Value } else { "-" })
        }
        Log ("| " + $md.Tag + " | " + $p + " | " + ($cells -join " | ") + " |")
    }
}
Log ""
Log "Done. Output folder: $OutDir. Send it back as a zip."
