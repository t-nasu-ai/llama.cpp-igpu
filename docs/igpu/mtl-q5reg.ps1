# mtl-q5reg.ps1 - Meteor Lake: dense Q5_0 on the register matmul (gpt-oss attention projections)
#
# Branch igpu-q5reg, built in D:\a\igpu-main (fetched and checked out there, incremental build).
# Q5_0 weights are converted to int8 (cvt_q5_0_w8, exact) and run the Q8_0 register kernel instead of MMQ.
# Settings: base = GGML_VK_MMQ_REG_Q5_0=0 (MMQ), reg = default.
# 1. test-backend-ops MUL_MAT (type_a=q5_0) with both settings
# 2. perf logger, -r 10, $Rounds alternating rounds (-ub = p): gpt-oss-20b pp512 / pp2048
# 3. KLD of the prefill (-c 512 -ub 512, $Chunks chunks) against CPU logits (-ngl 0 --no-op-offload), both settings
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-q5reg.ps1
# About 25-30 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 2,
    [int]$Chunks      = 10,
    [string]$Only     = ""     # e.g. -Only gptoss: only that model
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-q5reg-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Find-Model([string]$name) {
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -notmatch '-0000[2-9]-of-' } | Sort-Object Name | Select-Object -First 1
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
git fetch origin igpu-q5reg 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target test-backend-ops llama-bench llama-perplexity"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Meteor Lake: dense Q5_0 on the register matmul $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$Bench = Find-Bin "llama-bench.exe"
$Tbo   = Find-Bin "test-backend-ops.exe"
$Ppl   = Find-Bin "llama-perplexity.exe"
if (-not $Bench -or -not $Ppl -or -not $Tbo) { Log "binaries missing, see build.log"; exit 1 }
Log ""

$Settings = [ordered]@{
    "base" = @{ "GGML_VK_MMQ_REG_Q5_0" = "0" }
    "reg"  = @{}
}
function Set-Setting([string]$k) { Set-VkEnv $Settings[$k] }

Log "## test-backend-ops"
Log ""
foreach ($k in $Settings.Keys) {
    foreach ($op in @("MUL_MAT")) {
        Set-Setting $k
        $out = & $Tbo -o $op -b Vulkan0 -p "type_a=q5_0" 2>&1 | Out-String
        Clear-VkEnv
        $out | Set-Content -Encoding UTF8 (Join-Path $OutDir ("tbo-" + $k + "-" + $op + ".log"))
        $m = [regex]::Match($out, '(\d+)/(\d+) tests passed')
        Log ("- " + $k + " " + $op + ": " + $(if ($m.Success) { $m.Value } else { "no summary" }) + ", FAIL lines " + ([regex]::Matches($out, 'FAIL')).Count)
    }
}
Log ""

$Models = @(
    @{ File = "gpt-oss-20b*UD-Q4_K_XL*.gguf"; Tag = "gptoss"; Sizes = @(512, 2048) }
)
if ($Only) { $Models = @($Models | Where-Object { $_.Tag -eq $Only }) }
# one perf logger run: per timed graph the total and the us per call of the MoE lines
function Perf-Run($mp, [int]$p, [string]$k, [string]$tag, [hashtable]$envs = $null) {
    if ($envs) { Set-VkEnv $envs } else { Set-Setting $k }
    $env:GGML_VK_PERF_LOGGER = "1"
    $out = & $Bench -m $mp.FullName -ngl 99 -r 10 -p $p -ub $p -b $p -n 0 2>&1 | Out-String -Width 8192
    Clear-VkEnv
    $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("perf-" + $tag + "-" + $p + "-" + $k + ".log"))
    $blocks = $out -split 'Vulkan Timings:'
    $res = @{ Total = @(); Ops = @{}; Fused = @() }
    for ($i = 2; $i -lt $blocks.Count; $i++) {
        $b = $blocks[$i]
        $t = [regex]::Match($b, 'Total time: ([\d\.e\+]+) us')
        if ($t.Success) { $res.Total += [double]$t.Groups[1].Value; $res.Fused += ([regex]::Matches($b, '(?m)^MUL_MAT_ID_(MUL|ADD_ID)')).Count }
        # all q5_0 matmul lines of the graph (fused and plain), us per graph
        $q5 = 0.0
        foreach ($m in [regex]::Matches($b, '(?m)^MUL_MAT\S* q5_0 m=\d+ n=\d+ k=\d+[^:\r\n]*: (\d+) x ([\d\.e\+]+) us')) {
            $q5 += [double]$m.Groups[1].Value * [double]$m.Groups[2].Value
        }
        if ($t.Success) {
            if (-not $res.Ops.ContainsKey("q5_0 matmuls per graph")) { $res.Ops["q5_0 matmuls per graph"] = @() }
            $res.Ops["q5_0 matmuls per graph"] += $q5
        }
    }
    return $res
}

$All = @{}
foreach ($md in $Models) {
    $mp = Find-Model $md.File
    if (-not $mp) { Log ("- " + $md.File + " not found"); continue }
    foreach ($p in $md.Sizes) {
        for ($r = 0; $r -lt $Rounds; $r++) {
            $ord = @($Settings.Keys)
            if ($r % 2 -eq 1) { [array]::Reverse($ord) }
            foreach ($k in $ord) {
                Write-Host ($md.Tag + " pp" + $p + " round " + ($r + 1) + " " + $k)
                $res = Perf-Run $mp $p $k $md.Tag
                $key = $md.Tag + "|" + $p + "|" + $k
                if (-not $All.ContainsKey($key)) { $All[$key] = @{ Total = @(); Ops = @{}; Fused = @() } }
                $All[$key].Total += $res.Total
                $All[$key].Fused += $res.Fused
                foreach ($o in $res.Ops.Keys) {
                    if (-not $All[$key].Ops.ContainsKey($o)) { $All[$key].Ops[$o] = @() }
                    $All[$key].Ops[$o] += $res.Ops[$o]
                }
            }
        }
        Log ("## " + $md.Tag + " pp" + $p + ": perf logger medians")
        Log ""
        $base = Median $All[$md.Tag + "|" + $p + "|base"].Total
        Log "| setting | graphs | GPU ms per graph | vs base | fused lines per graph (max) | us |"
        Log "|---|---|---|---|---|---|"
        foreach ($k in $Settings.Keys) {
            $e = $All[$md.Tag + "|" + $p + "|" + $k]
            $tot = Median $e.Total
            $ops = ($e.Ops.Keys | Sort-Object | ForEach-Object { $_ + " " + ("{0:N0}" -f (Median $e.Ops[$_])) }) -join "; "
            $rel = if ($base -and $tot) { "{0:N3}x" -f ($tot / $base) } else { "" }
            $fz = ($e.Fused | Measure-Object -Maximum).Maximum
            Log ("| " + $k + " | " + $e.Total.Count + " | " + ("{0:N1}" -f ($tot / 1000)) + " | " + $rel + " | " + $fz + " | " + $ops + " |")
        }
        Log ""
    }
}

$Txt = Join-Path $OutDir "text.md"
$parts = @(Join-Path $ForkDir "README-igpu.md") + @(Get-ChildItem -Path (Join-Path $ForkDir "docs\igpu") -Filter *.md | Sort-Object Name | ForEach-Object { $_.FullName })
($parts | ForEach-Object { Get-Content $_ -Raw -Encoding UTF8 }) -join "`n`n" | Set-Content -Encoding UTF8 $Txt

# all output into files (PowerShell drops lines of native stderr otherwise)
function Run-Ppl([string]$name, $Model, [hashtable]$envs, [string]$extra, [int]$nch) {
    Set-VkEnv $envs
    $out = Join-Path $OutDir ($name + ".log")
    $err = Join-Path $OutDir ($name + ".err")
    $pargs = '-m "' + $Model.FullName + '" -f "' + $Txt + '" -c 512 --chunks ' + $nch + ' -b 512 -ub 512 -fa 1 ' + $extra
    $p = Start-Process -FilePath $Ppl -ArgumentList $pargs -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    Clear-VkEnv
    return @{ Text = (Get-Content $out -Raw -Encoding UTF8) + "`n" + (Get-Content $err -Raw -Encoding UTF8); Code = $p.ExitCode }
}
function Get-Num([string]$text, [string]$pat) { if ($text -match $pat) { return $Matches[1] } else { return "-" } }
# "value +- error": any sign character and any spacing between the numbers
function Get-Pm([string]$text, [string]$label) {
    if ($text -match ($label + '\s*:\s*(-?[\d.]+)\s+\S+\s+(-?[\d.na()-]+)')) { return $Matches[1] + " +/- " + $Matches[2] } else { return "-" }
}


Log ("## KLD of the prefill (-c 512, -ub 512, -fa 1, " + $Chunks + " chunks)")
Log ""
Log "| model | run | PPL(Q) | mean KLD | same top |"
Log "|---|---|---|---|---|"
foreach ($md in $Models) {
    $mf = Find-Model $md.File
    if (-not $mf) { continue }
    $base = Join-Path $OutDir ($md.Tag + "-base.kld")
    # against CPU logits: MMQ and the register matmul round differently, so both are compared to the CPU
    $r = Run-Ppl ($md.Tag + "-cpu-base") $mf @{} ('-ngl 0 --no-op-offload --kl-divergence-base "' + $base + '"') $Chunks
    $runs = [ordered]@{ "base (MMQ) vs CPU" = $Settings["base"]; "reg vs CPU" = $Settings["reg"] }
    $extra = '-ngl 99'
    if (-not (Test-Path $base)) { Log ("| " + $md.Tag + " | base not saved (exit " + $r.Code + ") | | | |"); continue }
    foreach ($rn in $runs.Keys) {
        Write-Host ($md.Tag + " KLD " + $rn)
        if ($runs[$rn] -is [string]) { $envs = @{}; $x = '-ngl 0 --no-op-offload -ub 256' } else { $envs = $runs[$rn]; $x = $extra }
        $r = Run-Ppl ($md.Tag + "-" + ($rn -replace '[ ,()-]+', '_')) $mf $envs ($x + ' --kl-divergence --kl-divergence-base "' + $base + '"') $Chunks
        Log ("| " + $md.Tag + " | " + $rn + " | " + (Get-Pm $r.Text 'Mean PPL\(Q\)') + " | " + (Get-Pm $r.Text 'Mean\s+KLD') + " | " + (Get-Pm $r.Text 'Same top p') + " % |")
    }
    Remove-Item $base -ErrorAction SilentlyContinue
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
