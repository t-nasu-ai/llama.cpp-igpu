# lunar-moe-w.ps1 - Lunar Lake: the router weights in the MUL_MAT_ID store (B), with the per-expert scale of Gemma-4
#
# Branch igpu-moe again (D:\a\igpu-moe, updated and rebuilt here). The narrow MoE tiles (A) are gone from it.
# New since lunar-moe-pp.ps1: Gemma-4 has a per-expert scale on the down projection (src[3]), which kept its MUL out
# of the fusion; the scale is now folded into a copy of the router weights, and both passes over the 46 MB go.
# Settings: base = GGML_VK_NO_MOE_W_FUSE=1 (as igpu), fuse = default.
# 1. test-backend-ops MUL_MAT_ID and MUL_MAT_ID_FUSION with both settings
# 2. pp512 / pp1024 (-ub = p), -r 10 with the perf logger, $Rounds alternating rounds: GPU ms per graph and the MoE
#    lines, medians of the timed graphs. Gemma-4, Qwen3.6 UD-IQ3_S, Qwen3-Coder-30B-A3B, gpt-oss-20b.
# 3. KLD of the prefill (-c 512 -ub 512, $Chunks chunks): Qwen3.6, Qwen3-Coder, gpt-oss against CPU logits, fuse and
#    base; Gemma-4 (raw text is no check against the CPU) against the Vulkan base run, which only shows the change.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-moe-w.ps1  [-Only gemma]
# Gemma-4: since f892e33df the store multiplies (acc * scale) * weight like the unfused ops, so fuse vs the Vulkan
# base must give KLD 0 (any rounding change moves Gemma-4 on raw text by about 0.2).
# About 70-90 min, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 2,
    [int]$Chunks      = 20,
    [string]$Only     = ""     # e.g. -Only gemma: only that model
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-moe-w-$Stamp"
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
$ForkDir = Join-Path $Root "igpu-moe"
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
    git clone --filter=blob:none -b igpu-moe https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu-moe 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target test-backend-ops llama-bench llama-perplexity"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Lunar Lake: router weights in the MUL_MAT_ID store $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$Bench = Find-Bin "llama-bench.exe"
$Tbo   = Find-Bin "test-backend-ops.exe"
$Ppl   = Find-Bin "llama-perplexity.exe"
if (-not $Bench -or -not $Ppl -or -not $Tbo) { Log "binaries missing, see build.log"; exit 1 }
Log ""

$Settings = [ordered]@{
    "base" = @{ "GGML_VK_NO_MOE_W_FUSE" = "1" }
    "fuse" = @{}
}
function Set-Setting([string]$k) { Set-VkEnv $Settings[$k] }

Log "## test-backend-ops"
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
    @{ File = "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf"; Tag = "gemma" },
    @{ File = "Qwen3.6-35B-A3B-UD-IQ3_S.gguf"; Tag = "qwen" },
    @{ File = "Qwen3-Coder-30B-A3B*UD-Q2_K_XL*.gguf"; Tag = "coder" },
    @{ File = "gpt-oss-20b*UD-Q4_K_XL*.gguf"; Tag = "gptoss" }
)
if ($Only) { $Models = @($Models | Where-Object { $_.Tag -eq $Only }) }
$Sizes = @(512, 1024)
# one perf logger run: per timed graph the total and the us per call of the MoE lines
function Perf-Run($mp, [int]$p, [string]$k, [string]$tag) {
    Set-Setting $k
    $env:GGML_VK_PERF_LOGGER = "1"
    $out = & $Bench -m $mp.FullName -ngl 99 -r 10 -p $p -ub $p -b $p -n 0 2>&1 | Out-String -Width 8192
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
        Log ("## " + $md.Tag + " pp" + $p + ": perf logger medians")
        Log ""
        $base = Median $All[$md.Tag + "|" + $p + "|base"].Total
        Log "| setting | graphs | GPU ms per graph | vs base | MoE lines, us per call |"
        Log "|---|---|---|---|---|"
        foreach ($k in $Settings.Keys) {
            $e = $All[$md.Tag + "|" + $p + "|" + $k]
            $tot = Median $e.Total
            $ops = ($e.Ops.Keys | Sort-Object | ForEach-Object { $_ + " " + ("{0:N0}" -f (Median $e.Ops[$_])) }) -join "; "
            $rel = if ($base -and $tot) { "{0:N3}x" -f ($tot / $base) } else { "" }
            Log ("| " + $k + " | " + $e.Total.Count + " | " + ("{0:N1}" -f ($tot / 1000)) + " | " + $rel + " | " + $ops + " |")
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
    if ($md.Tag -eq "gemma") {
        # against the Vulkan run without the fusion: shows only what the fusion changes
        $r = Run-Ppl ($md.Tag + "-vk-base") $mf $Settings["base"] ('-ngl 99 --kl-divergence-base "' + $base + '"') $Chunks
        $runs = [ordered]@{ "fuse vs Vulkan base" = $Settings["fuse"]; "base again vs Vulkan base" = $Settings["base"] }
        $extra = '-ngl 99'
    } else {
        $r = Run-Ppl ($md.Tag + "-cpu-base") $mf @{} ('-ngl 0 --no-op-offload --kl-divergence-base "' + $base + '"') $Chunks
        $runs = [ordered]@{ "CPU -ub 256 (noise floor)" = "cpu"; "fuse" = $Settings["fuse"]; "base" = $Settings["base"] }
        $extra = '-ngl 99'
    }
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
