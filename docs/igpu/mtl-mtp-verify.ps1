# mtl-mtp-verify.ps1 - Meteor Lake: cost of the MTP verify batch (N tokens) and MTP t/s, Qwen4 against Qwen3.6
#
# MTP verifies 2-6 tokens in one batch; that pays off only if a batch of N tokens costs little more than one token.
# Qwen4-35B-A3B against Qwen3.6-35B-A3B (MTP 1.40-1.44x there), both at depth 2048, -fa 1, q8_0 cache, one sequence.
# Builds branch igpu in D:\a\igpu-main (incremental).
# 1. ms per batch of N = 1 / 2 / 4 / 6 / 8 tokens (llama-bench -d 2048, -r 5, no logger): cost relative to N = 1
# 2. perf logger per op for N = 1 / 4 / 8: which ops grow with N
# 3. MTP: llama-speculative-simple n-max 1 / 3 against llama-completion without drafting (greedy, 256 tokens)
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-mtp-verify.ps1  [-Only qwen4] [-NoMtp]
# About 40-60 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$PoolMB      = 4096,
    [string]$Only     = "",
    [switch]$NoMtp
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-mtp-verify-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Find-File([string]$name) {
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch '-0000[2-9]-of-' } | Sort-Object Name | Select-Object -First 1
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
git fetch origin igpu 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target llama-bench llama-completion llama-speculative-simple"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Meteor Lake: cost of the MTP verify batch, Qwen4 against Qwen3.6 $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$Bench = Find-Bin "llama-bench.exe"
$Comp  = Find-Bin "llama-completion.exe"
$Spec  = Find-Bin "llama-speculative-simple.exe"
if (-not $Bench) { Log "llama-bench missing, see build.log"; exit 1 }
Log ""

$Pool = @{ GGML_VK_EARLY_POOL_MB = "" + $PoolMB }
$Models = @(
    @{ File = "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"; Tag = "qwen4"; Extra = @("-lm", "none", "-lzm", "on") },
    @{ File = "mtp-Qwen3.6-35B-A3B-UD-IQ3_S.gguf"; Tag = "qwen36"; Extra = @() }
)
if ($Only) { $Models = @($Models | Where-Object { $_.Tag -eq $Only }) }

# per-op table of the small graphs (the depth fill graphs are far larger)
function Op-Table([string]$log, [int]$top) {
    $t = Get-Content $log -Raw -Encoding UTF8
    $blocks = @()
    foreach ($b in ($t -split 'Vulkan Timings:' | Select-Object -Skip 1)) {
        $m = [regex]::Match($b, 'Total time: ([\d\.e\+]+) us')
        if ($m.Success) { $blocks += @{ T = [double]$m.Groups[1].Value; B = $b } }
    }
    if (-not $blocks.Count) { return @{ G = $null; Ops = @{} } }
    $mn = ($blocks | ForEach-Object { $_.T } | Measure-Object -Minimum).Minimum
    $sel = @($blocks | Where-Object { $_.T -lt 3 * $mn })
    $ops = @{}
    foreach ($g in $sel) {
        $acc = @{}
        foreach ($l in [regex]::Matches($g.B, '(?m)^([^\r\n:]+): (\d+) x ([\d\.e\+]+) us = ([\d\.e\+]+) us')) {
            # one key per op kind and shape, without the batch size
            $key = (($l.Groups[1].Value -replace '\s+', ' ') -replace ' n=\d+ ', ' n=N ' -replace '\(\d+,(\d+),\d+,\d+\)', '(..)').Trim()
            if (-not $acc.ContainsKey($key)) { $acc[$key] = 0.0 }
            $acc[$key] += [double]$l.Groups[4].Value
        }
        foreach ($k in $acc.Keys) { if (-not $ops.ContainsKey($k)) { $ops[$k] = @() }; $ops[$k] += $acc[$k] }
    }
    $res = @{}
    foreach ($k in $ops.Keys) { $res[$k] = Median $ops[$k] }
    return @{ G = (Median ($sel | ForEach-Object { $_.T })); N = $sel.Count; Ops = $res }
}

foreach ($md in $Models) {
    $mf = Find-File $md.File
    if (-not $mf) { Log ("- " + $md.File + " not found, skipped"); Log ""; continue }
    Log ("## " + $mf.Name)
    Log ""
    $Common = @("-m", $mf.FullName, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0") + $md.Extra

    # 1. ms per batch of N tokens at depth 2048
    Log "ms per batch at depth 2048 (llama-bench, -r 5, median of the samples):"
    Log ""
    Log "| N tokens | ms per batch | vs N = 1 | ms per token |"
    Log "|---|---|---|---|"
    $t1 = $null
    foreach ($n in @(1, 2, 4, 6, 8)) {
        Write-Host ($md.Tag + " batch " + $n)
        Set-VkEnv $Pool
        $j = Join-Path $OutDir ("batch-" + $md.Tag + "-n" + $n + ".json")
        if ($n -eq 1) { $a = @("-p", "0", "-n", "32") } else { $a = @("-p", "" + $n, "-n", "0") }
        & $Bench @Common -b 1024 -ub 1024 -d 2048 @a -r 5 -o json 2> ($j + ".err") | Out-File -Encoding UTF8 $j
        Clear-VkEnv
        try {
            $d = Get-Content $j -Raw -Encoding UTF8 | ConvertFrom-Json
            $ts = Median @($d[0].samples_ts)
            $ms = 1000.0 * $n / $ts
            if ($n -eq 1) { $t1 = $ms }
            Log ("| " + $n + " | " + ("{0:N1}" -f $ms) + " | " + $(if ($t1) { "{0:N2}x" -f ($ms / $t1) } else { "-" }) + " | " + ("{0:N1}" -f ($ms / $n)) + " |")
        } catch { Log ("| " + $n + " | no result | | |") }
    }
    Log ""

    # 2. per op for N = 1 / 4 / 8
    $tabs = [ordered]@{}
    foreach ($n in @(1, 4, 8)) {
        Write-Host ($md.Tag + " perf logger N=" + $n)
        $e = @{ GGML_VK_PERF_LOGGER = "1" } + $Pool
        Set-VkEnv $e
        $log = Join-Path $OutDir ("perf-" + $md.Tag + "-n" + $n + ".log")
        if ($n -eq 1) { $a = @("-p", "0", "-n", "16") } else { $a = @("-p", "" + $n, "-n", "0") }
        & $Bench @Common -b 1024 -ub 1024 -d 2048 @a -r 3 2>&1 | Out-File -Encoding UTF8 $log
        Clear-VkEnv
        $tabs["" + $n] = Op-Table $log 0
    }
    $base = $tabs["1"]
    if ($base.G) {
        Log ("Per op, us per batch (median over the small graphs; graphs N=1 / 4 / 8: " + $tabs["1"].N + " / " + $tabs["4"].N + " / " + $tabs["8"].N + "), sorted by the growth from N = 1 to N = 8:")
        Log ""
        Log ("| op | N = 1 | N = 4 | N = 8 | 8 minus 1 |")
        Log "|---|---|---|---|---|"
        Log ("| GPU total | " + ("{0:N0}" -f $tabs["1"].G) + " | " + ("{0:N0}" -f $tabs["4"].G) + " | " + ("{0:N0}" -f $tabs["8"].G) + " | " + ("{0:N0}" -f ($tabs["8"].G - $tabs["1"].G)) + " |")
        $keys = @($tabs["1"].Ops.Keys) + @($tabs["8"].Ops.Keys) | Sort-Object -Unique
        $rows = foreach ($k in $keys) {
            $v1 = $(if ($tabs["1"].Ops.ContainsKey($k)) { $tabs["1"].Ops[$k] } else { 0 })
            $v4 = $(if ($tabs["4"].Ops.ContainsKey($k)) { $tabs["4"].Ops[$k] } else { 0 })
            $v8 = $(if ($tabs["8"].Ops.ContainsKey($k)) { $tabs["8"].Ops[$k] } else { 0 })
            @{ K = $k; A = $v1; B = $v4; C = $v8; D = $v8 - $v1 }
        }
        foreach ($r in ($rows | Sort-Object { [Math]::Abs($_.D) } -Descending | Select-Object -First 22)) {
            Log ("| " + $r.K + " | " + ("{0:N0}" -f $r.A) + " | " + ("{0:N0}" -f $r.B) + " | " + ("{0:N0}" -f $r.C) + " | " + ("{0:N0}" -f $r.D) + " |")
        }
        Log ""
    } else { Log "- no perf logger output"; Log "" }

    # 3. MTP against no drafting
    if (-not $NoMtp -and $Comp -and $Spec) {
        $Prompt = Join-Path $OutDir "prompt.txt"
        if (-not (Test-Path $Prompt)) {
            $src = Get-Content (Join-Path $ForkDir "README-igpu.md") -Raw -Encoding UTF8
            # chat format: Qwen3.6 ends at once on a raw "Answer:" prompt
            ("<|im_start|>user`n" + $src.Substring(0, [Math]::Min(6000, $src.Length)) + "`n`nSummarize the text above in ten bullet points.<|im_end|>`n<|im_start|>assistant`n<think>`n`n</think>`n`n") |
                Set-Content -Encoding UTF8 -NoNewline $Prompt
        }
        $Gen = @("-c", "8192", "-b", "2048", "-ub", "1024", "-n", "256", "--temp", "0", "-f", $Prompt)
        Log "MTP (greedy, 256 tokens, prompt from README-igpu.md), decode t/s:"
        Log ""
        Log "| run | decode t/s | accept |"
        Log "|---|---|---|"
        Set-VkEnv $Pool
        $log = Join-Path $OutDir ("gen-" + $md.Tag + "-nospec.log")
        & $Comp @Common @Gen -no-cnv 2>&1 | Out-File -Encoding UTF8 $log
        Clear-VkEnv
        $t = Get-Content $log -Raw -Encoding UTF8
        # the line wraps before "tokens per second": t/s from ms and runs
        $ms = [regex]::Matches($t, '\beval time =\s*([\d\.]+) ms /\s*(\d+) runs')
        $v = $(if ($ms.Count) { $g = $ms[$ms.Count - 1].Groups; "{0:N2}" -f (1000.0 * [double]$g[2].Value / [double]$g[1].Value) } else { "-" })
        Log ("| no drafting | " + $v + " | |")
        foreach ($nmax in @(1, 3)) {
            Write-Host ($md.Tag + " MTP n-max " + $nmax)
            Set-VkEnv $Pool
            $log = Join-Path $OutDir ("gen-" + $md.Tag + "-mtp" + $nmax + ".log")
            & $Spec @Common @Gen --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max $nmax --spec-draft-p-min 0.6 2>&1 | Out-File -Encoding UTF8 $log
            Clear-VkEnv
            $t = Get-Content $log -Raw -Encoding UTF8
            $sp = [regex]::Match($t, 'decoded\s+\d+ tokens in\s+[\d\.]+ seconds, speed:\s*([\d\.]+) t/s')
            $ac = [regex]::Match($t, 'accept\s*=\s*([\d\.]+)%')
            Log ("| MTP n-max " + $nmax + " | " + $(if ($sp.Success) { $sp.Groups[1].Value } else { "-" }) + " | " + $(if ($ac.Success) { $ac.Groups[1].Value + "%" } else { "-" }) + " |")
        }
        Log ""
    }
}
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
