# mtl-mmvq-check.ps1 - Meteor Lake: MMVQ for IQ3_XXS, IQ2_XS and Q2_0 against the current choice (fp16 mat-vec)
#
# Branch igpu-mmvq-probe (GGML_VK_PROBE_XE1_MMVQ=<types>), built in D:\a\igpu-main (incremental build).
# mtl-mmvq-probe.ps1 found IQ3_XXS (Qwen3.6 UD-IQ3_XXS down projection) 103.1 -> 91.3 us per call with MMVQ, tg128
# 1.014x (within noise); the models there held no IQ2_XS, and Bonsai was not on this machine.
# Per model, base against +type:
# 1. perf logger (tg32, -r 3): median over all token graphs of the GPU time per graph and of the probed type's mat-vec
# 2. tg128 (llama-bench -p 0 -n 128 -r 5), $Rounds alternating rounds, median t/s, without the logger
# 3. KLD against CPU logits at -ub 1 ($Chunks chunks, every matmul a mat-vec): base and +type
# Models: Qwen3.6-35B-A3B-UD-IQ3_XXS (iq3_xxs), sum-small-IQ2_XS (iq2_xs), Ternary-Bonsai-2.5-27B-Q2_0-mtp (q2_0,
# without MTP here)
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-mmvq-check.ps1  [-Only bonsai] [-NoKld]
# About 70-90 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 5,
    [int]$Chunks      = 6,
    [string]$Only     = "",
    [switch]$NoKld
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-mmvq-check-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Find-File([string]$name) {
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
    if ($f) { return $f } else { return $null }
}
$ForkDir = Join-Path $Root "igpu-main"
function Find-Bin([string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $ForkDir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}
function Get-Pm([string]$text, [string]$label) {
    if ($text -match ($label + '\s*:\s*(-?[\d.]+)\s+\S+\s+(-?[\d.na()-]+)')) { return $Matches[1] + " +/- " + $Matches[2] } else { return "-" }
}
function Run-Ppl([string]$name, $Model, [hashtable]$envs, [string]$extra) {
    Set-VkEnv $envs
    $out = Join-Path $OutDir ($name + ".log")
    $err = Join-Path $OutDir ($name + ".err")
    $pargs = '-m "' + $Model.FullName + '" -f "' + $Txt + '" -c 512 --chunks ' + $Chunks + ' -fa 1 ' + $extra
    $p = Start-Process -FilePath $Ppl -ArgumentList $pargs -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    Clear-VkEnv
    return @{ Text = (Get-Content $out -Raw -Encoding UTF8) + "`n" + (Get-Content $err -Raw -Encoding UTF8); Code = $p.ExitCode }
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
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target llama-bench llama-perplexity"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Meteor Lake: MMVQ for IQ3_XXS / IQ2_XS / Q2_0, check $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$Bench = Find-Bin "llama-bench.exe"
$Ppl   = Find-Bin "llama-perplexity.exe"
if (-not $Bench -or -not $Ppl) { Log "binaries missing, see build.log"; exit 1 }
Log ""

$Txt = Join-Path $OutDir "text.md"
$parts = @(Join-Path $ForkDir "README-igpu.md") + @(Get-ChildItem -Path (Join-Path $ForkDir "docs\igpu") -Filter *.md | Sort-Object Name | ForEach-Object { $_.FullName })
($parts | ForEach-Object { Get-Content $_ -Raw -Encoding UTF8 }) -join "`n`n" | Set-Content -Encoding UTF8 $Txt

$Models = @(
    @{ File = "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"; Tag = "qwen"; Type = "iq3_xxs" },
    @{ File = "sum-small-IQ2_XS.gguf"; Tag = "sum"; Type = "iq2_xs" },
    @{ File = "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"; Tag = "bonsai"; Type = "q2_0" }
)
if ($Only) { $Models = @($Models | Where-Object { $_.Tag -eq $Only }) }

foreach ($md in $Models) {
    $mf = Find-File $md.File
    if (-not $mf) { Log ("- " + $md.File + " not found, skipped"); Log ""; continue }
    Log ("## " + $mf.Name + " (" + $md.Type + ")")
    Log ""
    $Settings = [ordered]@{ "base" = @{}; ("+" + $md.Type) = @{ GGML_VK_PROBE_XE1_MMVQ = $md.Type } }

    # 1. perf logger, medians over the token graphs
    Log "| setting | token graphs | GPU ms per graph | vs base | mat-vec lines of the type, median us per call |"
    Log "|---|---|---|---|---|"
    $g0 = $null
    foreach ($k in $Settings.Keys) {
        $e = @{ GGML_VK_PERF_LOGGER = "1" }; foreach ($x in $Settings[$k].Keys) { $e[$x] = $Settings[$k][$x] }
        Set-VkEnv $e
        $log = Join-Path $OutDir ("perf-" + $md.Tag + "-" + ($k -replace '[+,]', '_') + ".log")
        & $Bench -m $mf.FullName -ngl 99 -p 0 -n 32 -r 3 2>&1 | Out-File -Encoding UTF8 $log
        Clear-VkEnv
        $t = Get-Content $log -Raw -Encoding UTF8
        $tot = @(); $ops = @{}
        foreach ($b in ($t -split 'Vulkan Timings:' | Select-Object -Skip 1)) {
            $m = [regex]::Match($b, 'Total time: ([\d\.e\+]+) us')
            if (-not $m.Success) { continue }
            $tot += [double]$m.Groups[1].Value
            foreach ($l in [regex]::Matches($b, '(?m)^([^\r\n:]*\b' + $md.Type + ' m=\d+ n=\d+ k=\d+[^:\r\n]*): (\d+) x ([\d\.e\+]+) us')) {
                $key = ($l.Groups[1].Value -replace '\s+', ' ').Trim() + " (x" + $l.Groups[2].Value + ")"
                if (-not $ops.ContainsKey($key)) { $ops[$key] = @() }
                $ops[$key] += [double]$l.Groups[3].Value
            }
        }
        # token graphs only: the prompt graph of llama-bench is the longest
        $tm = Median $tot
        $tk = @($tot | Where-Object { $_ -lt 3 * $tm })
        $gm = Median $tk
        if ($k -eq "base") { $g0 = $gm }
        $opsTxt = (($ops.Keys | Sort-Object | ForEach-Object { $_ + ": " + ("{0:N1}" -f (Median $ops[$_])) }) -join "; ")
        Log ("| " + $k + " | " + $tk.Count + " | " + ("{0:N2}" -f ($gm / 1000)) + " | " + $(if ($g0) { "{0:N3}x" -f ($gm / $g0) } else { "-" }) + " | " + $opsTxt + " |")
    }
    Log ""

    # 2. tg128 t/s, alternating
    $Ts = @{}
    for ($r = 0; $r -lt $Rounds; $r++) {
        $ord = @($Settings.Keys)
        if ($r % 2 -eq 1) { [array]::Reverse($ord) }
        foreach ($k in $ord) {
            Write-Host ($md.Tag + " tg128 round " + ($r + 1) + " " + $k)
            Set-VkEnv $Settings[$k]
            $j = Join-Path $OutDir ("tg-" + $md.Tag + "-" + ($k -replace '[+,]', '_') + "-r" + ($r + 1) + ".json")
            & $Bench -m $mf.FullName -ngl 99 -p 0 -n 128 -r 5 -o json 2> ($j + ".err") | Out-File -Encoding UTF8 $j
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
    $b0 = Median $Ts["base"]
    foreach ($k in $Settings.Keys) {
        if (-not $Ts.ContainsKey($k)) { continue }
        $v = Median $Ts[$k]
        Log ("| " + $k + " | " + $Ts[$k].Count + " | " + ("{0:N2}" -f $v) + " | " + $(if ($b0) { "{0:N3}x" -f ($v / $b0) } else { "-" }) + " |")
    }
    Log ""

    # 3. KLD at -ub 1 against CPU logits
    if (-not $NoKld) {
        $base = Join-Path $OutDir ($md.Tag + "-base.kld")
        Write-Host ($md.Tag + " CPU base")
        $r = Run-Ppl ($md.Tag + "-cpu-base") $mf @{} ('-ngl 0 --no-op-offload -b 512 -ub 512 --kl-divergence-base "' + $base + '"')
        if (Test-Path $base) {
            Log ("KLD against CPU logits, -ub 1, " + $Chunks + " chunks:")
            Log ""
            Log "| setting | PPL(Q)/PPL(base) | mean KLD | same top |"
            Log "|---|---|---|---|"
            foreach ($k in $Settings.Keys) {
                Write-Host ($md.Tag + " KLD " + $k)
                $r = Run-Ppl ($md.Tag + "-kld-" + ($k -replace '[+,]', '_')) $mf $Settings[$k] ('-ngl 99 -b 512 -ub 1 --kl-divergence --kl-divergence-base "' + $base + '"')
                Log ("| " + $k + " | " + (Get-Pm $r.Text 'Mean PPL\(Q\)/PPL\(base\)') + " | " + (Get-Pm $r.Text 'Mean\s+KLD') + " | " + (Get-Pm $r.Text 'Same top p') + " % |")
            }
            Remove-Item $base -ErrorAction SilentlyContinue
        } else { Log ("- CPU base not saved (exit " + $r.Code + ")") }
        Log ""
    }
}
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
