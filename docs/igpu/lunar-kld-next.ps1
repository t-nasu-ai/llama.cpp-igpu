# lunar-kld-next.ps1 - Lunar Lake: KLD against CPU logits for igpu-next (the fork on upstream b13725)
#
# Rule (CLAUDE.md, Testing): before a release, KLD against CPU logits on real models, base from -ngl 0 --no-op-offload,
# with the fork's paths on and off. The runs of lunar-kld-release.ps1, plus a q8_0 cache: since the rebase the Xe2
# decode kernels read q8_0 with upstream's code (#30641), the fork runs them up to 32 tokens (GGML_VK_XE_FA_DECODE_MAX_N)
# and skips SWA chunks outside the window (mask skip, ported onto upstream's phase 2).
# Runs per model, on the text of README-igpu.md and docs/igpu, -c 512, -fa 1, base: CPU -ub 512 with an f16 cache:
#   CPU -ub 256 (noise floor); CPU q8_0 cache (the error of the cache itself)
#   prefill -ub 512, $Chunks chunks: fork / fork off (XE2_FA_PREFILL_NO_QK_SPLIT, GDN_TB=1, GDN_COPY_V=-1)
#   decode -ub 1, $DecChunks chunks: fork / fork off (XE2_MMVQ_LEGACY, XE2_FA_PH2_OLD_SHAPE) / no MMVQ / no mask skip
#   q8_0 cache, $DecChunks chunks: -ub 1 fork; -ub 16 fork (decode kernels) / -ub 16 with XE_FA_DECODE_MAX_N=8 (the
#   f16 copy and the prefill kernel)
# gpt-oss keeps its f32 down projection in every run (without it Xe2 gives nan); it is the SWA model here (mask skip).
# Gemma 4 it is left out: on raw text it is not a usable check (docs/igpu/mtp-kld.md).
# The decode "fork off" row also sets GGML_VK_MOE_FUSE_MMVQ=1 (upstream's fused MoE down projection, #33745).
# Builds llama-perplexity in D:\a\igpu-next first (rebase2-check.ps1 made the build dir).
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-kld-next.ps1
# About 2 hours. Send back the folder as a zip (the .kld base files are deleted at the end).

param(
    [string]$ForkDir  = "D:\a\igpu-next",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Chunks      = 20,
    [int]$DecChunks   = 6
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-kld-next-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Find-Bin([string]$exe) {
    foreach ($d in @("build\bin\Release", "Build\bin\Release", "build\bin")) {
        $p = Join-Path $ForkDir (Join-Path $d $exe)
        if (Test-Path $p) { return $p }
    }
    return $null
}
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
# llama-perplexity in the fork tree (cmake through vcvars64 when it is not on PATH)
function Build-Ppl([string]$dir) {
    $vcv = $null
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        $vsw = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
        if (Test-Path $vsw) {
            $vs = & $vsw -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            if ($vs) { $p = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"; if (Test-Path $p) { $vcv = $p } }
        }
    }
    $cmd = "cmake --build build --config Release -j --target llama-perplexity"
    $blog = Join-Path $OutDir "build-perplexity.log"
    Push-Location $dir
    if ($vcv) { cmd /c ('call "' + $vcv + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 $blog } else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 $blog }
    Pop-Location
}
function Get-Num([string]$text, [string]$pat) { if ($text -match $pat) { return $Matches[1] } else { return "-" } }
# "value +- error": any sign character and any spacing between the numbers
function Get-Pm([string]$text, [string]$label) {
    if ($text -match ($label + '\s*:\s*(-?[\d.]+)\s+\S+\s+(-?[\d.na()-]+)')) { return $Matches[1] + " +/- " + $Matches[2] } else { return "-" }
}

Clear-VkEnv
Build-Ppl $ForkDir
$Ppl = Find-Bin "llama-perplexity.exe"
if (-not $Ppl) { Write-Host "llama-perplexity.exe not found under $ForkDir"; exit 1 }

Log "# Lunar Lake KLD against CPU logits, igpu-next $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Select-Object -First 1)
Log ("- GPU: " + $gpu.Name + ", driver " + $gpu.DriverVersion)
Push-Location $ForkDir
Log ("- fork: " + $ForkDir + " @ " + (git log -1 --format="%h %s"))
Log ("- local changes: " + ((git status --short --untracked-files=no) -join ", "))
Pop-Location
Log ("- -c 512, -fa 1; prefill -ub 512 " + $Chunks + " chunks, decode and q8_0 runs " + $DecChunks + " chunks; base CPU -ub 512, f16 cache")
Log ""

$Txt = Join-Path $OutDir "text.md"
$parts = @(Join-Path $ForkDir "README-igpu.md") + @(Get-ChildItem -Path (Join-Path $ForkDir "docs\igpu") -Filter *.md | Sort-Object Name | ForEach-Object { $_.FullName })
($parts | ForEach-Object { Get-Content $_ -Raw -Encoding UTF8 }) -join "`n`n" | Set-Content -Encoding UTF8 $Txt

$Specs = @(
    "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
    "Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",
    "gpt-oss-20b-UD-Q4_K_XL.gguf",
    "Qwen3.8-27B-UD-Q3_K_XL.gguf"
)
$Models = @()
foreach ($pat in $Specs) {
    $f = Get-ChildItem -Path $ModelDir -Filter $pat -Recurse -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -notmatch '-0000[2-9]-of-' } | Sort-Object Name | Select-Object -First 1
    if (-not $f) { Log ("- " + $pat + " not found, skipped"); continue }
    $Models += @{ File = $f; Short = ($f.Name -replace '-00001-of-\d+', '' -replace '\.gguf$', '') }
}

$Runs = [ordered]@{
    "CPU -ub 256 (noise floor)"  = @{ Env = @{}; Extra = '-ngl 0 --no-op-offload -ub 256'; Dec = $false }
    "CPU q8_0 cache"             = @{ Env = @{}; Extra = '-ngl 0 --no-op-offload -ctk q8_0 -ctv q8_0'; Dec = $false }
    "prefill, fork"              = @{ Env = @{}; Extra = '-ngl 99'; Dec = $false }
    "prefill, fork off"          = @{ Env = @{ GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT = "1"; GGML_VK_GDN_TB = "1"; GGML_VK_GDN_COPY_V = "-1" }; Extra = '-ngl 99'; Dec = $false }
    "decode -ub 1, fork"         = @{ Env = @{}; Extra = '-ngl 99 -ub 1'; Dec = $true }
    "decode -ub 1, fork off"     = @{ Env = @{ GGML_VK_XE2_MMVQ_LEGACY = "1"; GGML_VK_XE2_FA_PH2_OLD_SHAPE = "1"; GGML_VK_MOE_FUSE_MMVQ = "1" }; Extra = '-ngl 99 -ub 1'; Dec = $true }
    "decode -ub 1, no MMVQ"      = @{ Env = @{ GGML_VK_DISABLE_MMVQ = "1" }; Extra = '-ngl 99 -ub 1'; Dec = $true }
    "decode -ub 1, no mask skip" = @{ Env = @{ GGML_VK_XE_FA_NO_MASK_SKIP = "1" }; Extra = '-ngl 99 -ub 1'; Dec = $true }
    "q8_0 cache -ub 1, fork"     = @{ Env = @{}; Extra = '-ngl 99 -ub 1 -ctk q8_0 -ctv q8_0'; Dec = $true }
    "q8_0 cache -ub 16, fork"    = @{ Env = @{}; Extra = '-ngl 99 -ub 16 -ctk q8_0 -ctv q8_0'; Dec = $true }
    "q8_0 cache -ub 16, max n 8" = @{ Env = @{ GGML_VK_XE_FA_DECODE_MAX_N = "8" }; Extra = '-ngl 99 -ub 16 -ctk q8_0 -ctv q8_0'; Dec = $true }
}

Log "| model | run | chunks | PPL | PPL(Q)/PPL(base) | mean KLD | same top |"
Log "|---|---|---|---|---|---|---|"
foreach ($m in $Models) {
    $base = Join-Path $OutDir ($m.Short + "-base.kld")
    Write-Host ($m.Short + " CPU base")
    $r = Run-Ppl ($m.Short + "-cpu-base") $m.File @{} ('-ngl 0 --no-op-offload --kl-divergence-base "' + $base + '"') $Chunks
    Log ("| " + $m.Short + " | CPU base | " + $Chunks + " | " + (Get-Num $r.Text 'Final estimate: PPL = ([\d.na]+ \+/- [\d.na]+)') + " | | | |")
    if (-not (Test-Path $base)) { Log ("| " + $m.Short + " | base not saved (exit " + $r.Code + ") | | | | | |"); continue }
    foreach ($rn in $Runs.Keys) {
        $nch = $(if ($Runs[$rn].Dec) { $DecChunks } else { $Chunks })
        Write-Host ($m.Short + " " + $rn)
        $r = Run-Ppl ($m.Short + "-" + ($rn -replace '[ ,()-]+', '_')) $m.File $Runs[$rn].Env ($Runs[$rn].Extra + ' --kl-divergence --kl-divergence-base "' + $base + '"') $nch
        Log ("| " + $m.Short + " | " + $rn + " | " + $nch + " | " + (Get-Pm $r.Text 'Mean PPL\(Q\)') + " | " +
             (Get-Pm $r.Text 'Mean PPL\(Q\)/PPL\(base\)') + " | " + (Get-Pm $r.Text 'Mean\s+KLD') + " | " +
             (Get-Pm $r.Text 'Same top p') + " % |")
    }
    Remove-Item $base -ErrorAction SilentlyContinue
}
Log ""
Log "A fork run is fine if its KLD and same top are like the fork-off run of the same kind (and near the CPU noise floor)."
Log "Decode and q8_0 runs score fewer chunks than the prefill runs, so compare them with each other; the q8_0 runs"
Log "include the error of the cache itself (CPU q8_0 cache, over more chunks)."
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
