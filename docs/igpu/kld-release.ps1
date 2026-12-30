# kld-release.ps1 - release check of igpu on Meteor Lake or Lunar Lake (the GPU is detected)
#
# Rule (CLAUDE.md, Testing): before a release, KLD against CPU logits on real models, base from -ngl 0 --no-op-offload,
# with the fork's paths on and off, on both GPUs. Run it once on each machine.
# Since igpu-b13899-075a068: the MoE epilogue in the MUL_MAT_ID store (router weights, Gemma-4's per-expert scale,
# gpt-oss's ADD_ID biases; mul_mm.comp on Lunar Lake, MMQ and the register / int8 kernels on Meteor Lake) and dense
# Q5_0 on the Meteor Lake register matmul. "fork off" turns those off too (GGML_VK_NO_MOE_W_FUSE=1, GGML_VK_MMQ_REG=0).
# 1. test-backend-ops MUL_MAT, MUL_MAT_ID, MUL_MAT_ID_FUSION, ADD_ID, FLASH_ATTN_EXT on Vulkan
# 2. per model, text of README-igpu.md and docs/igpu, -c 512, -fa 1, base: CPU -ub 512 with an f16 cache:
#    CPU -ub 256 (noise floor); prefill -ub 512 and -b 2048 -ub 2048: fork / fork off; Qwen models: q8_0 cache
#    (CPU and fork); Lunar Lake: decode -ub 1 fork / fork off ($DecChunks chunks)
#    Models: gpt-oss-20b, Qwen3.6-35B-A3B UD-IQ3_S, Qwen3-Coder-30B-A3B, Qwen4-35B-A3B (QSA, row-list attention at
#    -ub 512), Qwen3.8-27B (Lunar Lake, dense); missing ones are skipped. Gemma 4 it is left out (raw text, mtp-kld.md).
# Clones / updates branch igpu in D:\a\igpu-main and builds there.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\kld-release.ps1
# About 2 hours, on AC. Send back the folder as a zip (the .kld base files are deleted at the end).

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Chunks      = 20,
    [int]$DecChunks   = 6,
    [int]$PoolMB      = 4096,
    [switch]$NoTests
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "kld-release-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
$ForkDir = Join-Path $Root "igpu-main"
function Find-Bin([string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $ForkDir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}
# all output into files (PowerShell drops lines of native stderr otherwise)
function Run-Ppl([string]$name, $Model, [hashtable]$envs, [string]$extra, [int]$n) {
    Set-VkEnv $envs
    $out = Join-Path $OutDir ($name + ".log")
    $err = Join-Path $OutDir ($name + ".err")
    $pargs = '-m "' + $Model.FullName + '" -f "' + $Txt + '" -c 512 --chunks ' + $n + ' -fa 1 ' + $extra
    $p = Start-Process -FilePath $Ppl -ArgumentList $pargs -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    Clear-VkEnv
    return @{ Text = (Get-Content $out -Raw -Encoding UTF8) + "`n" + (Get-Content $err -Raw -Encoding UTF8); Code = $p.ExitCode }
}
function Get-Num([string]$text, [string]$pat) { if ($text -match $pat) { return $Matches[1] } else { return "-" } }
# "value +- error": any sign character and any spacing between the numbers
function Get-Pm([string]$text, [string]$label) {
    if ($text -match ($label + '\s*:\s*(-?[\d.]+)\s+\S+\s+(-?[\d.na()-]+)')) { return $Matches[1] + " +/- " + $Matches[2] } else { return "-" }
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
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target test-backend-ops llama-perplexity"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
$Lunar = $gpu.Name -match '1[34]0V'
Log ("# Release check (" + $(if ($Lunar) { "Lunar Lake" } else { "Meteor Lake" }) + ") $Stamp")
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$Tbo = Find-Bin "test-backend-ops.exe"
$Ppl = Find-Bin "llama-perplexity.exe"
if (-not $Ppl -or -not $Tbo) { Log "binaries missing, see build.log"; exit 1 }
Log ("- -c 512, -fa 1, " + $Chunks + " chunks (prefill), " + $DecChunks + " chunks (decode)")
Log ""

if (-not $NoTests) {
    Log "## test-backend-ops (Vulkan0)"
    Log ""
    foreach ($op in @("MUL_MAT", "MUL_MAT_ID", "MUL_MAT_ID_FUSION", "ADD_ID", "FLASH_ATTN_EXT")) {
        Write-Host ("test-backend-ops " + $op)
        $out = & $Tbo -o $op -b Vulkan0 2>&1 | Out-String
        $out | Set-Content -Encoding UTF8 (Join-Path $OutDir ("tbo-" + $op + ".log"))
        $m = [regex]::Match($out, '(\d+)/(\d+) tests passed')
        Log ("- " + $op + ": " + $(if ($m.Success) { $m.Value } else { "no summary" }) + ", FAIL lines " + ([regex]::Matches($out, 'FAIL')).Count)
    }
    Log ""
}

$Txt = Join-Path $OutDir "text.md"
$parts = @(Join-Path $ForkDir "README-igpu.md") + @(Get-ChildItem -Path (Join-Path $ForkDir "docs\igpu") -Filter *.md | Sort-Object Name | ForEach-Object { $_.FullName })
($parts | ForEach-Object { Get-Content $_ -Raw -Encoding UTF8 }) -join "`n`n" | Set-Content -Encoding UTF8 $Txt

$Specs = @("gpt-oss-20b-UD-Q4_K_XL.gguf", "Qwen3.6-35B-A3B-UD-IQ3_S.gguf", "Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf", "Qwen4-35B-A3B-*.gguf")
if ($Lunar) { $Specs += "Qwen3.8-27B-UD-Q3_K_XL.gguf" }
$Models = @()
foreach ($pat in $Specs) {
    $f = Get-ChildItem -Path $ModelDir -Filter $pat -Recurse -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -notmatch '-0000[2-9]-of-' } | Sort-Object Name | Select-Object -First 1
    if (-not $f) { Log ("- " + $pat + " not found, skipped"); continue }
    $Models += @{ File = $f; Short = ($f.Name -replace '-00001-of-\d+', '' -replace '\.gguf$', '') }
}

if ($Lunar) {
    $On  = @{}
    $Off = @{ GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT = "1"; GGML_VK_GDN_TB = "1"; GGML_VK_GDN_COPY_V = "-1"; GGML_VK_NO_MOE_W_FUSE = "1" }
    $DecOff = @{ GGML_VK_XE2_MMVQ_LEGACY = "1"; GGML_VK_XE2_FA_PH2_OLD_SHAPE = "1"; GGML_VK_MOE_FUSE_MMVQ = "1" }
} else {
    $On  = @{ GGML_VK_EARLY_POOL_MB = "" + $PoolMB }
    $Off = @{ GGML_VK_MMQID_W8 = "0"; GGML_VK_MMQ_REG = "0"; GGML_VK_MMQID_REG = "0"; GGML_VK_LPG_FA = "0"; GGML_VK_MOE_FUSE_MMVQ = "1";
              GGML_VK_NO_MOE_W_FUSE = "1"; GGML_VK_EARLY_POOL_MB = "" + $PoolMB }
}
$Q8  = ' -ctk q8_0 -ctv q8_0'
$Vk  = ' -ngl 99'
$Cpu = ' -ngl 0 --no-op-offload'

Log "## KLD against CPU logits"
Log ""
Log "| model | run | chunks | PPL | PPL(Q)/PPL(base) | mean KLD | same top |"
Log "|---|---|---|---|---|---|---|"
foreach ($m in $Models) {
    $base = Join-Path $OutDir ($m.Short + "-base.kld")
    Write-Host ($m.Short + " CPU base")
    $r = Run-Ppl ($m.Short + "-cpu-base") $m.File @{} ($Cpu + ' -b 512 -ub 512 --kl-divergence-base "' + $base + '"') $Chunks
    Log ("| " + $m.Short + " | CPU base | " + $Chunks + " | " + (Get-Num $r.Text 'Final estimate: PPL = ([\d.na]+ \+/- [\d.na]+)') + " | | | |")
    if (-not (Test-Path $base)) { Log ("| " + $m.Short + " | base not saved (exit " + $r.Code + ") | | | | | |"); continue }
    $oss = $m.Short -like "gpt-oss*"
    $runs = New-Object System.Collections.Generic.List[object]
    $runs.Add(@{ N = "CPU -ub 256 (noise floor)"; E = @{}; A = $Cpu + ' -b 512 -ub 256'; C = $Chunks })
    if (-not $oss) { $runs.Add(@{ N = "CPU q8_0 cache"; E = @{}; A = $Cpu + ' -b 512 -ub 512' + $Q8; C = $Chunks }) }
    $runs.Add(@{ N = "fork -ub 512"; E = $On; A = $Vk + ' -b 512 -ub 512'; C = $Chunks })
    $runs.Add(@{ N = "fork off -ub 512"; E = $Off; A = $Vk + ' -b 512 -ub 512'; C = $Chunks })
    $runs.Add(@{ N = "fork -ub 2048"; E = $On; A = $Vk + ' -b 2048 -ub 2048'; C = $Chunks })
    $runs.Add(@{ N = "fork off -ub 2048"; E = $Off; A = $Vk + ' -b 2048 -ub 2048'; C = $Chunks })
    if (-not $oss) { $runs.Add(@{ N = "fork q8_0 cache -ub 512"; E = $On; A = $Vk + ' -b 512 -ub 512' + $Q8; C = $Chunks }) }
    if ($Lunar) {
        $runs.Add(@{ N = "decode -ub 1, fork"; E = @{}; A = $Vk + ' -b 512 -ub 1'; C = $DecChunks })
        $runs.Add(@{ N = "decode -ub 1, fork off"; E = $DecOff; A = $Vk + ' -b 512 -ub 1'; C = $DecChunks })
    }
    foreach ($rn in $runs) {
        Write-Host ($m.Short + " " + $rn.N)
        $r = Run-Ppl ($m.Short + "-" + ($rn.N -replace '[ ,()-]+', '_')) $m.File $rn.E ($rn.A + ' --kl-divergence --kl-divergence-base "' + $base + '"') $rn.C
        Log ("| " + $m.Short + " | " + $rn.N + " | " + $rn.C + " | " + (Get-Pm $r.Text 'Mean PPL\(Q\)') + " | " +
             (Get-Pm $r.Text 'Mean PPL\(Q\)/PPL\(base\)') + " | " + (Get-Pm $r.Text 'Mean\s+KLD') + " | " +
             (Get-Pm $r.Text 'Same top p') + " % |")
    }
    # Qwen4: did the row-list attention run (-ub 512 is one sequence)
    if ($m.Short -like "Qwen4*") {
        $t = Get-Content (Join-Path $OutDir ($m.Short + "-fork_ub_512.err")) -Raw -Encoding UTF8
        $w = $(if ($t -match 'Flash Attention over K/V rows enabled') { "enabled" } elseif ($t -match 'K/V rows not supported') { "not supported (CPU)" } else { "no line" })
        Log ("| " + $m.Short + " | row-list attention at -ub 512: " + $w + " | | | | | |")
    }
    Remove-Item $base -ErrorAction SilentlyContinue
}
Log ""
Log "A fork run is fine if its KLD and same top are like the fork-off run of the same kind and near the CPU noise floor."
Log "Decode runs score fewer chunks, compare them with each other; the q8_0 runs include the error of the cache itself."
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
