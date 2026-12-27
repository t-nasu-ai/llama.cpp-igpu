# mtl-kld-next.ps1 - Meteor Lake: KLD against CPU logits for igpu-next (the fork on upstream b13725)
#
# Rule (CLAUDE.md, Testing): before a release, KLD against CPU logits on real models, base from -ngl 0 --no-op-offload,
# with the fork's paths on and off. The runs of mtl-kld-rebase.ps1; lpg64 is in the tree now, so the gpt-oss lpg rows
# use the same build. "fork off" also sets GGML_VK_MOE_FUSE_MMVQ=1 (upstream's fused MoE down projection).
# Base from the CPU (-ngl 0 --no-op-offload, -ub 512, f16 cache), README-igpu.md and docs/igpu joined, -c 512, -fa 1.
#   CPU -ub 256 (noise floor); CPU q8_0 cache (the error of the cache itself, Qwen models)
#   prefill -b 2048 -ub 2048, $Chunks chunks: Vulkan fork / Vulkan fork off (int8 conversion, register matmuls,
#     flash_attn_lpg off, upstream's MoE fusion)
#   Qwen models: q8_0 cache -ub 512 fork / off; -ub 8 ($FewChunks chunks) fork / off; q8_0 cache -ub 16
#   gpt-oss: -ub 1 fork / MXFP4 byte loads; -ub 512 f16 and q8_0 cache, -ub 4 q8_0 cache (direct read) and -ub 4 with
#     splits of 64 keys, each lpg on / off
# Builds llama-perplexity in D:\a\igpu-next first (rebase2-check.ps1 made the build dir).
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-kld-next.ps1
# About 80-100 min. Send back the folder as a zip (the .kld base files are deleted at the end).

param(
    [string]$ForkDir  = "D:\a\igpu-next",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Chunks      = 20,
    [int]$FewChunks   = 4,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-kld-next-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { if ($k -like "GGML_*") { Set-Item "Env:$k" $h[$k] } } }
function Find-Bin([string]$exe, [string]$dir = $ForkDir) {
    foreach ($d in @("build\bin\Release", "Build\bin\Release", "build\bin")) {
        $p = Join-Path $dir (Join-Path $d $exe)
        if (Test-Path $p) { return $p }
    }
    return $null
}
# all output into files (PowerShell drops lines of native stderr otherwise)
function Run-Ppl([string]$name, $Model, [hashtable]$envs, [string]$extra, [int]$n) {
    Set-VkEnv $envs
    $out = Join-Path $OutDir ($name + ".log")
    $err = Join-Path $OutDir ($name + ".err")
    $pargs = '-m "' + $Model.FullName + '" -f "' + $Txt + '" -c 512 --chunks ' + $n + ' -fa 1 ' + $extra
    $exe = $(if ($envs.ContainsKey("__BIN")) { $envs["__BIN"] } else { $Ppl })
    $p = Start-Process -FilePath $exe -ArgumentList $pargs -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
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

Log "# Meteor Lake KLD, igpu-next $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Select-Object -First 1)
Log ("- GPU: " + $gpu.Name + ", driver " + $gpu.DriverVersion)
Push-Location $ForkDir
Log ("- fork: " + $ForkDir + " @ " + (git log -1 --format="%h %s"))
Log ("- local changes: " + ((git status --short --untracked-files=no) -join ", "))
Pop-Location
Log ("- llama-perplexity.exe " + (Get-Item $Ppl).LastWriteTime.ToString("yyyy-MM-dd HH:mm"))
Log ("- -c 512, -fa 1, " + $Chunks + " chunks (prefill), " + $FewChunks + " chunks (-ub 8 / -ub 1); early pool " + $PoolMB + " MB in the Vulkan runs")
Log ""

$Txt = Join-Path $OutDir "text.md"
$parts = @(Join-Path $ForkDir "README-igpu.md") + @(Get-ChildItem -Path (Join-Path $ForkDir "docs\igpu") -Filter *.md | Sort-Object Name | ForEach-Object { $_.FullName })
($parts | ForEach-Object { Get-Content $_ -Raw -Encoding UTF8 }) -join "`n`n" | Set-Content -Encoding UTF8 $Txt

$Specs = @("gpt-oss-20b-UD-Q4_K_XL.gguf", "Qwen3.6-35B-A3B-UD-IQ3_S.gguf", "Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf")
$Models = @()
foreach ($pat in $Specs) {
    $f = Get-ChildItem -Path $ModelDir -Filter $pat -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $f) { Log ("- " + $pat + " not found, skipped"); continue }
    $Models += @{ File = $f; Short = ($f.Name -replace '\.gguf$', '') }
}

$Pool = @{ GGML_VK_EARLY_POOL_MB = "" + $PoolMB }
$Off = @{ GGML_VK_MMQID_W8 = "0"; GGML_VK_MMQ_REG = "0"; GGML_VK_MMQID_REG = "0"; GGML_VK_LPG_FA = "0"; GGML_VK_MOE_FUSE_MMVQ = "1"; GGML_VK_EARLY_POOL_MB = "" + $PoolMB }
$Q8 = ' -ctk q8_0 -ctv q8_0'
$Vk = ' -ngl 99'
$Cpu = ' -ngl 0 --no-op-offload'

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
    $runs.Add(@{ N = "Vulkan fork -ub 2048"; E = $Pool; A = $Vk + ' -b 2048 -ub 2048'; C = $Chunks })
    $runs.Add(@{ N = "Vulkan fork off -ub 2048"; E = $Off; A = $Vk + ' -b 2048 -ub 2048'; C = $Chunks })
    if ($oss) {
        $runs.Add(@{ N = "Vulkan fork -ub 1"; E = $Pool; A = $Vk + ' -b 512 -ub 1'; C = $FewChunks })
        $runs.Add(@{ N = "Vulkan MXFP4 byte loads -ub 1"; E = @{ GGML_VK_MXFP4_MMVQ_WORD = "0"; GGML_VK_EARLY_POOL_MB = "" + $PoolMB }; A = $Vk + ' -b 512 -ub 1'; C = $FewChunks })
        if ($true) {
            foreach ($lp in @(@{ T = "-ub 512"; A = ' -b 512 -ub 512'; C = $Chunks; S = @{} },
                              @{ T = "q8_0 cache -ub 512"; A = ' -b 512 -ub 512' + $Q8; C = $Chunks; S = @{} },
                              @{ T = "q8_0 cache -ub 4"; A = ' -b 512 -ub 4' + $Q8; C = $FewChunks; S = @{} },
                              @{ T = "-ub 4 split 64"; A = ' -b 512 -ub 4'; C = $FewChunks; S = @{ GGML_VK_LPG_FA_SPLIT_MIN = "64" } })) {
                foreach ($on in @($true, $false)) {
                    $e = @{ GGML_VK_EARLY_POOL_MB = "" + $PoolMB }
                    foreach ($k in $lp.S.Keys) { $e[$k] = $lp.S[$k] }
                    if (-not $on) { $e["GGML_VK_LPG_FA"] = "0" }
                    $runs.Add(@{ N = "lpg " + $(if ($on) { "on" } else { "off" }) + " " + $lp.T; E = $e; A = $Vk + $lp.A; C = $lp.C })
                }
            }
        }
    } else {
        $runs.Add(@{ N = "Vulkan fork q8_0 cache -ub 512"; E = $Pool; A = $Vk + ' -b 512 -ub 512' + $Q8; C = $Chunks })
        $runs.Add(@{ N = "Vulkan fork off q8_0 cache -ub 512"; E = $Off; A = $Vk + ' -b 512 -ub 512' + $Q8; C = $Chunks })
        $runs.Add(@{ N = "Vulkan fork -ub 8"; E = $Pool; A = $Vk + ' -b 512 -ub 8'; C = $FewChunks })
        $runs.Add(@{ N = "Vulkan fork off -ub 8"; E = $Off; A = $Vk + ' -b 512 -ub 8'; C = $FewChunks })
        $runs.Add(@{ N = "Vulkan fork q8_0 cache -ub 16"; E = $Pool; A = $Vk + ' -b 512 -ub 16' + $Q8; C = $FewChunks })
    }
    foreach ($rn in $runs) {
        Write-Host ($m.Short + " " + $rn.N)
        $r = Run-Ppl ($m.Short + "-" + ($rn.N -replace '[ ,()]', '_' -replace '-', '')) $m.File $rn.E ($rn.A + ' --kl-divergence --kl-divergence-base "' + $base + '"') $rn.C
        Log ("| " + $m.Short + " | " + $rn.N + " | " + $rn.C + " | " + (Get-Pm $r.Text 'Mean PPL\(Q\)') + " | " +
             (Get-Pm $r.Text 'Mean PPL\(Q\)/PPL\(base\)') + " | " + (Get-Pm $r.Text 'Mean\s+KLD') + " | " +
             (Get-Pm $r.Text 'Same top p') + " % |")
    }
    Remove-Item $base -ErrorAction SilentlyContinue
}
Log ""
Log "The runs with fewer chunks are compared over those chunks only; compare fork with fork off of the same row type,"
Log "and lpg on with lpg off of the same setting."
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
