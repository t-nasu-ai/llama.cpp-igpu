# lunar-oss-dec.ps1 - Lunar Lake: gpt-oss decode (-ub 1) KLD over more chunks, igpu against the release build
#
# kld-release.ps1 gave gpt-oss decode -ub 1 fork 0.009193 +/- 0.002410 against fork off 0.006817 +/- 0.001294 over
# 6 chunks (the release check of igpu-b13899 had fork 0.004581 < fork off 0.006581, on an older text). Nothing in the
# decode path changed since the release, so this repeats the rows over $Chunks chunks with the current igpu build
# (D:\a\igpu-main) and the build in D:\a\igpu-next (its commit is logged; the release was 075a068).
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-oss-dec.ps1
# About 30-40 min, on AC. Send back the folder as a zip.

param(
    [string]$ModelDir = "D:\LLM\models",
    [string]$NewDir   = "D:\a\igpu-main",
    [string]$OldDir   = "D:\a\igpu-next",
    [int]$Chunks      = 20
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-oss-dec-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Find-Ppl([string]$dir) {
    foreach ($d in @("build\bin\Release", "Build\bin\Release", "build\bin")) { $p = Join-Path $dir (Join-Path $d "llama-perplexity.exe"); if (Test-Path $p) { return $p } }
    return $null
}
function Run-Ppl([string]$name, [string]$exe, [hashtable]$envs, [string]$extra) {
    Set-VkEnv $envs
    $out = Join-Path $OutDir ($name + ".log")
    $err = Join-Path $OutDir ($name + ".err")
    $pargs = '-m "' + $Model.FullName + '" -f "' + $Txt + '" -c 512 --chunks ' + $Chunks + ' -fa 1 ' + $extra
    $p = Start-Process -FilePath $exe -ArgumentList $pargs -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    Clear-VkEnv
    return @{ Text = (Get-Content $out -Raw -Encoding UTF8) + "`n" + (Get-Content $err -Raw -Encoding UTF8); Code = $p.ExitCode }
}
function Get-Num([string]$text, [string]$pat) { if ($text -match $pat) { return $Matches[1] } else { return "-" } }
function Get-Pm([string]$text, [string]$label) {
    if ($text -match ($label + '\s*:\s*(-?[\d.]+)\s+\S+\s+(-?[\d.na()-]+)')) { return $Matches[1] + " +/- " + $Matches[2] } else { return "-" }
}

Clear-VkEnv
$NewPpl = Find-Ppl $NewDir
$OldPpl = Find-Ppl $OldDir
if (-not $NewPpl) { Write-Host "llama-perplexity.exe not found under $NewDir (run kld-release.ps1 first)"; exit 1 }
$Model = Get-ChildItem -Path $ModelDir -Filter "gpt-oss-20b-UD-Q4_K_XL.gguf" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $Model) { Write-Host "gpt-oss-20b-UD-Q4_K_XL.gguf not found"; exit 1 }

Log "# Lunar Lake: gpt-oss decode -ub 1 KLD, $Chunks chunks $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Push-Location $NewDir; Log ("- new: " + $NewDir + " @ " + (git log -1 --format="%h %s")); Pop-Location
if ($OldPpl) { Push-Location $OldDir; Log ("- old: " + $OldDir + " @ " + (git log -1 --format="%h %s") + ", llama-perplexity " + (Get-Item $OldPpl).LastWriteTime.ToString("yyyy-MM-dd HH:mm")); Pop-Location }
else { Log ("- old: no llama-perplexity.exe under " + $OldDir + ", skipped") }
Log ""

$Txt = Join-Path $OutDir "text.md"
$parts = @(Join-Path $NewDir "README-igpu.md") + @(Get-ChildItem -Path (Join-Path $NewDir "docs\igpu") -Filter *.md | Sort-Object Name | ForEach-Object { $_.FullName })
($parts | ForEach-Object { Get-Content $_ -Raw -Encoding UTF8 }) -join "`n`n" | Set-Content -Encoding UTF8 $Txt

$base = Join-Path $OutDir "base.kld"
$r = Run-Ppl "cpu-base" $NewPpl @{} ('-ngl 0 --no-op-offload -b 512 -ub 512 --kl-divergence-base "' + $base + '"')
if (-not (Test-Path $base)) { Log ("base not saved (exit " + $r.Code + ")"); exit 1 }
$DecOff = @{ GGML_VK_XE2_MMVQ_LEGACY = "1"; GGML_VK_XE2_FA_PH2_OLD_SHAPE = "1"; GGML_VK_MOE_FUSE_MMVQ = "1" }
$runs = [ordered]@{
    "new, decode -ub 1, fork"     = @{ Exe = $NewPpl; Env = @{} }
    "new, decode -ub 1, fork off" = @{ Exe = $NewPpl; Env = $DecOff }
    "new, prefill -ub 512"        = @{ Exe = $NewPpl; Env = @{}; Ub = 512 }
}
if ($OldPpl) {
    $runs["old, decode -ub 1, fork"] = @{ Exe = $OldPpl; Env = @{} }
    $runs["old, decode -ub 1, fork off"] = @{ Exe = $OldPpl; Env = $DecOff }
}
Log "| run | PPL | PPL(Q)/PPL(base) | mean KLD | same top |"
Log "|---|---|---|---|---|"
foreach ($rn in $runs.Keys) {
    Write-Host $rn
    $ub = $(if ($runs[$rn].Ub) { $runs[$rn].Ub } else { 1 })
    $r = Run-Ppl ($rn -replace '[ ,()-]+', '_') $runs[$rn].Exe $runs[$rn].Env ('-ngl 99 -b 512 -ub ' + $ub + ' --kl-divergence --kl-divergence-base "' + $base + '"')
    Log ("| " + $rn + " | " + (Get-Pm $r.Text 'Mean PPL\(Q\)') + " | " + (Get-Pm $r.Text 'Mean PPL\(Q\)/PPL\(base\)') + " | " +
         (Get-Pm $r.Text 'Mean\s+KLD') + " | " + (Get-Pm $r.Text 'Same top p') + " % |")
}
Remove-Item $base -ErrorAction SilentlyContinue
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
