# lunar-iq3s-lv4.ps1 - Lunar Lake: is upstream #34104 (IQ3_S / IQ3_XXS dequant with LOAD_VEC_A=8) the slower MoE matmul?
#
# On Lunar Lake the MoE prefill runs the f16 XMX matmul (mul_mm.comp, coopmat), not MMQ: the IQ3_S weights are
# dequantized into shared memory. Upstream #34104 changed IQ3_S and IQ3_XXS from 4 to 8 values per load
# (LOAD_VEC_A=8). Both versions are still in the shader; this builds a probe with LOAD_VEC_A=4 for these two types
# (one line in vulkan-shaders-gen.cpp) and compares old, new and probe.
#   old   = D:\a\igpu-rt   (b1bb8a5f0, LOAD_VEC_A=4)
#   new   = D:\a\igpu-next (LOAD_VEC_A=8)
#   probe = D:\a\igpu-probe, a worktree of igpu-next with the line changed (created here; the first configure
#           downloads shaderc, the first build takes a while)
# Then test-backend-ops for IQ3_S / IQ3_XXS with the probe, and pp512 of three models, $Rounds alternating rounds,
# then once each with GGML_VK_PERF_LOGGER=1 for Gemma-4.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\lunar-iq3s-lv4.ps1
# About 30-45 min, on AC power. Send back the result folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 4
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "lunar-iq3s-lv4-$Stamp"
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
    $p = Join-Path $ModelDir $name
    if (Test-Path $p) { return $p }
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { return $f.FullName } else { return $null }
}

# cmake runs in a Visual Studio developer environment (vcvars64) when it is not on PATH
$VcVars = $null
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $vsw = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vsw) {
        $vs = & $vsw -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) { $p = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"; if (Test-Path $p) { $VcVars = $p } }
    }
}
function Build([string]$dir, [string]$tag) {
    $blog = Join-Path $OutDir ("build-" + $tag + ".log")
    $conf = $(if (Test-Path (Join-Path $dir "build\CMakeCache.txt")) { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " })
    $cmd = $conf + "cmake --build build --config Release -j --target test-backend-ops llama-bench"
    $t0 = Get-Date
    Push-Location $dir
    if ($VcVars) {
        cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 $blog
    } elseif (Get-Command cmake -ErrorAction SilentlyContinue) {
        cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 $blog
    } else {
        Pop-Location
        "cmake not found on PATH and no Visual Studio with C++ tools found" | Out-File -Encoding UTF8 $blog
        return $false
    }
    $code = $LASTEXITCODE
    Pop-Location
    $exe = Find-Bin $dir "llama-bench.exe"
    if (-not $exe) { Log "- build $tag : no llama-bench.exe (exit $code), see build-$tag.log"; return $false }
    Log ("- build " + $tag + ": exit " + $code + ", " + [int]((Get-Date) - $t0).TotalSeconds + " s")
    return ($code -eq 0)
}

Clear-VkEnv
Log "# Lunar Lake, IQ3_S / IQ3_XXS dequant with LOAD_VEC_A=4 (probe) vs 8 (upstream #34104) $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"

$OldDir   = Join-Path $Root "igpu-rt"
$NewDir   = Join-Path $Root "igpu-next"
$ProbeDir = Join-Path $Root "igpu-probe"

# probe worktree at the commit of igpu-next, with the one line changed
Push-Location $NewDir
$newHead = git rev-parse HEAD
if (-not (Test-Path $ProbeDir)) { git worktree add --detach $ProbeDir $newHead 2>&1 | Out-Null }
Pop-Location
Push-Location $ProbeDir
git checkout -q --detach $newHead 2>&1 | Out-Null
git checkout -q -- . 2>&1 | Out-Null
Pop-Location
$gen = Join-Path $ProbeDir "ggml\src\ggml-vulkan\vulkan-shaders\vulkan-shaders-gen.cpp"
$src = [System.IO.File]::ReadAllText($gen)
$pat = 'type_name == "iq3_xxs" || type_name == "iq3_s" || '
if (-not $src.Contains($pat)) { Log "- probe: the line of #34104 was not found in vulkan-shaders-gen.cpp"; exit 1 }
[System.IO.File]::WriteAllText($gen, $src.Replace($pat, ""))
Push-Location $ProbeDir
git diff --stat | Out-File -Encoding UTF8 (Join-Path $OutDir "probe-diff.txt")
git diff | Out-File -Encoding UTF8 -Append (Join-Path $OutDir "probe-diff.txt")
Pop-Location
Log "- probe: lut_load_vec_a() without iq3_xxs / iq3_s (LOAD_VEC_A=4 again)"
if (-not (Build $ProbeDir "probe")) { Log "- probe build failed"; exit 1 }

$Builds = [ordered]@{
    "old"   = @{ Dir = $OldDir }
    "new"   = @{ Dir = $NewDir }
    "probe" = @{ Dir = $ProbeDir }
}
foreach ($b in @($Builds.Keys)) {
    $Builds[$b].Bin = Find-Bin $Builds[$b].Dir "llama-bench.exe"
    if (-not $Builds[$b].Bin) { Log "llama-bench.exe not found for $b"; exit 1 }
    Push-Location $Builds[$b].Dir
    $h = git log -1 --format="%h %s"
    Pop-Location
    Log "- $b : $h"
}
Log ""

# correctness of the probe (the XMX matmul path is the default on this GPU)
Log "## test-backend-ops with the probe"
Log ""
$tbo = Find-Bin $ProbeDir "test-backend-ops.exe"
foreach ($op in @("MUL_MAT", "MUL_MAT_ID")) {
    Clear-VkEnv
    $out = & $tbo -o $op -b Vulkan0 -p "type_a=iq3_(s|xxs)" 2>&1 | Out-String
    $out | Set-Content -Encoding UTF8 (Join-Path $OutDir ("tbo-" + $op + ".log"))
    $m = [regex]::Match($out, '(\d+)/(\d+) tests passed')
    $f = ([regex]::Matches($out, 'FAIL')).Count
    Log ("- " + $op + " iq3_s / iq3_xxs: " + $(if ($m.Success) { $m.Value } else { "no summary" }) + ", FAIL lines " + $f)
}
Log ""

$Cases = @(
    @{ Model = "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf"; Tag = "gemma" },
    @{ Model = "Qwen3.6-35B-A3B-UD-IQ3_S.gguf"; Tag = "qwen-iq3s" },
    @{ Model = "Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf"; Tag = "qwen-iq2xxs" }
)
$rx = '\|\s+pp512\s+\|\s+([\d\.]+)'
Log "## pp512 t/s, median (each round)"
Log ""
Log "| model | old | new | probe | new / old | probe / old |"
Log "|---|---|---|---|---|---|"
foreach ($c in $Cases) {
    $mp = Find-Model $c.Model
    if (-not $mp) { Log ("| " + $c.Model + " | not found | | | | |"); continue }
    $bargs = @("-m", $mp, "-ngl", "99", "-r", "1", "-p", "512", "-n", "0")
    $st = @{ "old" = @(); "new" = @(); "probe" = @() }
    for ($i = 0; $i -lt $Rounds; $i++) {
        $ord = @("old", "new", "probe")
        if ($i % 2 -eq 1) { [array]::Reverse($ord) }
        foreach ($b in $ord) {
            Write-Host ($c.Tag + " round " + ($i + 1) + " " + $b)
            Clear-VkEnv
            $out = & $Builds[$b].Bin @bargs 2>&1 | Out-String
            $out | Add-Content -Encoding UTF8 (Join-Path $OutDir ("raw-" + $c.Tag + "-" + $b + ".log"))
            $m = [regex]::Match($out, $rx)
            if ($m.Success) { $st[$b] += [double]$m.Groups[1].Value; Write-Host ("  " + $m.Groups[1].Value) } else { Write-Host "  no result" }
        }
    }
    $md = @{}
    $cell = @{}
    foreach ($b in @("old", "new", "probe")) {
        $md[$b] = Median $st[$b]
        $cell[$b] = ("{0:N1}" -f $md[$b]) + " (" + (($st[$b] | ForEach-Object { "{0:N1}" -f $_ }) -join " ") + ")"
    }
    $r1 = if ($md["old"] -and $md["new"]) { "{0:N3}x" -f ($md["new"] / $md["old"]) } else { "" }
    $r2 = if ($md["old"] -and $md["probe"]) { "{0:N3}x" -f ($md["probe"] / $md["old"]) } else { "" }
    Log ("| " + $c.Model + " | " + $cell["old"] + " | " + $cell["new"] + " | " + $cell["probe"] + " | " + $r1 + " | " + $r2 + " |")
}
Log ""

function Op-Us([string]$text, [string]$pat) {
    $ms = [regex]::Matches($text, [regex]::Escape($pat) + '[^\r\n]*?:\s+(\d+) x ([\d\.]+) us')
    if ($ms.Count -eq 0) { return $null }
    return [double]$ms[$ms.Count - 1].Groups[2].Value
}
$mp = Find-Model "gemma-4-26B-A4B-it-UD-IQ4_NL.gguf"
if ($mp) {
    Log "## Gemma-4 pp512 perf logger, us per call (last graph)"
    Log ""
    Log "| build | MoE IQ3_S gate_up | MoE IQ4_NL down |"
    Log "|---|---|---|"
    $bargs = @("-m", $mp, "-ngl", "99", "-r", "1", "-p", "512", "-n", "0")
    foreach ($b in @("old", "new", "probe")) {
        Write-Host ("perf " + $b)
        Clear-VkEnv
        $env:GGML_VK_PERF_LOGGER = "1"
        $out = & $Builds[$b].Bin @bargs 2>&1 | Out-String -Width 8192
        Clear-VkEnv
        $out | Set-Content -Encoding UTF8 (Join-Path $OutDir ("perf-gemma-" + $b + ".log"))
        $a = Op-Us $out "MUL_MAT_ID iq3_s m=1408"
        $d = Op-Us $out "MUL_MAT_ID iq4_nl m=2816"
        Log ("| " + $b + " | " + $(if ($a) { "{0:N0}" -f $a } else { "-" }) + " | " + $(if ($d) { "{0:N0}" -f $d } else { "-" }) + " |")
    }
    Log ""
}
Log "Done. Output folder: $OutDir. Send it back as a zip."
