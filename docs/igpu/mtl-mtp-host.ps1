# mtl-mtp-host.ps1 - Meteor Lake: where the ~10.6 ms of CPU and waits per MTP step go
#
# Builds branch igpu-mtp-probe (LLAMA_PROBE_STEP=1: wall time per phase of a step in llama-speculative-simple, and per
# context the host time of graph build, input upload, graph compute call, event waits, synchronize and the h_nextn
# copy) in D:\a\igpu-mtpprobe. Measurement only, not for igpu.
# Per model, $Rounds rounds alternating: MTP n-max 1 and no drafting, chat prompt as in mtl-mtp-chat.ps1, greedy,
# 256 tokens, -fa 1, q8_0 cache, no perf logger.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-mtp-host.ps1  [-Only qwen36|qwen4]
# About 15-20 min plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096,
    [string]$Only     = ""
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-mtp-host-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv {
    Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -eq "LLAMA_PROBE_STEP" } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
}
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function F1($x) { if ($null -eq $x) { "-" } else { "{0:N1}" -f $x } }
function F2($x) { if ($null -eq $x) { "-" } else { "{0:N2}" -f $x } }
function Find-File([string]$name) {
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch '-0000[2-9]-of-' } | Sort-Object Name | Select-Object -First 1
    if ($f) { return $f } else { return $null }
}
$ForkDir = Join-Path $Root "igpu-mtpprobe"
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
    git clone --filter=blob:none -b igpu-mtp-probe https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu-mtp-probe 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
Write-Host "building $head"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) + "cmake --build build --config Release -j --target llama-completion llama-speculative-simple"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Meteor Lake: host time per MTP step $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1)
Log "- CPU: $($cpu.Name)"
$Comp = Find-Bin "llama-completion.exe"
$Spec = Find-Bin "llama-speculative-simple.exe"
if (-not $Comp -or -not $Spec) { Log "binaries missing, see build.log"; exit 1 }
Log ""

$Prompt = Join-Path $OutDir "prompt.txt"
$src = Get-Content (Join-Path $ForkDir "README-igpu.md") -Raw -Encoding UTF8
$body = $src.Substring(0, [Math]::Min(6000, $src.Length))
("<|im_start|>user`n" + $body + "`n`nSummarize the text above in ten bullet points.<|im_end|>`n<|im_start|>assistant`n<think>`n`n</think>`n`n") |
    Set-Content -Encoding UTF8 -NoNewline $Prompt

$Models = @(
    @{ File = "mtp-Qwen3.6-35B-A3B-UD-IQ3_S.gguf"; Tag = "qwen36"; Extra = @() },
    @{ File = "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"; Tag = "qwen4"; Extra = @("-lm", "none", "-lzm", "on") }
)
if ($Only) { $Models = @($Models | Where-Object { $_.Tag -eq $Only }) }
$SpecArgs = @("--spec-type", "draft-mtp", "--spec-draft-n-min", "0", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.6")
$Vars = @{ GGML_VK_EARLY_POOL_MB = "$PoolMB"; LLAMA_PROBE_STEP = "1" }

function Run([string]$exe, [string[]]$a, [string]$tag) {
    Set-VkEnv $Vars
    $a = @($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })
    $o = Join-Path $OutDir ($tag + ".out"); $e = Join-Path $OutDir ($tag + ".log")
    Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -Wait -RedirectStandardOutput $o -RedirectStandardError $e
    Clear-VkEnv
    return ((Get-Content $e -Raw) + "`n" + (Get-Content $o -Raw)) -replace "`r", ""
}
# "name value" pairs after a label, e.g. "ms per step: draft 1.0 target_decode 2.0"
function Pairs([string]$line, [string]$label) {
    $h = @{}
    $i = $line.IndexOf($label)
    if ($i -lt 0) { return $h }
    $rest = $line.Substring($i + $label.Length)
    $j = $rest.IndexOf("|"); if ($j -ge 0) { $rest = $rest.Substring(0, $j) }
    foreach ($m in [regex]::Matches($rest, '([a-z_]+) ([\d\.]+)')) { $h[$m.Groups[1].Value] = [double]$m.Groups[2].Value }
    return $h
}
function Counts([string]$line) {
    $h = @{}
    foreach ($m in [regex]::Matches($line, '([a-z_]+)=(\d+)')) { $h[$m.Groups[1].Value] = [double]$m.Groups[2].Value }
    return $h
}

foreach ($md in $Models) {
    $mf = Find-File $md.File
    if (-not $mf) { Log ("- " + $md.File + " not found, skipped"); Log ""; continue }
    Log ("## " + $mf.Name)
    Log ""
    $Common = @("-m", $mf.FullName, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "8192", "-b", "2048", "-ub", "1024",
                "-n", "256", "--temp", "0", "-f", $Prompt) + $md.Extra
    $res = @{ spec = @(); none = @() }
    for ($i = 0; $i -lt $Rounds; $i++) {
        $ord = $(if ($i % 2) { @("none", "spec") } else { @("spec", "none") })
        foreach ($k in $ord) {
            Write-Host ($md.Tag + " round " + ($i + 1) + " " + $k)
            $tag = $md.Tag + "-" + $k + "-r" + ($i + 1)
            if ($k -eq "spec") { $t = Run $Spec ($Common + $SpecArgs) $tag } else { $t = Run $Comp ($Common + @("-no-cnv")) $tag }
            $r = @{ Lines = @([regex]::Matches($t, '(?m)^.*probe-(step|draft).*$') | ForEach-Object { $_.Value.Trim() }) }
            $d = [regex]::Match($t, 'decoded\s+(\d+) tokens in\s+([\d\.]+) seconds')
            $acc = [regex]::Match($t, 'n_accept\s*=\s*(\d+)')
            if ($d.Success) { $r.N = [int]$d.Groups[1].Value; $r.S = [double]$d.Groups[2].Value }
            if ($acc.Success) { $r.Acc = [int]$acc.Groups[1].Value }
            $ev = [regex]::Matches($t, '\beval time =\s*([\d\.]+) ms /\s*(\d+) runs')
            if ($ev.Count) { $g = $ev[$ev.Count - 1].Groups; $r.MsTok = [double]$g[1].Value / [double]$g[2].Value }
            $res[$k] += $r
        }
    }

    Log "Raw probe lines (first round of each):"
    Log ""
    Log '```'
    foreach ($k in @("spec", "none")) { if ($res[$k].Count) { Log ("[" + $k + "]"); foreach ($l in $res[$k][0].Lines) { Log $l } } }
    Log '```'
    Log ""

    # per MTP step, median over the rounds
    $steps = @(); $phase = @{}; $ctx = @{}
    foreach ($r in $res.spec) {
        foreach ($l in $r.Lines) {
            if ($l -match 'probe-step steps=') {
                $c = Counts $l; $steps += $c["steps"]
                $p = Pairs $l "ms per step:"
                foreach ($k in $p.Keys) { if (-not $phase.ContainsKey($k)) { $phase[$k] = @() }; $phase[$k] += $p[$k] }
            } elseif ($l -match 'probe-draft calls=') {
                $p = Pairs $l "ms per call:"
                foreach ($k in $p.Keys) { $key = "draft " + $k; if (-not $phase.ContainsKey($key)) { $phase[$key] = @() }; $phase[$key] += $p[$k] }
            } elseif ($l -match 'probe-step ctx=(\w+)') {
                $name = $Matches[1]
                $c = Counts $l; $tot = Pairs $l "ms total:"
                # contexts of the fit check have no decodes
                if (-not $c["decodes"]) { continue }
                $st = $(if ($r.N -and $r.Acc) { $r.N - $r.Acc } else { $null })
                if (-not $st) { continue }
                foreach ($k in $tot.Keys) {
                    $key = $name + " " + $k
                    if (-not $ctx.ContainsKey($key)) { $ctx[$key] = @() }
                    $ctx[$key] += $tot[$k] / $st
                }
                foreach ($k in @("decodes", "builds", "syncs", "splits")) {
                    $key = $name + " n_" + $k
                    if (-not $ctx.ContainsKey($key)) { $ctx[$key] = @() }
                    $ctx[$key] += $c[$k] / $st
                }
            }
        }
    }
    $wall = Median @($res.spec | Where-Object { $_.N -and $_.Acc } | ForEach-Object { 1000.0 * $_.S / ($_.N - $_.Acc) })
    $tok = Median @($res.none | Where-Object { $_.MsTok } | ForEach-Object { $_.MsTok })
    Log ("MTP n-max 1: wall " + (F1 $wall) + " ms per step (steps " + (($steps | ForEach-Object { "" + $_ }) -join " / ") + "), no drafting " + (F1 $tok) + " ms per token.")
    Log ""
    Log "Phases of a step (llama-speculative-simple, wall, median ms per step):"
    Log ""
    Log "| phase | ms |"
    Log "|---|---|"
    foreach ($k in @("draft", "draft prep", "draft decode", "draft sample", "draft tail", "target_decode", "spec_process", "sample", "rest")) {
        Log ("| " + $k + $(if ($k -like "draft *") { " (per draft call)" } else { "" }) + " | " + (F2 (Median $phase[$k])) + " |")
    }
    Log ""
    Log "Per context, host time per step (ms; counts per step; median over the rounds; generation only, the counters are reset after the prompt):"
    Log ""
    Log "| context | decode | ubatch | build | inputs | compute | evwait | sync | nextn | decodes | builds | syncs | splits |"
    Log "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    foreach ($n in @("tgt", "mtp")) {
        $row = "| " + $n
        foreach ($k in @("decode", "ubatch", "build", "inputs", "compute", "evwait", "sync", "nextn")) { $row += " | " + (F2 (Median $ctx[$n + " " + $k])) }
        foreach ($k in @("decodes", "builds", "syncs", "splits")) { $row += " | " + (F2 (Median $ctx[$n + " n_" + $k])) }
        Log ($row + " |")
    }
    Log ""
    Log "Without drafting (per token, llama-completion, the prompt included; decode is not counted there):"
    Log ""
    $nt = @{}
    foreach ($r in $res.none) {
        foreach ($l in $r.Lines) {
            if ($l -match 'probe-step ctx=tgt' -and $l -notmatch 'decodes=0 ubatches=0') {
                $tot = Pairs $l "ms total:"
                foreach ($k in $tot.Keys) { if (-not $nt.ContainsKey($k)) { $nt[$k] = @() }; $nt[$k] += $tot[$k] / 256.0 }
            }
        }
    }
    Log ("| build | inputs | compute | sync |")
    Log "|---|---|---|---|"
    Log ("| " + (F2 (Median $nt["build"])) + " | " + (F2 (Median $nt["inputs"])) + " | " + (F2 (Median $nt["compute"])) + " | " + (F2 (Median $nt["sync"])) + " |")
    Log ""
}
Log "decode: the whole llama_process call; build: graph build and allocation (when the graph is not reused); inputs: set_inputs;"
Log "ubatch: process_ubatch (build, inputs and compute); compute: the graph compute call (recording and submitting); evwait: waits on the other context's events before the decode;"
Log "sync: waits for the GPU; nextn: copy of the hidden state rows to the host. GPU per step is in mtl-mtp-draft.ps1."
Log "draft prep / decode / sample / tail: inside the MTP draft() per call (decode = llama_process of the draft graph, sample = sampler and the batch for the next draft)."
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
