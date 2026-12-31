# mtl-mtp-draft.ps1 - Meteor Lake: where the ~16 ms of an MTP draft go (Qwen3.6 n-max 1: 84 ms per step against
# 67.7 ms for a 2-token batch)
#
# Uses the build in D:\a\igpu-main (llama-completion, llama-speculative-simple from mtl-mtp-verify.ps1).
# Chat prompt as in mtl-mtp-chat.ps1, greedy, 256 tokens, -fa 1, q8_0 cache.
# 1. wall time without the logger, $Rounds rounds alternating: no drafting, and MTP n-max $NMax
#    -> ms per token, ms per MTP step (step = one verify; steps = decoded - accepted)
# 2. the same MTP run with GGML_VK_PERF_LOGGER=1: GPU time per graph, split into the main model's graphs and the
#    MTP head's graphs (far fewer ops), one group per op count; per-op table of the MTP graphs
# 3. per step: GPU of the verify + GPU of the MTP graphs, against the wall time of 1; the rest is CPU work
#    (graph build, sampling over the vocabulary, copies) and waits
# stderr goes straight to a file (Start-Process), so long lines are not wrapped by PowerShell.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-mtp-draft.ps1  [-Model <file>] [-Extra "-lm none -lzm on"]
# About 10-15 min per model, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\mtp-Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
    [string]$Extra    = "",
    [int]$NMax        = 1,
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-mtp-draft-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function F0($x) { if ($null -eq $x) { "-" } else { "{0:N0}" -f $x } }
function F1($x) { if ($null -eq $x) { "-" } else { "{0:N1}" -f $x } }
$ForkDir = Join-Path $Root "igpu-main"
function Find-Bin([string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $ForkDir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}

Clear-VkEnv
$Comp = Find-Bin "llama-completion.exe"
$Spec = Find-Bin "llama-speculative-simple.exe"
Log "# Meteor Lake: MTP draft cost $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Push-Location $ForkDir; Log ("- build: " + $ForkDir + " @ " + (git log -1 --format="%h %s")); Pop-Location
Log "- model: $Model $Extra, n-max $NMax"
if (-not $Comp -or -not $Spec) { Log "binaries missing (run mtl-mtp-verify.ps1 first)"; exit 1 }
if (-not (Test-Path $Model)) { Log "model not found"; exit 1 }
Log ""

$Prompt = Join-Path $OutDir "prompt.txt"
$src = Get-Content (Join-Path $ForkDir "README-igpu.md") -Raw -Encoding UTF8
$body = $src.Substring(0, [Math]::Min(6000, $src.Length))
("<|im_start|>user`n" + $body + "`n`nSummarize the text above in ten bullet points.<|im_end|>`n<|im_start|>assistant`n<think>`n`n</think>`n`n") |
    Set-Content -Encoding UTF8 -NoNewline $Prompt

$Common = @("-m", $Model, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "8192", "-b", "2048", "-ub", "1024",
            "-n", "256", "--temp", "0", "-f", $Prompt)
if ($Extra) { $Common += ($Extra -split '\s+') }
$SpecArgs = @("--spec-type", "draft-mtp", "--spec-draft-n-min", "0", "--spec-draft-n-max", "$NMax", "--spec-draft-p-min", "0.6")
$Pool = @{ GGML_VK_EARLY_POOL_MB = "" + $PoolMB }

function Run([string]$exe, [string[]]$a, [hashtable]$vars, [string]$tag) {
    Set-VkEnv $vars
    $a = @($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })
    $o = Join-Path $OutDir ($tag + ".out"); $e = Join-Path $OutDir ($tag + ".log")
    Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -Wait -RedirectStandardOutput $o -RedirectStandardError $e
    Clear-VkEnv
    return ((Get-Content $e -Raw) + "`n" + (Get-Content $o -Raw)) -replace "`r", ""
}
function Spec-Stats([string]$t) {
    $d = [regex]::Match($t, 'decoded\s+(\d+) tokens in\s+([\d\.]+) seconds')
    $a = [regex]::Match($t, 'n_accept\s*=\s*(\d+)')
    $r = [regex]::Match($t, 'n_drafted\s*=\s*(\d+)')
    if (-not $d.Success -or -not $a.Success) { return $null }
    $n = [int]$d.Groups[1].Value; $acc = [int]$a.Groups[1].Value
    return @{ N = $n; S = [double]$d.Groups[2].Value; Acc = $acc; Drafted = $(if ($r.Success) { [int]$r.Groups[1].Value } else { 0 }); Steps = $n - $acc }
}

# 1. wall time
$Wall = @{ none = @(); spec = @() }
$SpecSt = @()
for ($i = 0; $i -lt $Rounds; $i++) {
    $ord = $(if ($i % 2) { @("spec", "none") } else { @("none", "spec") })
    foreach ($k in $ord) {
        Write-Host ("round " + ($i + 1) + " " + $k)
        if ($k -eq "none") {
            $t = Run $Comp ($Common + @("-no-cnv")) $Pool ("wall-none-r" + ($i + 1))
            $m = [regex]::Matches($t, '\beval time =\s*([\d\.]+) ms /\s*(\d+) runs')
            if ($m.Count) { $g = $m[$m.Count - 1].Groups; $Wall.none += [double]$g[1].Value / [double]$g[2].Value }
        } else {
            $t = Run $Spec ($Common + $SpecArgs) $Pool ("wall-spec-r" + ($i + 1))
            $s = Spec-Stats $t
            if ($s) { $SpecSt += $s; $Wall.spec += 1000.0 * $s.S / $s.Steps }
        }
    }
}
$msTok = Median $Wall.none
$msStep = Median $Wall.spec
Log "## 1. Wall time (no logger)"
Log ""
Log "| run | rounds | tokens | ms per token | ms per step | t/s | steps | drafted / accepted |"
Log "|---|---|---|---|---|---|---|---|"
Log ("| no drafting | " + $Wall.none.Count + " | 256 | " + (F1 $msTok) + " | | " + $(if ($msTok) { "{0:N2}" -f (1000.0 / $msTok) } else { "-" }) + " | | |")
foreach ($s in $SpecSt) {
    Log ("| MTP n-max " + $NMax + " | | " + $s.N + " | " + (F1 (1000.0 * $s.S / $s.N)) + " | " + (F1 (1000.0 * $s.S / $s.Steps)) + " | " +
         ("{0:N2}" -f ($s.N / $s.S)) + " | " + $s.Steps + " | " + $s.Drafted + " / " + $s.Acc + " |")
}
Log ""

# 2. perf logger
Write-Host "perf logger run"
$t = Run $Spec ($Common + $SpecArgs) (@{ GGML_VK_PERF_LOGGER = "1" } + $Pool) "perf-spec"
$ls = Spec-Stats $t
$blocks = @()
foreach ($b in ($t -split 'Vulkan Timings:' | Select-Object -Skip 1)) {
    $m = [regex]::Match($b, 'Total time: ([\d\.e\+]+) us')
    if (-not $m.Success) { continue }
    $b = $b.Substring(0, $m.Index)
    $lines = [regex]::Matches($b, '(?m)^([^\n:]+): (\d+) x ([\d\.e\+]+) us = ([\d\.e\+]+) us')
    $cnt = 0; $ns = @(); $ops = @{}; $lm = 0.0
    foreach ($l in $lines) {
        $cnt += [int]$l.Groups[2].Value
        $name = ($l.Groups[1].Value -replace '\s+', ' ').Trim()
        foreach ($nm in [regex]::Matches($name, ' n=(\d+) ')) { $ns += [int]$nm.Groups[1].Value }
        $key = (($name -replace ' batch=\d+', '') -replace '\(\d+,(\d+),\d+,\d+\)', '(..)')
        if (-not $ops.ContainsKey($key)) { $ops[$key] = 0.0 }
        $ops[$key] += [double]$l.Groups[4].Value
        if ($name -match ' m=(\d+) ' -and [int]$Matches[1] -ge 100000) { $lm += [double]$l.Groups[4].Value }
    }
    $mode = $(if ($ns.Count) { ($ns | Group-Object | Sort-Object Count -Descending | Select-Object -First 1).Name } else { "?" })
    $mx = $(if ($ns.Count) { ($ns | Measure-Object -Maximum).Maximum } else { 0 })
    $blocks += @{ T = [double]$m.Groups[1].Value; Cnt = $cnt; N = $mode; Max = $mx; Ops = $ops; Lm = $lm }
}
# skip the prompt graphs (n of the ops is the tokens times up to 64 here, a prompt has hundreds)
$dec = @($blocks | Where-Object { $_.Max -le 512 })
$maxCnt = $(if ($dec.Count) { ($dec | ForEach-Object { $_.Cnt } | Measure-Object -Maximum).Maximum } else { 0 })
foreach ($b in $dec) { $b.Kind = $(if ($b.Cnt -lt 0.3 * $maxCnt) { "mtp" } else { "main" }) }

Log "## 2. GPU time per graph (perf logger, n-max $NMax)"
Log ""
if ($ls) { Log ("logger run: " + $ls.N + " tokens, " + $ls.Steps + " steps, drafted / accepted " + $ls.Drafted + " / " + $ls.Acc + " (its wall time is not comparable)") }
Log ("graphs: " + $blocks.Count + " in all, " + $dec.Count + " without the prompt graphs")
Log ""
Log "| graph | ops per graph | count | per step | GPU us per graph (median) | of it output head | GPU us per step |"
Log "|---|---|---|---|---|---|---|"
$perStep = @{ main = 0.0; mtp = 0.0 }
# one group per op count: the token count of a graph is not in the op names
$groups = $dec | Group-Object { $_.Kind + " " + $_.Cnt } | Where-Object { $_.Count -ge 5 } | Sort-Object { $_.Group[0].Cnt }
foreach ($g in $groups) {
    $c = $g.Group.Count
    $med = Median ($g.Group | Select-Object -Skip $(if ($c -gt 6) { 2 } else { 0 }) | ForEach-Object { $_.T })
    $ps = $(if ($ls -and $ls.Steps) { $c / $ls.Steps } else { $null })
    $us = $(if ($null -ne $ps) { $ps * $med } else { $null })
    if ($null -ne $us) { $perStep[$g.Group[0].Kind] += $us }
    Log ("| " + $g.Group[0].Kind + " | " + $g.Group[0].Cnt + " | " + $c + " | " + $(if ($null -ne $ps) { "{0:N2}" -f $ps } else { "-" }) + " | " +
         (F0 $med) + " | " + (F0 (Median ($g.Group | ForEach-Object { $_.Lm }))) + " | " + (F0 $us) + " |")
}
Log ""

# per-op table of the MTP graphs, per token count
foreach ($g in ($groups | Where-Object { $_.Group[0].Kind -eq "mtp" })) {
    $acc = @{}
    foreach ($b in $g.Group) { foreach ($k in $b.Ops.Keys) { if (-not $acc.ContainsKey($k)) { $acc[$k] = @() }; $acc[$k] += $b.Ops[$k] } }
    $tot = Median ($g.Group | ForEach-Object { $_.T })
    Log ("Per op, MTP graphs with " + $g.Group[0].Cnt + " ops (" + $g.Group.Count + " graphs, median us per graph, total " + (F0 $tot) + "):")
    Log ""
    Log "| op | us | share |"
    Log "|---|---|---|"
    $rows = foreach ($k in $acc.Keys) { @{ K = $k; V = (Median $acc[$k]) } }
    foreach ($r in ($rows | Sort-Object { $_.V } -Descending | Select-Object -First 20)) {
        Log ("| " + $r.K + " | " + (F0 $r.V) + " | " + $(if ($tot) { "{0:N1}%" -f (100.0 * $r.V / $tot) } else { "" }) + " |")
    }
    Log ""
}

# 3. per MTP step
Log "## 3. Per MTP step"
Log ""
if ($msStep) {
    $gm = $perStep.main / 1000.0; $gd = $perStep.mtp / 1000.0
    Log "| part | ms |"
    Log "|---|---|"
    Log ("| wall time per step (1) | " + (F1 $msStep) + " |")
    Log ("| GPU, main model graphs (verify) | " + (F1 $gm) + " |")
    Log ("| GPU, MTP head graphs | " + (F1 $gd) + " |")
    Log ("| rest: CPU and waits | " + (F1 ($msStep - $gm - $gd)) + " |")
    Log ("| for reference: one token without drafting (1) | " + (F1 $msTok) + " |")
    Log ""
    Log "The logger serializes the ops and adds a timestamp per op, so its GPU times are a little high and the rest a little low."
}
Log ""
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
