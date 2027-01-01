# server-log-check.ps1 - how much of each llama-server request was prompt processing, and how often the whole
# prompt was processed again (hybrid / recurrent models such as Qwen4 or Qwen3.6 can only go back to a checkpoint)
#
# Reads llama-server logs (stderr, as written by the server or redirected to a file). Per request ("task") it uses the
# info lines: prompt eval time (tokens processed), eval time (tokens generated), stop processing (n_tokens in the slot
# at the end, about prompt + generated). With -lv 4 (trace) it also counts the checkpoint lines:
# "forcing full prompt re-processing", "restored context checkpoint", "erasing old context checkpoint".
#   powershell -ExecutionPolicy Bypass -File .\server-log-check.ps1 -Log <file> [-Log <file2> ...] [-Out <folder>]
# Writes server-log-check-<time>\summary.md and requests.csv. Nothing is sent anywhere; send back summary.md.

param(
    [Parameter(Mandatory = $true)][string[]]$Log,
    [string]$Out = ""
)

$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = $(if ($Out) { $Out } else { Join-Path (Get-Location) "server-log-check-$Stamp" })
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Say([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }

Say "# llama-server log check $Stamp"
Say ""
$Reqs = New-Object System.Collections.Generic.List[object]
$Trace = @{ full = 0; restored = 0; erased = 0; created = 0 }
$Fit = 0
foreach ($f in $Log) {
    if (-not (Test-Path $f)) { Say "- $f not found"; continue }
    $raw = [System.IO.File]::ReadAllBytes((Resolve-Path $f))
    $text = $(if ($raw.Length -ge 2 -and $raw[0] -eq 0xFF -and $raw[1] -eq 0xFE) { [System.Text.Encoding]::Unicode.GetString($raw) } else { [System.Text.Encoding]::UTF8.GetString($raw) })
    $lines = $text -split "`r?`n"
    Say ("- " + $f + ": " + $lines.Count + " lines")
    # the prompt and eval lines of one task come in order; stop processing comes after them
    $cur = @{}
    foreach ($l in $lines) {
        if ($l -match 'forcing full prompt re-processing') { $Trace.full++ }
        if ($l -match 'restored context checkpoint \(') { $Trace.restored++ }
        if ($l -match 'erasing old context checkpoint') { $Trace.erased++ }
        if ($l -match 'created context checkpoint') { $Trace.created++ }
        if ($l -match 'n_ctx_slot = (\d+)') { $Fit = [int]$Matches[1] }
        $m = [regex]::Match($l, 'task (\d+) \|\s+prompt eval time =\s*([\d\.]+) ms /\s*(\d+) tokens')
        if ($m.Success) { $cur = @{ File = [System.IO.Path]::GetFileName($f); Task = [int]$m.Groups[1].Value; PpMs = [double]$m.Groups[2].Value; Pp = [int]$m.Groups[3].Value }; continue }
        $m = [regex]::Match($l, 'task (\d+) \|\s+eval time =\s*([\d\.]+) ms /\s*(\d+) tokens')
        if ($m.Success -and $cur.Task -eq [int]$m.Groups[1].Value) { $cur.TgMs = [double]$m.Groups[2].Value; $cur.Tg = [int]$m.Groups[3].Value; continue }
        $m = [regex]::Match($l, 'task (\d+) \| stop processing: n_tokens = (\d+)')
        if ($m.Success -and $cur.Task -eq [int]$m.Groups[1].Value) {
            $cur.Ctx = [int]$m.Groups[2].Value
            $Reqs.Add([pscustomobject]$cur); $cur = @{}
        }
    }
}
Say ""
if (-not $Reqs.Count) {
    Say "No requests found. The lines looked for: 'prompt eval time = ... ms / N tokens', 'eval time = ...', 'stop processing: n_tokens = N'."
    exit 0
}

# prompt = tokens in the slot at the end minus the generated ones; cached = prompt - processed
$rows = foreach ($r in $Reqs) {
    $tg = $(if ($r.Tg) { $r.Tg } else { 0 })
    $prompt = [Math]::Max($r.Ctx - $tg, $r.Pp)
    [pscustomobject]@{
        file = $r.File; task = $r.Task; prompt = $prompt; processed = $r.Pp; cached = $prompt - $r.Pp
        processed_share = $(if ($prompt) { [Math]::Round($r.Pp / $prompt, 3) } else { 0 })
        pp_s = [Math]::Round($r.PpMs / 1000, 2); generated = $tg; tg_s = [Math]::Round($(if ($r.TgMs) { $r.TgMs } else { 0 }) / 1000, 2)
    }
}
$rows | Export-Csv -NoTypeInformation -Encoding UTF8 (Join-Path $OutDir "requests.csv")

$n = @($rows).Count
$ppS = ($rows | Measure-Object pp_s -Sum).Sum
$tgS = ($rows | Measure-Object tg_s -Sum).Sum
Say ("Requests: " + $n + ", prompt processing " + ("{0:N0}" -f $ppS) + " s, generation " + ("{0:N0}" -f $tgS) + " s (prompt processing " +
     ("{0:N0}%" -f (100 * $ppS / [Math]::Max(0.001, $ppS + $tgS))) + " of the time).")
if ($Fit) { Say ("Slot context: " + $Fit + " tokens.") }
Say ""
# a request that processed most of a long prompt again
$big = @($rows | Where-Object { $_.prompt -ge 8192 })
$full = @($big | Where-Object { $_.processed_share -ge 0.5 })
Say ("Requests with a prompt of 8192 tokens or more: " + $big.Count + "; of them " + $full.Count + " processed half of the prompt or more again" +
     $(if ($full.Count) { " (" + ("{0:N0}" -f (($full | Measure-Object pp_s -Sum).Sum)) + " s of prompt processing)" } else { "" }) + ".")
Say ""
Say "| prompt size | requests | median processed | median share processed | prompt processing s |"
Say "|---|---|---|---|---|"
foreach ($b in @(@(0, 4096), @(4096, 16384), @(16384, 32768), @(32768, 65536), @(65536, 1000000000))) {
    $sel = @($rows | Where-Object { $_.prompt -ge $b[0] -and $_.prompt -lt $b[1] })
    if (-not $sel.Count) { continue }
    $label = $(if ($b[1] -ge 1000000000) { ">= " + $b[0] } else { "" + $b[0] + "-" + ($b[1] - 1) })
    Say ("| " + $label + " | " + $sel.Count + " | " + (Median ($sel | ForEach-Object { $_.processed })) + " | " +
         ("{0:N2}" -f (Median ($sel | ForEach-Object { $_.processed_share }))) + " | " + ("{0:N0}" -f (($sel | Measure-Object pp_s -Sum).Sum)) + " |")
}
Say ""
Say "The 15 requests with the longest prompt processing:"
Say ""
Say "| task | prompt | processed | cached | pp s | generated | tg s |"
Say "|---|---|---|---|---|---|---|"
foreach ($r in ($rows | Sort-Object pp_s -Descending | Select-Object -First 15)) {
    Say ("| " + $r.task + " | " + $r.prompt + " | " + $r.processed + " | " + $r.cached + " | " + $r.pp_s + " | " + $r.generated + " | " + $r.tg_s + " |")
}
Say ""
if ($Trace.full + $Trace.restored + $Trace.erased + $Trace.created) {
    Say ("Trace lines: full prompt re-processing " + $Trace.full + ", restored checkpoint " + $Trace.restored +
         ", created checkpoint " + $Trace.created + ", erased old checkpoint " + $Trace.erased + ".")
} else {
    Say "No checkpoint trace lines (they need -lv 4); the table above still shows how much of each prompt was processed."
}
Say ""
Say "processed: tokens of the prompt that were computed; cached: taken from the cache or a checkpoint. The prompt size is"
Say "estimated as the tokens in the slot at the end minus the generated tokens."
Say ("Done: " + $Summary)
