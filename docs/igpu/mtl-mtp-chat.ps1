# mtl-mtp-chat.ps1 - Meteor Lake: MTP against no drafting with a chat-formatted prompt (Qwen3.6 ended at once on the
# raw prompt of mtl-mtp-verify.ps1: one token, then end of text)
#
# Uses the build in D:\a\igpu-main (llama-completion, llama-speculative-simple from mtl-mtp-verify.ps1).
# The prompt is the README excerpt as a user turn of the Qwen chat format, thinking closed, greedy, 256 tokens.
# Runs $Rounds rounds alternating: no drafting, MTP n-max 1 / 2 / 3.
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-mtp-chat.ps1  [-Model <file>] [-Extra "-lm none -lzm on"]
# About 15-25 min per model, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$Model    = "D:\LLM\models\mtp-Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
    [string]$Extra    = "",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-mtp-chat-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
$ForkDir = Join-Path $Root "igpu-main"
function Find-Bin([string]$exe) {
    foreach ($d in @("build\bin\Release", "build\bin")) { $p = Join-Path $ForkDir (Join-Path $d $exe); if (Test-Path $p) { return $p } }
    return $null
}

Clear-VkEnv
$Comp = Find-Bin "llama-completion.exe"
$Spec = Find-Bin "llama-speculative-simple.exe"
Log "# Meteor Lake: MTP with a chat prompt $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Push-Location $ForkDir; Log ("- build: " + $ForkDir + " @ " + (git log -1 --format="%h %s")); Pop-Location
Log "- model: $Model $Extra"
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
$Pool = @{ GGML_VK_EARLY_POOL_MB = "" + $PoolMB }
$Runs = @("none", "1", "2", "3")
$Res = @{}
for ($r = 0; $r -lt $Rounds; $r++) {
    $ord = @($Runs)
    if ($r % 2 -eq 1) { [array]::Reverse($ord) }
    foreach ($k in $ord) {
        Write-Host ("round " + ($r + 1) + " n-max " + $k)
        Set-VkEnv $Pool
        $log = Join-Path $OutDir ("gen-" + $k + "-r" + ($r + 1) + ".log")
        if ($k -eq "none") {
            & $Comp @Common -no-cnv 2>&1 | Out-File -Encoding UTF8 $log
        } else {
            & $Spec @Common --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max $k --spec-draft-p-min 0.6 2>&1 | Out-File -Encoding UTF8 $log
        }
        Clear-VkEnv
        $t = (Get-Content $log -Raw -Encoding UTF8) -replace "`r", ""
        if (-not $Res.ContainsKey($k)) { $Res[$k] = @{ Ts = @(); Acc = @(); N = @() } }
        if ($k -eq "none") {
            $m = [regex]::Matches($t, '(?m)^[^\n]*\beval time =\s*([\d\.]+) ms /\s*(\d+) runs')
            if ($m.Count) { $g = $m[$m.Count - 1].Groups; $Res[$k].Ts += 1000.0 * [double]$g[2].Value / [double]$g[1].Value; $Res[$k].N += [int]$g[2].Value }
        } else {
            $m = [regex]::Match($t, 'decoded\s+(\d+) tokens in\s+([\d\.]+) seconds')
            $a = [regex]::Match($t, 'accept\s*=\s*([\d\.]+)%')
            if ($m.Success) { $Res[$k].Ts += [double]$m.Groups[1].Value / [double]$m.Groups[2].Value; $Res[$k].N += [int]$m.Groups[1].Value }
            if ($a.Success) { $Res[$k].Acc += [double]$a.Groups[1].Value }
        }
    }
}
Log "| run | rounds | tokens | decode t/s (median) | vs no drafting | accept |"
Log "|---|---|---|---|---|---|"
$b0 = Median $Res["none"].Ts
foreach ($k in $Runs) {
    if (-not $Res.ContainsKey($k) -or -not $Res[$k].Ts.Count) { Log ("| " + $k + " | 0 | | no result | | |"); continue }
    $v = Median $Res[$k].Ts
    $name = $(if ($k -eq "none") { "no drafting" } else { "MTP n-max " + $k })
    Log ("| " + $name + " | " + $Res[$k].Ts.Count + " | " + (($Res[$k].N | ForEach-Object { "" + $_ }) -join "/") + " | " + ("{0:N2}" -f $v) + " | " +
         $(if ($b0) { "{0:N3}x" -f ($v / $b0) } else { "-" }) + " | " + $(if ($Res[$k].Acc.Count) { ("{0:N1}%" -f (Median $Res[$k].Acc)) } else { "" }) + " |")
}
Log ""
Log "tokens: generated per round; fewer than 256 means the model ended early, and its t/s is not comparable."
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
