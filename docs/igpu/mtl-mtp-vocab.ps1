# mtl-mtp-vocab.ps1 - Meteor Lake: MTP with a reduced draft LM head (upstream PR 31031, --spec-draft-vocab)
#
# Builds branch igpu-draft-vocab (igpu + PR 31031) in D:\a\igpu-dvocab. Test branch, not for igpu.
# Per model:
# 1. corpus: text the model writes for 10 prompts (Japanese, English, code, tool-call JSON; not the test prompts),
#    README-igpu.md, docs\igpu\*.md, some C++ and Python of the repo, and the text files in -Corpus if given
# 2. token lists of 32768 and 49152 ids: ids 0-255 (bytes), the chat and tool special tokens, then the most
#    frequent ids of the corpus, then the lowest unused ids (as scripts/build-draft-vocab.py does)
# 3. llama-speculative-simple MTP n-max 1 on 3 test prompts (Japanese, English, code), full head against the two
#    lists, $Rounds rounds alternating, greedy, 256 tokens. The output text must not change (the target verifies).
#   cd D:\a ; powershell -ExecutionPolicy Bypass -File .\mtl-mtp-vocab.ps1  [-Only qwen36|qwen4] [-Corpus <folder>]
# About 30-40 min per model plus the build, on AC. Send back the folder as a zip.

param(
    [string]$Root     = "D:\a",
    [string]$ModelDir = "D:\LLM\models",
    [string]$Corpus   = "",
    [int]$Rounds      = 2,
    [int]$PoolMB      = 4096,
    [string]$Only     = ""
)

$ErrorActionPreference = "Continue"
$Stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path (Get-Location) "mtl-mtp-vocab-$Stamp"
New-Item -ItemType Directory -Path $OutDir | Out-Null
$Summary = Join-Path $OutDir "summary.md"
function Log([string]$s) { Write-Host $s; Add-Content -Path $Summary -Value $s -Encoding UTF8 }
function Clear-VkEnv { Get-ChildItem Env: | Where-Object { $_.Name -like "GGML_VK_*" -or $_.Name -like "LLAMA_*" } | ForEach-Object { Remove-Item "Env:$($_.Name)" } }
function Set-VkEnv([hashtable]$h) { Clear-VkEnv; foreach ($k in $h.Keys) { Set-Item "Env:$k" $h[$k] } }
function Median($v) { $s = @($v | Sort-Object); $c = $s.Count; if (-not $c) { return $null }; if ($c % 2) { $s[[int](($c - 1) / 2)] } else { ($s[$c / 2 - 1] + $s[$c / 2]) / 2 } }
function Find-File([string]$name) {
    $f = Get-ChildItem -Path $ModelDir -Filter $name -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch '-0000[2-9]-of-' } | Sort-Object Name | Select-Object -First 1
    if ($f) { return $f } else { return $null }
}
$ForkDir = Join-Path $Root "igpu-dvocab"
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
    git clone --filter=blob:none -b igpu-draft-vocab https://github.com/t-nasu-ai/llama.cpp-igpu $ForkDir 2>&1 | Out-File -Encoding UTF8 $GitLog
}
if (-not (Test-Path (Join-Path $ForkDir ".git"))) { Write-Host "no clone in $ForkDir, see $GitLog"; Get-Content $GitLog; exit 1 }
Push-Location $ForkDir
git fetch origin igpu-draft-vocab 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
git checkout -q --detach FETCH_HEAD 2>&1 | Out-File -Encoding UTF8 -Append $GitLog
$head = git log -1 --format="%h %s"
Write-Host "building $head"
$cmd = $(if (Test-Path "build\CMakeCache.txt") { "" } else { "cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF && " }) +
       "cmake --build build --config Release -j --target llama-completion llama-speculative-simple llama-tokenize"
if ($VcVars) { cmd /c ('call "' + $VcVars + '" >nul && ' + $cmd) 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
else { cmd /c $cmd 2>&1 | Out-File -Encoding UTF8 (Join-Path $OutDir "build.log") }
$code = $LASTEXITCODE
Pop-Location

Log "# Meteor Lake: MTP with a reduced draft LM head $Stamp"
$gpu = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*Intel*" } | Select-Object -First 1)
Log "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Log "- build: $ForkDir @ $head, exit $code"
$Comp = Find-Bin "llama-completion.exe"
$Spec = Find-Bin "llama-speculative-simple.exe"
$Tok  = Find-Bin "llama-tokenize.exe"
if (-not $Comp -or -not $Spec -or -not $Tok) { Log "binaries missing, see build.log"; exit 1 }
Log ""

function Run([string]$exe, [string[]]$a, [string]$tag) {
    Set-VkEnv @{ GGML_VK_EARLY_POOL_MB = "$PoolMB" }
    $a = @($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })
    $o = Join-Path $OutDir ($tag + ".out"); $e = Join-Path $OutDir ($tag + ".log")
    Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -Wait -RedirectStandardOutput $o -RedirectStandardError $e
    Clear-VkEnv
    return @{ Err = ((Get-Content $e -Raw -Encoding UTF8) -replace "`r", ""); Out = ((Get-Content $o -Raw -Encoding UTF8) -replace "`r", "") }
}
function Chat([string]$user) {
    return "<|im_start|>user`n" + $user + "<|im_end|>`n<|im_start|>assistant`n<think>`n`n</think>`n`n"
}
function Write-Utf8([string]$path, [string]$text) { [System.IO.File]::WriteAllText($path, $text, (New-Object System.Text.UTF8Encoding($false))) }

# corpus prompts (the model writes the text the draft will have to predict)
$GenPrompts = @(
    [regex]::Unescape("Vulkan \u306e compute shader \u3067\u884c\u5217\u3068\u30d9\u30af\u30c8\u30eb\u306e\u7a4d\u3092\u901f\u304f\u3059\u308b\u65b9\u6cd5\u3092\u3001\u5171\u6709\u30e1\u30e2\u30ea\u3068\u30b5\u30d6\u30b0\u30eb\u30fc\u30d7\u306e\u89b3\u70b9\u304b\u3089\u65e5\u672c\u8a9e\u3067\u8aac\u660e\u3057\u3066\u304f\u3060\u3055\u3044\u3002"),
    [regex]::Unescape("\u6b21\u306e\u95a2\u6570\u3092\u8aad\u3093\u3067\u3001\u30d0\u30b0\u304c\u3042\u308c\u3070\u76f4\u3057\u3066\u304f\u3060\u3055\u3044\u3002`n``````python`ndef mean(xs):`n    return sum(xs) / len(xs) if xs else 0`n``````"),
    "Write a C++ function that parses a CSV line with quoted fields and returns a std::vector<std::string>. Explain the edge cases.",
    [regex]::Unescape("\u3042\u306a\u305f\u306f\u5929\u6c17\u3092\u8abf\u3079\u308b\u30c4\u30fc\u30eb get_weather(city: string) \u3092\u4f7f\u3048\u307e\u3059\u3002\u6771\u4eac\u3068\u5927\u962a\u306e\u660e\u65e5\u306e\u5929\u6c17\u3092\u8abf\u3079\u308b\u305f\u3081\u306e\u30c4\u30fc\u30eb\u547c\u3073\u51fa\u3057\u3092\u3001<tool_call> \u30bf\u30b0\u306e\u4e2d\u306b JSON \u3067\u66f8\u3044\u3066\u304f\u3060\u3055\u3044\u3002"),
    "Summarize the trade-offs between MoE and dense transformer models for inference on a laptop GPU with shared memory.",
    [regex]::Unescape("PowerShell \u3067\u3001\u30d5\u30a9\u30eb\u30c0\u5185\u306e\u30ed\u30b0\u30d5\u30a1\u30a4\u30eb\u304b\u3089 'error' \u3092\u542b\u3080\u884c\u3092\u6570\u3048\u3066\u3001\u30d5\u30a1\u30a4\u30eb\u3054\u3068\u306e\u4ef6\u6570\u3092\u8868\u306b\u3059\u308b\u30b9\u30af\u30ea\u30d7\u30c8\u3092\u66f8\u3044\u3066\u304f\u3060\u3055\u3044\u3002"),
    "Explain what a KV cache is and how quantizing it to q8_0 affects memory and quality.",
    [regex]::Unescape("\u6b21\u306e JSON \u3092\u8aad\u3093\u3067\u3001\u5408\u8a08\u91d1\u984d\u3068\u6700\u3082\u9ad8\u3044\u5546\u54c1\u3092\u7b54\u3048\u3066\u304f\u3060\u3055\u3044: {""items"": [{""name"": ""\u30ce\u30fc\u30c8"", ""price"": 320}, {""name"": ""\u30da\u30f3"", ""price"": 150}, {""name"": ""\u304b\u3070\u3093"", ""price"": 4800}]}"),
    "Write a short bash script that downloads a file with retries and checks its sha256. Comment each step.",
    [regex]::Unescape("Git \u3067 rebase \u3068 merge \u306e\u9055\u3044\u3092\u3001\u30c1\u30fc\u30e0\u3067\u306e\u904b\u7528\u306e\u4f8b\u3092\u4ea4\u3048\u3066\u8aac\u660e\u3057\u3066\u304f\u3060\u3055\u3044\u3002")
)
# test prompts (non-ASCII text as \u escapes, the files stay ASCII)
$TestPrompts = [ordered]@{
    ja   = [regex]::Unescape("llama.cpp \u306e\u3088\u3046\u306a\u30ed\u30fc\u30ab\u30eb LLM \u306e\u63a8\u8ad6\u30a8\u30f3\u30b8\u30f3\u3067\u3001\u6295\u6a5f\u7684\u30c7\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0\uff08speculative decoding\uff09\u304c\u306a\u305c\u901f\u304f\u306a\u308b\u306e\u304b\u3001\u4ed5\u7d44\u307f\u3068\u9650\u754c\u3092\u65e5\u672c\u8a9e\u3067\u8a73\u3057\u304f\u8aac\u660e\u3057\u3066\u304f\u3060\u3055\u3044\u3002")
    en   = $null
    code = "Write a Python class LRUCache with get and put in O(1), using a dict and a doubly linked list. Include type hints and a short test."
}
$src = Get-Content (Join-Path $ForkDir "README-igpu.md") -Raw -Encoding UTF8
$TestPrompts["en"] = $src.Substring(0, [Math]::Min(6000, $src.Length)) + "`n`nSummarize the text above in ten bullet points."
$Specials = @("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
              "<tool_response>", "</tool_response>", "<|vision_start|>", "<|vision_end|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>")

$Models = @(
    @{ File = "mtp-Qwen3.6-35B-A3B-UD-IQ3_S.gguf"; Tag = "qwen36"; Extra = @() },
    @{ File = "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"; Tag = "qwen4"; Extra = @("-lm", "none", "-lzm", "on") }
)
if ($Only) { $Models = @($Models | Where-Object { $_.Tag -eq $Only }) }
$Sizes = @(32768, 49152)

function Token-Ids([string]$model, [string]$file) {
    # llama-tokenize parses special tokens by default; --parse-special is not one of its arguments
    $a = @("-m", $model, "-f", $file, "--ids", "--no-bos", "--log-disable")
    $r = Run $Tok $a "tok"
    $m = [regex]::Match($r.Out, '\[([0-9,\s]*)\]')
    if (-not $m.Success) { return @() }
    return @($m.Groups[1].Value -split ',' | Where-Object { $_.Trim() } | ForEach-Object { [int]$_.Trim() })
}

foreach ($md in $Models) {
    $mf = Find-File $md.File
    if (-not $mf) { Log ("- " + $md.File + " not found, skipped"); Log ""; continue }
    Log ("## " + $mf.Name)
    Log ""
    $Common = @("-m", $mf.FullName, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "8192", "-b", "2048", "-ub", "1024",
                "--temp", "0") + $md.Extra

    # 1. corpus
    $corpusFile = Join-Path $OutDir ($md.Tag + "-corpus.txt")
    $parts = New-Object System.Collections.Generic.List[string]
    $i = 0
    foreach ($p in $GenPrompts) {
        $i++
        Write-Host ($md.Tag + " corpus " + $i + "/" + $GenPrompts.Count)
        $pf = Join-Path $OutDir ($md.Tag + "-gen-" + $i + ".txt")
        Write-Utf8 $pf (Chat $p)
        $r = Run $Comp ($Common + @("-n", "384", "-f", $pf, "-no-cnv")) ($md.Tag + "-gen-" + $i)
        $parts.Add($r.Out)
    }
    $files = @(Get-ChildItem (Join-Path $ForkDir "docs\igpu") -Filter *.md) + @(Get-Item (Join-Path $ForkDir "README-igpu.md"))
    $files += @(Get-ChildItem (Join-Path $ForkDir "common") -Filter *.cpp | Select-Object -First 6)
    $files += @(Get-ChildItem (Join-Path $ForkDir "scripts") -Filter *.py | Select-Object -First 6)
    if ($Corpus -and (Test-Path $Corpus)) {
        $files += @(Get-ChildItem $Corpus -Recurse -File -Include *.txt, *.md, *.json, *.jsonl, *.log, *.py, *.cpp, *.ps1 | Select-Object -First 500)
    }
    foreach ($f in $files) { try { $parts.Add((Get-Content $f.FullName -Raw -Encoding UTF8)) } catch { } }
    Write-Utf8 $corpusFile ($parts -join "`n`n")
    $ids = Token-Ids $mf.FullName $corpusFile
    $cnt = @{}
    foreach ($t in $ids) { if ($cnt.ContainsKey($t)) { $cnt[$t]++ } else { $cnt[$t] = 1 } }
    $spf = Join-Path $OutDir ($md.Tag + "-specials.txt")
    Write-Utf8 $spf ($Specials -join "`n")
    $spIds = @(Token-Ids $mf.FullName $spf | Where-Object { $_ -ge 0 })
    # token id 10 is "\n" in many vocabularies but not all: the specials are found by tokenizing them
    Log ("Corpus: " + $files.Count + " files and " + $GenPrompts.Count + " generated answers, " + $ids.Count + " tokens, " + $cnt.Count + " distinct ids; " + $spIds.Count + " ids from the special strings.")

    # 2. lists
    $byFreq = @($cnt.GetEnumerator() | Sort-Object @{ Expression = { $_.Value }; Descending = $true }, @{ Expression = { $_.Key } } | ForEach-Object { [int]$_.Key })
    $Lists = [ordered]@{}
    foreach ($n in $Sizes) {
        $keep = New-Object 'System.Collections.Generic.HashSet[int]'
        for ($k = 0; $k -lt 256; $k++) { [void]$keep.Add($k) }
        foreach ($k in $spIds) { [void]$keep.Add($k) }
        foreach ($k in $byFreq) { if ($keep.Count -ge $n) { break }; [void]$keep.Add($k) }
        $nFreq = $keep.Count
        for ($k = 0; $keep.Count -lt $n; $k++) { [void]$keep.Add($k) }
        $arr = @($keep | Sort-Object)
        $lf = Join-Path $OutDir ($md.Tag + "-vocab-" + $n + ".txt")
        Write-Utf8 $lf (($arr | ForEach-Object { "" + $_ }) -join "`n")
        $cov = 0; foreach ($t in $ids) { if ($keep.Contains($t)) { $cov++ } }
        Log ("- list " + $n + ": " + $arr.Count + " ids (" + $nFreq + " from bytes, specials and frequency), corpus coverage " + ("{0:N2}%" -f (100.0 * $cov / [Math]::Max(1, $ids.Count))))
        $Lists["v" + $n] = @{ File = $lf; Set = $keep }
    }
    Log ""

    # coverage of the test answers (from the full-head run) is reported below

    # 3. MTP runs
    $SpecArgs = @("--spec-type", "draft-mtp", "--spec-draft-n-min", "0", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.6", "-n", "256")
    $Cfgs = @("full") + @($Lists.Keys)
    $res = @{}
    foreach ($tp in $TestPrompts.Keys) {
        $pf = Join-Path $OutDir ($md.Tag + "-test-" + $tp + ".txt")
        Write-Utf8 $pf (Chat $TestPrompts[$tp])
        for ($r = 0; $r -lt $Rounds; $r++) {
            $ord = @($Cfgs)
            if ($r % 2) { [array]::Reverse($ord) }
            foreach ($c in $ord) {
                Write-Host ($md.Tag + " " + $tp + " round " + ($r + 1) + " " + $c)
                $a = $Common + $SpecArgs + @("-f", $pf)
                if ($c -ne "full") { $a += @("--spec-draft-vocab", $Lists[$c].File) }
                $tag = $md.Tag + "-" + $tp + "-" + $c + "-r" + ($r + 1)
                $o = Run $Spec $a $tag
                $d = [regex]::Match($o.Err, 'decoded\s+(\d+) tokens in\s+([\d\.]+) seconds')
                $acc = [regex]::Match($o.Err, 'n_accept\s*=\s*(\d+)')
                $dr = [regex]::Match($o.Err, 'n_drafted\s*=\s*(\d+)')
                $key = $tp + "|" + $c
                if (-not $res.ContainsKey($key)) { $res[$key] = @{ Ts = @(); Acc = @(); Dr = @(); N = @(); Out = @() } }
                if ($d.Success) { $res[$key].Ts += [double]$d.Groups[1].Value / [double]$d.Groups[2].Value; $res[$key].N += [int]$d.Groups[1].Value }
                if ($acc.Success) { $res[$key].Acc += [int]$acc.Groups[1].Value }
                if ($dr.Success) { $res[$key].Dr += [int]$dr.Groups[1].Value }
                # the generated text: stdout echoes the prompt first
                $gen = $o.Out
                $j = $gen.LastIndexOf("</think>")
                if ($j -ge 0) { $gen = $gen.Substring($j + 8) }
                $res[$key].Out += $gen.Trim()
            }
        }
    }

    Log "MTP n-max 1, greedy, 256 tokens, median of the rounds:"
    Log ""
    Log "| prompt | head | t/s | vs full | drafted / accepted | same text as full |"
    Log "|---|---|---|---|---|---|"
    foreach ($tp in $TestPrompts.Keys) {
        $base = Median $res[$tp + "|full"].Ts
        $ref = $(if ($res[$tp + "|full"].Out.Count) { $res[$tp + "|full"].Out[0] } else { "" })
        foreach ($c in $Cfgs) {
            $x = $res[$tp + "|" + $c]
            if (-not $x -or -not $x.Ts.Count) { Log ("| " + $tp + " | " + $c + " | no result | | | |"); continue }
            $v = Median $x.Ts
            $same = $(if ($ref) { "" + @($x.Out | Where-Object { $_ -ceq $ref }).Count + " of " + $x.Out.Count } else { "no text" })
            Log ("| " + $tp + " | " + $c + " | " + ("{0:N2}" -f $v) + " | " + $(if ($base) { "{0:N3}x" -f ($v / $base) } else { "-" }) + " | " +
                 (Median $x.Dr) + " / " + (Median $x.Acc) + " | " + $same + " |")
        }
    }
    Log ""
    # coverage of the answers of the full head by each list
    foreach ($tp in $TestPrompts.Keys) {
        $x = $res[$tp + "|full"]
        if (-not $x -or -not $x.Out.Count) { continue }
        $af = Join-Path $OutDir ($md.Tag + "-answer-" + $tp + ".txt")
        Write-Utf8 $af $x.Out[0]
        $at = Token-Ids $mf.FullName $af
        $line = "- answer coverage, " + $tp + " (" + $at.Count + " tokens):"
        foreach ($c in @($Lists.Keys)) {
            $cov = 0; foreach ($t in $at) { if ($Lists[$c].Set.Contains($t)) { $cov++ } }
            $line += " " + $c + " " + ("{0:N2}%" -f (100.0 * $cov / [Math]::Max(1, $at.Count)))
        }
        Log $line
    }
    Log ""
}
Log "same text as full: the output of greedy decoding must not change, because the target verifies every draft."
Log ("Done. Output folder: " + $OutDir + ". Send it back as a zip.")
