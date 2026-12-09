# MTP verification and KLD checks (Lunar Lake)

[Back to README-igpu.md](../../README-igpu.md)

Question: does MTP lower the output quality, because the verify batches (up to 8 tokens) run other kernels than
token-by-token generation? Build 0858d37, `llama-perplexity -c 512 --chunks 8 -b 512 -fa on`, KLD against a saved
base. With up to 8 tokens the dense and the MoE mat-muls stay on the mat-vec path (`mul_mat_vec_max_cols = 8`,
`MUL_MAT_VEC_ID` up to 8 tokens), so `-ub 8` runs the same kernels as an MTP verify step.

| Check | Mean KLD | same top |
|---|---|---|
| Gemma-4-26B-A4B-it UD-IQ4_NL, Vulkan ub4 / ub8 vs ub1, f16 KV | 0.000000 | 100% |
| same, q8_0 KV, ub8 vs ub1 | 0.000000 | 100% |
| Qwen3.6-35B-A3B UD-IQ3_S, Vulkan ub8 vs ub1 | 0.000000 | 100% |
| Qwen3.6, Vulkan ub1 / ub8 / ub512 vs CPU ub512 | 0.0116 / 0.0116 / 0.0109 | 96.1-96.6% |
| Qwen3.6, CPU ub64 vs CPU ub512 (noise floor) | 0.0099 | 96.3% |

- The verify batches give the same logits as one-token decode, and Vulkan is as close to the CPU as the CPU is to
  itself with another ubatch.
- End to end: Gemma-4-26B-A4B-it, 10.5k-token prompt, `--temp 0`, q8_0 KV, MTP draft model vs no speculation: the
  1589 generated tokens are byte-identical (MTP 30.2 t/s vs 18.5 t/s). This also covers rejecting drafts in the KV
  cache and the SWA cache. A perceived quality drop with MTP at temperature 1 was sampling noise (20 runs per setting
  cannot show a small difference).
- GDN state rollback (Qwen3.5/3.6 arch), same greedy test, 10.3k-token prompt, MTP vs no speculation:

  | Model, build | rejected drafts | result |
  |---|---|---|
  | Ternary-Bonsai-2.5-27B Q2_0 (`-mtp` file), this fork, f16 KV | 249 | 1583 tokens byte-identical |
  | Qwen3.6-35B-A3B-MTP UD-IQ3_S, this fork, q8_0 KV, `--repeat-penalty 1.05` | 181 | differ from char 2586 of ~4.4k |
  | same, `--repeat-penalty 1` | 178 | differ from char 2579 |
  | same, upstream b230-918fe46 | 160 | differ from char 2579 |

  Qwen3.6 always splits at the same spot, the next `import` line in a Vue file, where several continuations are
  almost tied: the four runs give four different lines there (`import Style`, `import Style$1`,
  `import type MapBrowserEvent`, `import { Style as OlStyle }`), and upstream vs this fork without speculation also
  splits there. More than 100 drafts were rejected before it, so the rollback itself works; with speculation the
  GDN op replays the kept tokens of the last ubatch (`rs_replay`), which rounds differently from one token per call.
  Upstream does the same, so this is not a bug of the fork. On Intel the replay pipelines use the generic GDN shader,
  not the `skq` variant of this fork.
- Recheck after the rebase onto upstream ee46715 (fork 3572e9c), Lunar Lake, f16 KV, `--temp 0`, a 10.5k-token
  prompt (C++ source), 1500 tokens, MTP with `--spec-draft-n-max` 7 and 3, `mtp-recheck.ps1`:

  | Model, build | no spec, 2 runs | MTP n7 vs n3 | MTP vs no spec | KLD ub8 vs ub1 |
  |---|---|---|---|---|
  | Qwen3.8-27B UD-IQ4_XS + `mtp-Qwen3.8-27B-Q4_0`, fork | identical | identical (382 / 135 rejected) | from char 304 | 0.000000, 100% |
  | Ternary-Bonsai-2.5-27B Q2_0, fork | identical | identical (291 / 125 rejected) | from char 914 | 0.000000, 100% |
  | Qwen3.8-27B, upstream ee46715 | identical | differ from char 292 | n3 from 291, n7 from 1365 | - |
  | Ternary-Bonsai-2.5-27B, upstream ee46715 | identical | identical | from char 370 | - |

  In the fork the outputs do not depend on the draft length, so the rollback is exact. The split from the run
  without speculation comes early (70-90 tokens) in upstream too: with MTP the context uses `rs_replay`, which also
  changes the prompt processing, and near-tied tokens flip. Upstream Qwen3.8 also depends on the draft length.

Gemma 4 it models: do not judge KLD or PPL on raw text. On raw text Gemma-4-26B-A4B-it is not a working language
model, and any rounding change moves its predictions: CPU ub64 vs ub512 (IQ4_NL) gives KLD 0.21, CPU repack on/off
0.23, Vulkan vs CPU 0.25-0.30, PPL around 60 on a Japanese prompt file (Qwen3.6: 4.2). Checked against the reference
on Colab (A100, wikitext-2, 512 x 8, upstream llama.cpp CPU with a BF16 GGUF converted from the HF weights, and
transformers BF16 on the same tokens):

| Run | PPL | KLD |
|---|---|---|
| llama.cpp CPU BF16 | 24117 | - |
| transformers BF16 (sdpa) | 23527 | 0.69 vs llama.cpp |
| transformers batch 1 vs batch 4 | - | 0.63 |
| transformers sdpa vs eager | - | 0.66 |

llama.cpp matches the reference, and the reference itself is just as unstable, so this is not a llama.cpp bug. With
the same text wrapped as a model turn of the chat template it is a normal model again (transformers, batch 1 vs 4):

| Text placed as | PPL | KLD b1 vs b4 | same top |
|---|---|---|---|
| raw (`<bos>` + text) | 23687 | 0.629 | 76.4% |
| model turn (`<bos><\|turn>user\n...<turn\|>\n<\|turn>model\n<\|channel>thought\n<channel\|>` + text) | 22.2 | 0.0092 | 97.0% |
| user turn (`<bos><\|turn>user\n` + text) | 270399 | 0.353 | 84.3% |

`llama-perplexity` only puts BOS in front of each chunk and does not parse special tokens, so it cannot measure a
Gemma 4 it model this way; use Qwen or Bonsai for KLD checks, or a greedy output comparison for Gemma.
