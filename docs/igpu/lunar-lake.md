# Lunar Lake (Xe2): measurements

[Back to README-igpu.md](../../README-igpu.md)

Core Ultra 7 268V, Arc 140V (Xe2, XMX). Prefill, token generation, dense 27-31B models and profiles.

## Prefill, Lunar Lake

Qwen3.6-35B-A3B UD-IQ3_S, Gated DeltaNet tokens per block (`GGML_VK_GDN_TB`), t/s, 2 alternating runs of `-r 1`,
flash attention on (default). llama.cpp splits prompts into ubatches of 512 tokens by default (`-ub`).

| Tokens per block | pp512 | pp2048 `-ub 512` | pp2048 `-ub 1024` | pp2048 `-ub 2048` |
|---|---|---|---|---|
| 1 (before) | 587.8 | 597.2 | 692.9 | 670.6 |
| 4 | 625.6 | 618.3 | 690.7 | 580.1 |
| 8 (new default up to 1024 tokens per call) | 639.9 (+9%) | 630.8 (+6%) | 710.6 | 565.3 |

GATED_DELTA_NET per call at 512 tokens: 4.67 ms (1 token per block) -> 3.74 ms (8). With 2048 tokens per call it
gets slower (28.0 -> 45.8 ms), so calls above 1024 tokens keep 1 token per block. tg128 does not change (32.1 / 32.1).
`-ub 1024` is the fastest ubatch size here for long prompts (about +13% over the default 512).

On Meteor Lake the same blocks do not help (t/s, same test, `GGML_VK_GDN_TB`; pp512 at TB 1 had one slow run):

| Tokens per block | pp512 | pp2048 `-ub 512` | pp2048 `-ub 1024` | pp2048 `-ub 2048` |
|---|---|---|---|---|
| 1 (default there) | 137.5 | 142.3 | 154.7 | 159.6 |
| 2 | 153.0 | 139.1 | 151.0 | 147.6 |
| 4 | 149.2 | 142.1 | 150.3 | 152.0 |
| 8 | 132.9 | 138.2 | 140.3 | 146.9 |

Contiguous copy of v (Lunar Lake). In the graph q, k and v of the delta net are views into the conv output; q and k
go through the L2 norm and are contiguous, v is not: one token is 32 KB (Qwen3.6) or 40 KB (Qwen3.8-27B) after the
previous one. `lunar-gdn-check.ps1` found GATED_DELTA_NET per call growing much faster than the token count from
512 to 1024 tokens (Qwen3.6 3.79 -> 10.51 ms, x2.77; Qwen3.8-27B 5.82 -> 22.92 ms, x3.94; the matmuls x1.6-2.2).
A graph probe that made each input contiguous with `ggml_cont` showed that only v matters. The backend now copies
v into a contiguous buffer (prealloc_x) before the Intel variant when the call has more than 512 tokens (Xe2
default, `GGML_VK_GDN_COPY_V`). Perf logger, `-p n -ub n -fa 1`, 2 alternating rounds, GATED_DELTA_NET per call
with the copy included:

| Model | n | copy off | copy on | graph |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 1024 | 10.85-10.87 ms | 8.85-8.93 ms | -4.4% |
| Qwen3.6-35B-A3B UD-IQ3_S | 2048 | 28.30-29.40 ms | 28.03-28.76 ms | same |
| Qwen3.8-27B UD-Q3_K_XL | 1024 | 23.30-23.57 ms | 15.34-15.37 ms (-34%) | -6.6% |
| Qwen3.8-27B UD-Q3_K_XL | 2048 | 41.68-42.20 ms | 42.09-42.22 ms | same |

Above 1024 tokens per call the 1-token-per-block pipeline runs and the copy neither helps nor costs. 8 tokens per
block at 2048 (`GGML_VK_GDN_LONG=100000`) was not faster with the copy either. t/s (3 alternating rounds, a slower
day with about 3% noise): Qwen3.6 pp1024 658.4 -> 689.9 (+4.8%), Qwen3.8-27B pp1024 165.2 -> 169.2 (+2.4%); pp512
does not use the copy. test-backend-ops GATED_DELTA_NET 98/98 on Lunar Lake with the default and with
`GGML_VK_GDN_COPY_V=0` (copy at every size); on lavapipe with the Intel variant forced, breaking the copied strides
failed the 11 tests with a strided v. The upstream chunked shader (`gated_delta_net_cm.comp`, XMX) cannot run here:
the driver has no bf16 cooperative matrix (VK_KHR_shader_bfloat16) and no VK_EXT_cooperative_matrix_maintenance1.

The MoE prefill tile (`mul_mm.comp`, coopmat) was checked too: the default (large, 128 columns) is the fastest for
Qwen3.6 IQ3_S, Gemma-4 IQ4_NL and gpt-oss-20b; forcing 32 or 64 columns is 20-70% slower.

### MoE prefill matmul: the weight decode (tried, not changed)

Driver 32.0.101.9150, build e0bc4bb8d with probe patches (`lunar-moe-prefill.ps1`, `lunar-moe-iq.ps1`, not
committed). On Intel the MoE matmul (MUL_MAT_ID, f16 XMX) uses its own large tile: 512 threads, 128 x 128, BK 32,
subgroup 32; the activations are converted to f16 first. At pp512 an expert gets about 16 tokens (Qwen3.6, 256
experts, 8 used), so most of the 128 columns are empty and each tile decodes its 128 weight rows for few columns.
A probe that stores a constant instead of loading and decoding the weights, and one that skips the multiply
(results wrong, only the times count), perf logger, ms per graph, `-ub` = p:

| model | tokens | MUL_MAT_ID | without the decode | without the multiply | graph |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 512 | 376.5 (IQ2_S 251, IQ3_S 119) | 103.7 (IQ2_S 56, IQ3_S 45) | 249.1 | 775 |
| Qwen3.6-35B-A3B UD-IQ3_S | 1024 | 514.5 | 225.5 | 373.6 | 1,383 |
| Gemma-4 26B-A4B UD-IQ4_NL | 512 | 361.0 (IQ3_S 219, IQ4_NL 142) | 146.0 | 233.8 | 667 |
| Gemma-4 26B-A4B UD-IQ4_NL | 1024 | 514.4 | 350.6 | 415.7 | 1,130 |
| gpt-oss-20b UD-Q4_K_XL | 512 | 363.8 | 225.0 | 242.3 | 526 |
| gpt-oss-20b UD-Q4_K_XL | 1024 | 594.2 | 420.8 | 415.3 | 931 |

Without the decode pp512 would be +40-52% (llama-bench: Qwen3.6 666 -> 1,016, Gemma-4 811 -> 1,175, gpt-oss 939 ->
1,316), pp1024 +11-28%. The decode and the multiply barely overlap (their savings add up to more than the total).
Nothing tried gets any of it. llama-bench pp512 / pp1024 against the default:

| change | Qwen3.6 | Gemma-4 26B | gpt-oss-20b |
|---|---|---|---|
| tile BK 64 (loaders of the 32-value block types fixed for BK > 32) | -10.7% / -8.4% | -17.4% / -13.8% | -23.2% / -21.3% |
| tile 256 threads, pp512 only: BK 32 / BK 64 | -25.0% / -30.8% | -25.8% / -35.4% | -23.3% / -47.4% |
| tile 512 threads at subgroup 16 | -8.7% / -6.5% | -11.6% / -9.3% | -30.6% / -22.1% |
| IQ2_S / IQ3_S grid packed in shared memory (8 -> 2 KB, 2 -> 1 KB) | +0.2% / -0.5% | -3.6% / -1.4% | - |
| IQ2_S / IQ3_S grid read from the storage buffer | -3.4% / -2.7% | -2.9% / -1.4% | - |
| 2x the values per thread, shared bytes read once (IQ2_S 16, IQ3_S 8) | -33.9% / -25.6% | -7.2% / -4.4% | - |
| the same with the grid from the buffer | -23.1% / -14.6% | -8.5% / -5.2% | - |

1024 threads gave wrong results (56 of 1319 MUL_MAT_ID tests fail); every other variant passes 1319/1319, and a
deliberately wrong second half in the wider loads fails 18. So the decode is not bound by shared memory or by the
number of load instructions but by the latency of its chain (load, grid lookup, convert, store), which more
threads hide and fewer threads or more work per thread expose. Left: loading the next K block into registers
before the multiply (estimated at most about +19% pp512 for Qwen3.6 from the table above), or more tokens per
call (`-ub 2048`, which needs the Gated DeltaNet calls split; they get slower above 1024 tokens).

Prefill with a q8_0 KV cache (`-ctk q8_0 -ctv q8_0`), Qwen3.6-35B-A3B UD-IQ3_S, pp512 at 16k context (`-d 16384 -ub 1024`):
f16 cache 472, q8_0 before 167, q8_0 now 445 t/s. One flash attention call (head size 256, 2 KV heads x 8, KV 16384,
512 queries, `test-backend-ops perf`): f16 24.0 ms, q8_0 before 237-298 ms, now 25.5 ms (the f16 conversion).

Other models, pp512 at 16k context with the fix (`-ub 1024 -r 1`, single runs, so about 10% noise):

| Model | f16 cache | q8_0 cache |
|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL | 411.2 | 453.2 |
| gpt-oss-20b UD-Q4_K_XL | 662.9 | 621.1 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 294.4 | 332.1 |
| Qwen3-Coder-30B-A3B UD-Q3_K_XL | 326.7 | 295.6 |

Before the fix q8_0 prefill at 8k context was 2-3x slower than f16 for Gemma-4 and gpt-oss (172 vs 561, 310 vs 793).

Token generation with a q8_0 KV cache, Qwen3.6-35B-A3B UD-IQ3_S, tg1024 at 16k context (`-d 16384`): generic shader
23.2 t/s, Intel decode kernels reading q8_0 27.2 t/s (f16 cache: about 29).

Where pp1024 time goes (December 2026, aaf221df1, `-ub 1024 -fa 0`, perf logger). Every prefill matmul runs the f16
cooperative matrix shader (weights dequantized to f16): dense 9-15 TOPS, MoE 3.5-7.7 TOPS; the driver reports no
register spill worth naming (64 bytes in 5 pipelines). Matmuls are 57-77% of the graph; Gated DeltaNet is 19%
(Qwen3.8-27B) and 22% (Qwen3.6-35B-A3B), SOFT_MAX 12% for gpt-oss and Qwen3-Coder (with `-fa 0`).

Tried, not changed: the int8 cooperative matrix MMQ (`mul_mmq_cm1.comp`, upstream enables it for AMD RDNA3/4 only).
The driver reports an int8 shape of 8x16x32 (Sint32 accumulator, subgroup scope). Enabled for Intel, the large tile
gives wrong results for most types (MUL_MAT_ID 353 of 1319 tests fail with it), and Q3_K, Q6_K and NVFP4 are wrong
with every tile; the small and medium tiles pass for the other types. The shader reads the accumulator per lane in a
layout that fits AMD. With the large tile it looked 20-47% faster per op (4096 x 512 x 14336: q4_0 13.6 -> 20.0
TOPS), but those results were wrong. Without the large tile and those three types all tests pass and it is much
slower than f16: q4_0 6.4, q8_0 4.7, MXFP4 4.8, Q4_K 3.8, IQ4_XS 5.5 TOPS against 11-14; pp1024 gpt-oss-20b 0.56x,
Gemma-4 26B-A4B 0.68x, Qwen3-Coder-30B-A3B 0.70x, Qwen3.8-27B 0.69x. Int8 on XMX needs a shader written for the
Intel layout.

Cooperative matrix layout on Lunar Lake (driver 101.9028), from a standalone probe (not committed) that loads
matrices with known (row, col) values and prints which lane and element hold them. Shapes: 8x16x32 s8/u8 -> s32/u32,
8x16x16 f16 -> f32 and f16 -> f16, subgroup scope. A coopMatMulAdd with A = [I 0] gave the same accumulator layout
as coopMatLoad for every shape and subgroup size. The accumulator (8 x 16) is the same for int8 and f16:

| Subgroup size | Lane | Element e | Row of element e |
|---|---|---|---|
| 16 | column | row | `e` |
| 32 (default when not required) | column + 16 * (row & 1) | row / 2 | `2e + lane / 16` |

`cm_elem_row()` in `mul_mmq_cm1.comp` (`row_half = lane / TN`, TN = 16 here) matches both: the RDNA3 formula
`row_half + 2e` is the subgroup 32 layout, the RDNA4 formula `e + row_half * CM_ELEMS` is the subgroup 16 layout.
The shader takes the RDNA3 formula on Intel and ran at subgroup 32, so the accumulator rows were read correctly and
the wrong results above have another cause. Likely for Q3_K, Q6_K and NVFP4: they have one scale per 16 values, the
AMD int8 shape has K = 16, the Intel one K = 32, so one multiply mixes two scales (not checked). The large tile
failures for the other types are not explained yet. A and B are loaded with coopMatLoad from shared memory, so their
layouts do not matter for the shader. Even where it was correct it ran at 0.56-0.70x of the f16 path.

### Early pool (`GGML_VK_EARLY_POOL_MB`) on Lunar Lake: no consistent gain

On Meteor Lake buffers allocated after the weights are slow for SOFT_MAX (4x), and the early pool gave pp2048
`-fa 0` +12-26% (see meteor-lake.md). Lunar Lake does not have that problem: SOFT_MAX of Qwen3-Coder-30B-A3B at
pp1024 `-ub 1024 -fa 0` takes 132-157 ms per graph without the pool (Meteor Lake 1062 ms), and 198-211 ms with it.
`lunar-early-pool.ps1`, 175c9d165, pool 2048 MB, `-r 1`, median of 3 alternating rounds, run twice, t/s off / pool
(change in run 1, run 2):

| model | pp512 `-fa 0` | pp512 `-fa 1` | tg128 `-fa 0` | pp2048 `-ub 1024 -fa 0` | pp2048 `-ub 1024 -fa 1` |
|---|---|---|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | -2.9%, -3.5% | +4.5%, -13.7% | +1.0%, -10.9% | +4.0%, +1.2% | +19.8%, +7.4% |
| gpt-oss-20b UD-Q4_K_XL | -12.2%, +11.7% | -0.4%, -0.8% | -9.3%, -1.1% | +3.0%, +9.5% | +0.3%, +0.6% |
| Qwen3.6-35B-A3B UD-IQ3_S | +2.2%, -0.4% | +0.3%, +2.8% | -1.7%, +0.7% | +4.8%, +4.6% | 0.0%, +4.0% |
| Gemma-4 26B-A4B UD-IQ4_NL | +3.1%, +2.8% | +5.5%, -1.0% | -0.5%, -0.9% | +9.8%, +4.0% | +14.0%, +2.6% |

The two runs disagree by up to 24 points for the same cell, so most of this is noise; pp2048 is slightly ahead in
both runs for most models, tg and pp512 are not. The pool also takes 2 GB of the 16 GB the GPU may use. Keep it off
on Lunar Lake. Perplexity (README-igpu.md, 4 x 512, `-fa 0`) is identical with and without the pool; gpt-oss-20b
gives nan from chunk 3 on in both (not the pool; f16 accumulator overflow, see "gpt-oss nan" below).

### gpt-oss nan: f16 accumulators of the XMX matmul (fixed)

llama-perplexity on README-igpu.md (`-c 512 --chunks 4`) gave [1]45.5 [2]18.1 [3]nan [4]nan for gpt-oss-20b
UD-Q4_K_XL on Lunar Lake with `-fa 0` and `-fa 1`; Meteor Lake was finite. Not attention, fusion, graph optimize,
integer dot, `-b 512` or `-ub 256` (all nan; `-ngl 0` too, the large matmuls still run on the GPU). Finite with
`GGML_VK_DISABLE_COOPMAT=1` (15.81) or `GGML_VK_DISABLE_F16=1` (16.13) (`lunar-nan.ps1`). A probe in
llama-perplexity that checks every tensor after it is computed (eval callback, `nan-probe`) found the first
non-finite values in `ffn_moe_down-23` (MUL_MAT_ID, MXFP4 experts, last layer): 2 values inf, the rest of the row up
to +-51008, max finite 64608, inputs finite and small (swiglu_oai clamps to +-7). The cooperative matrix matmul
accumulates in f16 for quantized weights when the device has f16 accumulators (same code as upstream); the sum
passes 65504. inf -> RMS_NORM nan -> all logits of that token nan.

f32 accumulators for every MUL_MAT_ID (probe `GGML_VK_F32ACC=id`) fix it but cost 6-14% pp512 on all four models,
for every matmul (`=all`) 6-18% (`lunar-f32acc.ps1`). The fix asks for f32 accumulation only where it is needed: the
model's precision policy sets GGML_PREC_F32 for `ffn_down_exps` of gpt-oss (llama-model.cpp), which the Vulkan
backend already honors (it picks the f32 accumulator pipeline). `gpt-oss-down-f32.ps1`, `-r 1`, median of 3
alternating rounds, new / old (`LLAMA_GPT_OSS_DOWN_F16ACC=1`):

| GPU | perplexity `-fa 0` | perplexity `-fa 1` | pp512 | pp2048 `-ub 1024` | tg128 |
|---|---|---|---|---|---|
| Lunar Lake | 16.05 / nan | 16.28 / nan | 793.9 / 788.2 | 716.1 / 731.7 | 25.2 / 23.9 |
| Meteor Lake | 15.98 / 15.98 | 15.65 / 15.65 | 312.5 / 318.2 | 343.3 / 303.2 | 20.9 / 22.0 |

Meteor Lake (no cooperative matrix) gives identical results, so its matmuls do not change; the t/s differences
there are run-to-run noise. The nan probe finds nothing non-finite with the fix.

### MoE prefill: narrow MUL_MAT_ID tiles (tried, not changed) and the router weights in the matmul store

MoE prefill on Lunar Lake runs the f16 XMX matmul (`mul_mm.comp`, coopmat1, dequant into shared memory). The Intel
MUL_MAT_ID tile is 128 x 128 with 512 threads (16 subgroups). At pp512 the average expert of Qwen3.6-35B-A3B gets
512 * 8 / 256 = 16 rows, so most of the 128 columns are empty: warps past the rows an expert has skip the coopmat
multiplies (`warp_c < required_warp_c`) but all 512 threads still load and dequantize A, and the empty warps wait at
the barriers.

A: narrow tiles 128 x 32 (WM = 8, one Xe2 coopmat M = 8 per warp) and 128 x 64 (WM = 16), 512 threads, chosen by env,
and an automatic choice by rows per expert (32 / 64 / 128). test-backend-ops MUL_MAT_ID 1753/1753 on Lunar Lake for
every tile; on lavapipe a deliberate error in the BN = 32 (BN = 64) shader failed 30 (22) more cases with that tile.
`lunar-moe-pp.ps1`, 9583923fa, perf logger medians of 20 timed graphs (`-r 10`, alternating), GPU ms per graph against
the current tile:

| model | tile 32 | tile 64 | auto |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S pp512 | 1.107x | 1.009x | 1.091x |
| Qwen3.6-35B-A3B UD-IQ3_S pp1024 | 1.112x | 1.010x | 1.110x |
| Gemma-4 26B-A4B UD-IQ4_NL pp512 | 1.249x | 1.065x | 1.250x |
| Gemma-4 26B-A4B UD-IQ4_NL pp1024 | 1.261x | 1.053x | 1.050x |

Slower everywhere, also where the average expert has 16 rows: Qwen iq3_s down 3,253 -> 4,118 us per call with tile 32,
Gemma-4 iq3_s gate_up 6,855 -> 10,664 us. Likely (not checked): experts with more than 32 rows need more tiles, each
dequantizes the same A rows again, and with WM = 8 each MMA loads more fragments per multiply. The empty columns cost
less than the A loads they share. Not committed.

B: the MUL with the router weights after the down projection (`ffn_moe_weighted`) runs in the store of the matmul:
`dst = acc * w[slot, token]` (MUL_MAT_ID_MUL, only for the f16/f32 activation path of `mul_mm.comp`; MMQ, coopmat2 and
the mat-vec path are unchanged). Upstream fuses this MUL only into the mat-vec path; no PR for the matmul path. Gemma-4
has a per-expert scale on the down projection (src[3]); it ran as a separate pass inside the MUL_MAT_ID time. With
the fusion a scratch copy holds the router weights and the scale of each (slot, token), and the store computes
`(acc * scale) * w` as the two unfused ops do, so the output is the same to the bit. gpt-oss needs its ADD_ID
bias in the store too (below). `GGML_VK_NO_MOE_W_FUSE=1` turns it off. `lunar-moe-w.ps1`, perf logger medians
of 20 timed graphs, alternating, GPU ms per graph on / off:

| model | pp512 | pp1024 | per call off -> on |
|---|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL (f892e33df) | 568.1 / 618.0 (0.919x) | 1,025.6 / 1,142.9 (0.897x) | MUL 868 -> 129 us; iq4_nl down 4,866 -> 4,179 us (scale pass gone) |
| Qwen3.6-35B-A3B UD-IQ3_S (cf714ba9e) | 748.4 / 807.4 (0.927x) | 1,319.6 / 1,374.8 (0.960x) | MUL 550 -> 217 us |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL (cf714ba9e) | 603.3 / 635.4 (0.950x) | 996.7 / 1,020.6 (0.977x) | MUL 617 us -> no MUL left |
| gpt-oss-20b UD-Q4_K_XL (cf714ba9e) | 1.277x (*) | 0.998x | not fused |

(*) all 20 graphs of the second "on" round took about 830 ms, a GPU state artifact; nothing changes for gpt-oss.
The remaining MUL time in Qwen and Gemma-4 is the shared expert and other MULs. cf714ba9e differs from f892e33df
only for models with a per-expert scale (Gemma-4).

KLD of the prefill (`-c 512 -ub 512 -fa 1`, 20 chunks of README-igpu.md) against the CPU logits (`-ngl 0
--no-op-offload`), on / off: Qwen3.6 0.010868 / 0.010868, Qwen3-Coder 0.005664 / 0.005664, gpt-oss 0.007131 /
0.007131 (bit identical; CPU `-ub 256` against `-ub 512`: 0.010280, 0.006052, 0). Gemma-4 26B-A4B it reacts to any
rounding change on this raw text by about 0.2 (mtp-kld.md), so it is checked against the Vulkan run without the
fusion: 0 (same top 100%) with f892e33df. cf714ba9e scaled the weights by the per-expert scale first, `acc * (w *
scale)`, and gave 0.241 (same top 87.6%); `-ub 128` / `256` against `512` without the fusion give 0 on Vulkan, so they
are no rounding control. test-backend-ops MUL_MAT_ID 1753/1753, MUL_MAT_ID_FUSION 30/30 on Lunar Lake on and off; on
lavapipe MUL_MAT_ID_FUSION 24/24 fused, unfused and without coopmat, and the new cases fail with a deliberate error
(router weight ignored: 4/16; scale pass skipped: 0/8 with a per-expert scale).

gpt-oss: the experts' biases (ADD_ID) in the same store. gate / up are MUL_MAT_ID + ADD_ID (a GLU follows), down is
MUL_MAT_ID + ADD_ID + MUL; the store computes `(acc + bias[expert, row]) * w` in the order of the unfused ops. For the
down projection a scratch copy holds the router weights and the biases (one binding); the bias alone is bound as it
is. Not with a per-expert scale (no model has both). gpt-oss keeps its f32 accumulators for the down projection; the
bias is added to the f32 result. `lunar-moe-b.ps1`, ac55e5ec3, perf logger medians of 20 timed graphs, alternating,
GPU ms per graph on / off:

| model | pp512 | pp1024 | pp2048 |
|---|---|---|---|
| gpt-oss-20b UD-Q4_K_XL | 533.5 / 549.1 (0.972x) | 900.9 / 968.1 (0.931x) | 1,847.0 / 2,013.4 (0.917x) |
| Gemma-4 26B-A4B UD-IQ4_NL (router weights, as before) | 593.0 / 633.6 (0.936x) | | |
| Qwen3.6-35B-A3B UD-IQ3_S (router weights, as before) | 728.0 / 753.6 (0.966x) | | |

ADD_ID (69 calls, 391 / 851 / 1,849 us) and the router-weight MUL (24 calls, 436 / 924 / 2,054 us) are gone from the
gpt-oss graph. At pp512 the gain (16 ms) is smaller than the removed ops (38 ms): the fused down projection took
6,672 us per call, the fused gate / up 5,595 us (the unfused lines merge the three projections, so the cost of the
down epilogue alone is not separable; not checked further). KLD against the Vulkan run without the fusion: every
chunk's perplexity is the same for all three models, mean KLD -0.000016 / -0.000012 / -0.000000 (gpt-oss / Qwen3.6
/ Gemma-4), same top 100%; the small negative values are the floor of the stored base logits (Gemma-4, bit identical
since f892e33df, gives -0.000057 to 0.000054 per token too). gpt-oss against CPU logits: 0.007233 on and off, PPL
16.90 (finite). test-backend-ops on Lunar Lake: MUL_MAT_ID 1753/1753, MUL_MAT_ID_FUSION 42/42, ADD_ID 73/73 on and off;
on lavapipe MUL_MAT_ID_FUSION 36/36 fused, unfused and without coopmat, and the 12 bias cases fail with the bias of
the wrong expert (0/12).

## Token generation, Lunar Lake

Intel Core Ultra (Lunar Lake), Arc 140V, LPDDR5X, Windows, `llama-bench -p 0 -n 128 -r 3`.

| Model | Test | Upstream | This fork |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | tg128 | 23.8 t/s (23.4-24.0) | 28.5 t/s (28.0-28.7) |
| Qwen3.6-35B-A3B UD-IQ3_S | pp512 | 573.9-592.8 t/s | 613.3-618.4 t/s |

tg128: upstream 5a4afd8 vs this fork eaf44b1, 5 alternating runs each, mean and range: +20%.
pp512 was measured with an earlier build of this fork (before the MMVQ grid packing and Q6_K changes).

Run-to-run variation on this laptop is about 5-10% (power and thermal state) and differs between sessions, so each step below was compared
against the step before it in the same session, and the per-op timings (`GGML_VK_PERF_LOGGER=1`) were checked to
move where expected.

| Step | Model | Before | After | Where it comes from |
|---|---|---|---|---|
| packed IQ grid tables | Qwen3.6-35B-A3B UD-IQ3_S | 23.0 t/s | 23.9 t/s | IQ2_S MoE gate/up 93.5 -> 74.9 us per call |
| packed IQ grid tables (+ rows per workgroup) | Qwen3.6-35B-A3B UD-IQ2_XXS | 26.1 t/s | 28.4 t/s | IQ2_S MoE down 126 -> 69 us per call |
| Q6_K: 4 rows per workgroup | Qwen3.6-35B-A3B UD-IQ3_S | 23.9 t/s | 24.8 t/s | dense Q6_K is about half of the token time in this quant |
| IQ3_S MoE: 8 lanes per row | Gemma-4 26B-A4B UD-IQ4_NL | 20.2 t/s | 21.0 t/s | IQ3_S gate_up (k=2816) 300 -> 245 us per call |
| IQ4_NL MoE: 8 lanes per row, 4 rows (was 1 subgroup per row, 2 rows) | Gemma-4 26B-A4B UD-IQ4_NL | 23.39 t/s (23.34-23.44) | 24.46 t/s (24.37-24.52) | IQ4_NL down (m=2816, k=704 = 22 blocks) 198 -> 131 us per call, gate_up (k=2816) 345 -> 295 us; 3 alternating rounds with `GGML_VK_MMVQ_ID_LANES` / `GGML_VK_MMVQ_ID_ROWS`, build 963be5f. A first run on a warm machine: 156 us, 19.8 -> 21.3 t/s |
| recurrent state read in place | Qwen3.6-35B-A3B UD-IQ3_S | 28.85 t/s | 30.24 t/s | 60 of 62 `GET_ROWS` per token gone (1.8 ms); `GATED_DELTA_NET` +0.3 ms since the state no longer comes from cache; 5 alternating runs each |
| IQ grid tables in a storage buffer (vs bit-packed shared memory) | Qwen3.6-35B-A3B UD-IQ3_S | 30.24 t/s | 31.39 t/s | 6 alternating runs each |
| IQ grid tables in a storage buffer | Qwen3.6-35B-A3B UD-IQ2_XXS | 32.97 t/s | 33.80 t/s | |
| IQ grid tables in a storage buffer | Gemma-4 26B-A4B UD-IQ4_NL | 22.07 t/s | 22.79 t/s | |
| MMVQ for IQ2_XXS / IQ2_XS / IQ3_XXS | Qwen3.6-35B-A3B UD-IQ2_XXS | 33.95 t/s (33.7-34.1) | 35.67 t/s (35.2-36.1) | 3 alternating runs each, faster in every round |
| MMVQ for IQ2_XXS / IQ2_XS / IQ3_XXS | Qwen3.6-35B-A3B UD-IQ3_XXS | 31.24 t/s (31.2-31.3) | 31.61 t/s (31.5-31.8) | same; small gain, within the run-to-run spread of other sessions |
| IQ2_S / IQ2_XXS MoE: 4 rows per workgroup (was 16) | Qwen3.6-35B-A3B UD-IQ3_XXS | 31.62 t/s (31.5-31.7) | 32.71 t/s (32.6-32.9) | IQ2_S gate/up 60 -> 50 us per call; 3 alternating runs each, set with `GGML_VK_MMVQ_ID_ROWS` |
| IQ2_S / IQ2_XXS MoE: 4 rows per workgroup (was 16) | Qwen3.6-35B-A3B UD-IQ3_S | 32.03 t/s (32.0-32.1) | 32.86 t/s (32.8-32.9) | same; measured with all IQ2/IQ3 types at 4 rows |
| IQ2_S / IQ2_XXS MoE: 4 rows per workgroup (was 16) | Qwen3.6-35B-A3B UD-IQ2_XXS | 36.21 t/s (35.9-36.6) | 37.05 t/s (36.9-37.2) | IQ2_XXS gate/up 50 -> 40 us per call; measured with all IQ2/IQ3 types at 4 rows |
| IQ3_S MoE: 4 rows per workgroup (was 16, lanes stay 8) | Gemma-4 26B-A4B UD-IQ4_NL | 23.29 t/s (23.0-24.1) | 24.09 t/s (23.7-24.8) | gate_up (1408 x 2816) 206 -> 176 us per call in the model; 4 alternating rounds, set with `GGML_VK_MMVQ_ID_ROWS` |
| IQ3_S MoE: 4 rows | Qwen4-35B-A3B UD-IQ3_S | 23.94 t/s (23.8-24.0) | 24.31 t/s (24.2-24.4) | gate_up (512 x 2048) 64 -> 56 us per call; 3 alternating rounds |
| IQ3_S MoE: 4 rows | Qwen3.6-35B-A3B UD-IQ3_S | 33.05 t/s (32.7-33.2) | 32.77 t/s (32.5-33.0) | only the down (2048 x 512) is IQ3_S here, 60 -> 63 us per call; about -1% in two sessions |

The absolute numbers in this table are lower than the alternating runs above because they were taken in
other sessions; compare within a row only.

MMVQ shape sweep (December 2026, Arc 140V, driver 32.0.101.9028): rows 1-16 with one subgroup, the large workgroup
with 1-8 rows and the lane split with 2/4/8 lanes, each applied to every type, on the one-token shapes of Gemma-4,
Qwen3.6 (IQ3_S, IQ2_XXS), Qwen3-Coder and gpt-oss. Only IQ3_S MoE at 4 rows held up in the models. test-backend-ops
runs each shape on the same weights again and again, so a dense matrix of a few MB stays in the GPU cache and the
sweep over-rates shapes that do not wait well on memory. Dense Q8_0 with the large workgroup and 4 rows looked 35-40%
faster there (Gemma-4 2048 x 2816: 32 -> 20 us), but in the model both took 66 us per call, and small k got slower
(Qwen4-35B-A3B k=256 38 -> 57 us, k=512 19 -> 25 us; tg128 Qwen4 UD-IQ4_NL 22.14 -> 21.53 t/s). It was the default for
one commit (91980a7) and is undone. IQ2_S / IQ2_XXS MoE at 2 rows, Q2_K MoE at 2 rows and dense Q5_0 with the large
workgroup were not faster in tg128 either (0.99-1.015x). Check a sweep result with `GGML_VK_PERF_LOGGER=1` in the
model before changing a default.

Other models on the current build, for reference: GLM-4.7-Flash UD-Q3_K_XL 25.3-25.7 t/s,
LFM2 MoE 24B-A2B Q4_K_S 48.3 t/s.

## Token generation: host time and small ops (Lunar Lake)

Qwen3.6 UD-IQ3_S tg takes about 30 ms per token, the sum of the ops in `GGML_VK_PERF_LOGGER_CONCURRENT=1` about
26 ms (Meteor Lake 48 and 43 ms). Host timings with a test patch, build 8bc3628, tg64, us per token:

| model | nodes | submits | before graph_compute | to first submit | record | wait in synchronize | wall |
|---|---|---|---|---|---|---|---|
| Qwen3.6 UD-IQ3_S | 3637 | 16 | 80-200 | 120 | 1600-1700 | 29200-29800 | 31200-31500 |
| Gemma-4 26B-A4B UD-IQ4_NL | 2646 | 12 | 100-120 | 110-140 | 1200 | 40900 | 42100-42300 |
| gpt-oss-20b UD-Q4_K_XL | 1351 | 8 | 90 | 90-110 | 600 | 30000 | 30700 |

The GPU waits for the host only about 0.2-0.3 ms per token; recording runs while the GPU works. The rest is in the
GPU queue: Qwen3.6 runs about 1335 ops per token, 754 of them under 10 us (median 4 us, together about 3.5 ms;
RMS_NORM_MUL, small mat-vec, MULTI_ADD, GLU, SCALE, RMS_NORM, SIGMOID_MUL and the Gated DeltaNet gate ops).

tg128, median of 3 alternating rounds, ratio to the default:

| | Qwen3.6 | Gemma-4 | gpt-oss |
|---|---|---|---|
| `GGML_VK_MAX_NODES_PER_SUBMIT=25` | 0.991x | 0.995x | 1.000x |
| `GGML_VK_MAX_NODES_PER_SUBMIT=200` | 1.013x | 1.003x | 0.964x (one slow round) |
| `GGML_VK_MAX_NODES_PER_SUBMIT=10000` (8 submits) | 1.013x | 1.000x | 1.001x |
| `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` | 0.983x | 0.982x | 0.986x |
| `GGML_VK_DISABLE_FUSION=1` | 0.957x | 0.961x | 0.952x |

Submit batching stays as upstream: fewer submits save about 0.8 ms per token for Qwen3.6 in the host timings, but
1% in t/s is within the noise. Fewer ops (fusion) is what helps.

Barriers and the Q8_1 quantize of MMVQ (`mmvq-q81-probe.ps1` with a test patch, not committed; 7436c47, Lunar Lake).
A full barrier (`ggml_vk_sync_buffers`) between small dispatches costs about 1.4 us on the GPU (1000 dispatches of
the quantize shader on 1024 floats: 0.28 us each without barriers, 1.68 us with one after each; 1.1 us on 65536
floats). Before MMVQ, src1 is quantized to Q8_1 in its own dispatch followed by a full barrier; the barrier the
callers may place before it never fired (the previous op's barrier already covers it). Per token, tg:

| model | us per token | ops (< 10 us) | barriers | Q8_1 quantize dispatches | quantize + its barrier |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 30,992 | 1606 (1085) | 1113 | 241 | 1.3% (perf logger 2.1%) |
| Qwen3.6-35B-A3B UD-IQ2_XXS | 28,111 | 1606 (1085) | 1113 | 241 | 1.4% (2.3%) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 21,507 | 1014 (581) | 869 | 193 | 1.5% (2.1%) |
| Gemma-4 26B-A4B UD-IQ4_NL | 41,110 | 1054 (697) | 878 | 181 | 0.7% (1.0%) |
| gpt-oss-20b UD-Q4_K_XL | 30,349 | 510 (317) | 437 | 97 | 0.5% (0.8%) |

Quantizing in the producing op (RMS_NORM, ADD, ...) instead would only save this dispatch and its barrier, so at most
1.5%: not done. All barriers and dispatches together (Qwen3.6: 1113 x 1.4 us + 1606 x 0.28 us, about 2 ms) are
6-7% of a token; the low bandwidth of small mat-vecs is mostly in the kernels, not in the barriers between them.
Barriers per token by the op that placed them, Qwen3.6: quantize 241, MUL_MAT 189, RMS_NORM 120, ADD 81, SIGMOID 80,
MUL_MAT_ID 80; Gemma-4: RMS_NORM 236, quantize 181, MUL_MAT 122.

## Ternary Q2_0 on Lunar Lake (Ternary Bonsai 2.5 27B)

Ternary-Bonsai-2.5-27B-Q2_0 (`qwen35` 27B, dense, 7.14 GiB, weights with a folded Prism Hadamard rotation; needs
upstream b11556 or later). Driver 32.0.101.9028, build 0858d37, `q2_0-probe.ps1`: tg128 `-p 0`, 5 alternating rounds,
median (min-max). All settings pass `test-backend-ops -o MUL_MAT` for q2_0 (75/75). Greedy text on Vulkan matches the
CPU for the first ~25 tokens.

| Setting | tg128 t/s | ratio |
|---|---|---|
| default (MMVQ, 2 rows, one subgroup) | 11.67 (11.64-11.70) | 1.000x |
| fp16 path (`GGML_VK_DISABLE_MMVQ=1`) | 10.06 (9.85-10.76) | 0.862x |
| `GGML_VK_MMVQ_ROWS=q2_0=4` | 11.43 (11.42-11.45) | 0.979x |
| `GGML_VK_MMVQ_WG=q2_0=large` | 10.25 (10.22-10.26) | 0.878x |
| large, 4 rows | 11.47 (11.45-11.52) | 0.983x |
| `GGML_VK_MMVQ_LANES=q2_0=8`, 4 rows | 11.38 (9.96-11.40) | 0.975x |

The default is the fastest, so nothing changes for Q2_0. Profile (`GGML_VK_PERF_LOGGER=1`, tg16, about 87.5 ms per
token): the Q2_0 mat-vecs take 76 ms (87%) at 95 GB/s on average, 69% of the theoretical 136.5 GB/s, more than any
model in the [bandwidth table](tg-bandwidth.md) (51-61%). gate/up/down (25 MB per call) reach 97-99 GB/s, the output layer
(358 MB) 104 GB/s. Only `MUL_MAT_ADD` m=5120 k=6144 is lower, 70 GB/s against 92 GB/s for the same shape without
the add (could be the logger, its `MUL_MAT_ADD` lines are not always right). The Hadamard rotation of the inputs
runs as f32 mat-muls with a 1024x1024 matrix, 0.8 ms per token. Meteor Lake is not measured (Q2_0 is not in its
MMVQ list, so it runs the fp16 path).

MTP: `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` loads and drafts with `--spec-type draft-mtp`. llama-server, one request
with a 4559-token prompt, `-ngl 99 -fa on -c 8192 -np 1 --spec-draft-n-min 0 --spec-draft-n-max 7 --spec-draft-p-min 0.6`,
one run each:

| Run | tokens generated | t/s | draft acceptance | mean len |
|---|---|---|---|---|
| no MTP (tg128 above, depth 0) | - | 11.67 | - | - |
| MTP, default sampling | 3301 | 16.56 | 0.741 | 4.10 |
| MTP, `--temp 1.0 --top-k 20 --top-p 0.95 --presence-penalty 1.0` | 1331 | 21.91 (1.88x) | 0.793 | 4.87 |
| same, `-ctk q8_0 -ctv q8_0` | 2930 | 18.16 | 0.748 | 4.03 |

- With the default sampling the model repeated "Wait, ..." corrections and wrote 2.5x more tokens; with Prism's
  sampling settings (temperature 1, top-k 20, top-p 0.95) plus a presence penalty it did not.
- The outputs differ between runs (temperature 1), so t/s follows the mean draft length. One draft + verify step
  takes about 222 ms in both the f16 and the q8_0 run; at this length (up to 7.5k tokens) a q8_0 cache shows no
  speed cost. Prompt processing: 161 t/s (f16), 169 t/s (q8_0).
- `--spec-draft-n-max 7`: the Vulkan mat-vec takes up to 8 columns, so 7 drafts + 1 stay on the MMVQ path.
  Measured (build 20f97df, `--temp 0`, q8_0 KV, 10.3k-token prompt, `--spec-draft-p-min 0.6`, 3 runs each):

  | n-max | tg t/s (3 runs) | median | mean len | draft acceptance | time per draft + verify step |
  |---|---|---|---|---|---|
  | 3 | 22.44 / 22.25 / 22.33 | 22.33 | 3.65 | 93.1% | 163 ms |
  | 5 | 22.67 / 22.77 / 23.44 | 22.77 | 4.83 | 88.2% | 212 ms |
  | 7 | 22.72 / 22.34 / 23.16 | 22.72 | 5.71 | 84.0% | 251 ms |
  | 9 | 16.07 / 15.91 / 15.89 | 15.91 | 6.30 | 80.4% | 392 ms |

  3 to 7 are within the noise: each extra draft adds about 20 ms per step (MTP head and output layer, wider
  verify), and the longer mean length pays for it. With 9 drafts the verify batch has 10 tokens and leaves the
  mat-vec path, the step time jumps by 140 ms and t/s drops 30%. 3, 5 and 7 give byte-identical outputs
  (1562 tokens), 9 a different one (1626 tokens; other kernels, other rounding). Keep n-max at 7 or below
  (8 not measured, its verify batch of 9 is past the same limit). The MTP head of `qwen35` models is one trained
  head used again for each draft, so n-max is not capped by a head count.

## Dense 27-31B models on Lunar Lake (Gemma-4 31B, Qwen3.8-27B)

Driver 32.0.101.9028, build 20f97df, `-fa 1`, q8_0 K/V, `-ub 1024 -b 1024` (`dense-prof.ps1`, `g31-probe.ps1`,
`kq-probe.ps1`). Gemma-4-31B-it UD-Q3_K_XL (14.3 GiB): pp1024 151.3 / 85.2 t/s and tg64 4.87 / 3.34 t/s at depth
0 / 12288.

Where the time goes (`GGML_VK_PERF_LOGGER`, Gemma-4 31B):
- tg at depth 0: dense mat-vecs are 95% of GPU time (q3_K 44%, q4_K 36%, q5_K 7%). For the same shape
  (m=21504, k=5376) q3_K and q4_K process about the same weights per second (q3_K 165, q4_K 156 G/s in one run),
  so these mat-vecs are limited by decoding the weights, not by bandwidth: q3_K reads 56-71 GB/s, q4_K 75-93 GB/s,
  the q4_K output layer 96 GB/s. The same op is up to 25% faster or slower between runs (GPU clock), so compare
  settings only within one run.
- tg at depth 12288: flash attention grows from 7 to 64 ms per token (SWA layers 36 ms: K/V of 2048 cells for a
  window of 1024; global layers 28 ms), 24% of the token. It reads the q8_0 cache at only 20-25 GB/s.
- pp1024 at depth 12288 (10.6 s with the logger): quantized mat-muls 5.9 s at about 10 TFLOPS, flash attention
  4.0 s at 3.0 TFLOPS (global layers, 301 ms per layer) and 3.6 TFLOPS (SWA layers). This is why pp drops from
  151 to 85 t/s with depth. The prefill kernel now splits QK over more subgroups, see "Flash attention prefill: QK
  split" below.

KV cache type at depth 12288 (t/s, median of 2 alternating rounds):

| K/V cache | pp1024 | tg64 |
|---|---|---|
| q8_0 (Intel decode kernel reads q8_0) | 91.2 | 3.52 |
| f16 | 76.6 | 3.38 |
| q8_0, `GGML_VK_XE_FA_NO_Q8_DECODE=1` (generic decode shader; knob gone since the rebase onto 6f5774124) | - | 2.97 |

q8_0 stays the best choice for both.

Dense K-quant mat-vec shapes (tg64 at depth 0, median of 3 alternating rounds; ms per token in the dense mat-vecs of
each type from one profile per setting; a type the setting does not touch shows the clock of that run):

| Setting | Gemma-4 31B tg64 | q3_K ms | q4_K ms | q5_K ms | Qwen3.8-27B UD-Q3_K_XL tg64 |
|---|---|---|---|---|---|
| default (large workgroup, 4 rows) | 5.19 | 78.1 | 69.7 | 13.0 | 6.22 |
| Q3_K one subgroup, 2 rows (new default) | 5.33 (1.027x) | 71.5 | 69.4 | 13.0 | 6.22 |
| Q4_K one subgroup, 4 / 2 rows | 5.14 / 5.14 | 78.5 / 78.0 | 72.5 / 70.4 | 13.2 / 13.0 | 6.20 / 6.19 |
| Q5_K one subgroup, 4 / 2 rows | 5.20 / 5.15 | 77.9 / 78.0 | 69.6 / 70.0 | 13.0 / 13.0 | 6.24 / 6.25 |
| Q3_K, Q4_K, Q5_K one subgroup, 2 rows | 5.21 | 71.6 | 70.6 | 13.0 | 6.20 |

An earlier run (`g31-probe.ps1`) gave the same order for Q3_K: per token 78.5 ms (default), 72.6 (one subgroup,
4 rows), 72.0 (one subgroup, 2 rows), fp16 path much slower (tg 4.42 against 5.18). All settings pass
`test-backend-ops -o MUL_MAT` for q3_K, q4_K and q5_K on the Arc 140V. Not measured: other models with dense
Q3_K (small share in Qwen3.6 / Qwen3-Coder UD quants) and the multi-column (MTP verify) variants.

Qwen3.8-27B UD-Q3_K_XL is mostly IQ types: iq3_s about 38 ms per token at 69-75 GB/s, iq4_xs about 31 ms at
87-92 GB/s, the q5_K output layer 102 GB/s; dense K-quants are only 23 of 160 ms. Dense IQ3_S / IQ3_XXS rows per
workgroup (`iq-probe.ps1`, build 198a7e7, same setting for both types, tg64 median of 3 alternating rounds, ms per
token incl. the mat-vecs fused with ADD; iq4_xs is not touched and shows the clock of each run):

| Setting | tg64 | iq3_s ms | iq3_xxs ms | iq4_xs ms |
|---|---|---|---|---|
| default (8 rows, one subgroup) | 6.28 (6.17-6.29) | 48.8 | 12.8 | 58.1 |
| 1 row | 6.10 | 50.8 | 14.9 | 57.9 |
| 2 rows | 6.34 | 46.9 | 12.6 | 57.6 |
| 4 rows (new default) | 6.41 (6.34-6.42) | 45.6 | 12.3 | 57.8 |
| 8 rows | 6.28 | 48.5 | 12.7 | 57.5 |
| large workgroup, 2 / 4 rows | 5.71 / 5.95 | 60.0 / 54.5 | 16.3 / 14.6 | 57.5 / 57.3 |
| grid in shared memory (`GGML_VK_MMVQ_IQ_SHMEM=1`) | 5.86 | 58.6 | 11.6 | 57.6 |

All pass `test-backend-ops -o MUL_MAT` for iq3_s / iq3_xxs on the Arc 140V. The multi-column variants already used
4 rows, so MTP verify batches do not change. MoE IQ3 keeps 16 rows.

Flash attention decode with the SWA mask (`fa-probe.ps1`, `fa-probe2.ps1`, build 776b074 + patch). The SWA layers
keep 2048 cells for a window of 1024, so about half of the chunks are -inf for every query row. The Intel decode
kernels now skip them: phase 1 (QK per 32-cell chunk) writes P = 0 and the chunk max -FLT_MAX/2 without loading K,
phase 2 (PV per block of 256 cells) skips the V load and the multiply when every chunk max of the block is that
value. Gemma-4 31B at depth 12288, q8_0 K/V, flash attention us per call (median over the token graphs with
`GGML_VK_PERF_LOGGER`) and tg64 (median of 2 alternating rounds):

| Setting | SWA (head 256) us | global (head 512) us | FA ms per token | tg64 |
|---|---|---|---|---|
| no skip (`GGML_VK_XE_FA_NO_MASK_SKIP=1`) | 651 | 2373 | 56.3 | 4.45 (4.44-4.46) |
| skip in phase 1 and 2 (new default) | 301 | 2267 | 37.7 | 4.86 (4.84-4.87) |

Phase 2 was the larger part (SWA 519 of 626 us, global 1746 of 2515 us in the first probe), so skipping only in
phase 1 gave about 5% on the SWA layers. Greedy text (96 tokens after a 47 KB prompt) is byte-identical with and
without the skip for q8_0 and f16 K/V. `test-backend-ops -o FLASH_ATTN_EXT` on the Arc 140V passes for head size
256 / 512 (339/339) and the new SWA mask cases (33/33, `swa_mask` in the name); a deliberate error in the skip of
phase 1 or phase 2 makes all 33 fail. Lavapipe does not run the Intel kernels.

Phase 2 shape on Xe2 (`fa-shape.ps1`, `fa-ph2-check.ps1`): for head size >= 256 phase 2 now uses blocks of 128
cells (8 subgroups) and 32 output columns per workgroup instead of 256 and 16. Only both changes together gave a
stable gain; 128 cells alone or 32 columns alone did not. Gemma-4 31B at depth 12288, q8_0 K/V, flash attention
us per call (`fa-probe2.ps1`):

| Phase 2 shape | SWA (head 256) us | global (head 512) us | FA ms per token |
|---|---|---|---|
| 256 cells, 16 columns (old, `GGML_VK_XE2_FA_PH2_OLD_SHAPE=1`) | 301 | 2267 | 37.7 |
| 128 cells, 32 columns (new default) | 254 | 1610 | 28.8 |

tg64, q8_0 K/V, ub/b 1024, build e27f959 + patch, new and old shape in alternating runs (Gemma at depth 12288: 9
rounds in two sessions, the rest 3 rounds), median (min-max):

| Model | Depth | old shape | new shape |
|---|---|---|---|
| Gemma-4 31B UD-Q3_K_XL | 0 | 5.75 (5.68-5.76) | 5.78 (5.64-5.81) |
| Gemma-4 31B UD-Q3_K_XL | 12288 | 4.80 (4.68-4.83) | 4.98 (4.94-5.01) |
| Qwen3.8-27B UD-Q3_K_XL | 0 | 6.48 (6.46-6.49) | 6.48 (6.45-6.49) |
| Qwen3.8-27B UD-Q3_K_XL | 12288 | 5.92 (5.91-5.94) | 6.06 (6.03-6.06) |

In the rounds without a drop, Gemma at depth 12288 gained 2.7-6.4%; the 8.9 ms saved in flash attention predict
about 4.5%. Four of the 18 Gemma depth 12288 runs (two per shape) dropped to 4.38-4.43 t/s, and one Qwen depth 0 run to 5.60; these
are left out of the table above. Since both shapes dropped to the same level, the cause is outside the shape
(GPU clock or power state). An earlier run with 2 rounds showed +8-9% for Gemma, but the old shape was slower in
that run (4.47-4.57) than in any later run. Depth 4096 was within noise. `test-backend-ops -o FLASH_ATTN_EXT`
passes on the Arc 140V with the new and the old shape: head size 256 / 512 339/339, `swa_mask` 33/33 (also
with `GGML_VK_XE_FA_NO_MASK_SKIP=1`). The skip of masked blocks in phase 2 works per block of 128 cells with the
new shape; with blocks of 128 cells and a deliberate error in that skip, all 33 `swa_mask` cases fail.

The MoE models use the new shape too (build 7b008bb, same settings, 4 alternating rounds, tg64 median (min-max)):

| Model | Depth | old shape | new shape |
|---|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL | 0 | 24.27 (24.02-24.35) | 24.47 (24.24-24.57) |
| Gemma-4 26B-A4B UD-IQ4_NL | 12288 | 20.35 (20.10-20.47) | 20.68 (20.49-20.75) |
| Qwen3.6-35B-A3B UD-IQ3_S | 0 | 32.35 (31.98-32.78) | 32.32 (31.90-32.70) |
| Qwen3.6-35B-A3B UD-IQ3_S | 12288 | 28.16 (28.11-28.40) | 27.93 (27.74-28.04) |

At depth 12288 Gemma-4 26B-A4B was faster in every round (+0.3-2.8%), Qwen3.6-35B-A3B slower in every round
(-0.3-1.9%). Phase 2 runs head size / output columns workgroups per KV head, so the new shape has a quarter of the
subgroups in flight: 8 per 32 columns of each KV head. With few KV heads (Qwen3.6-35B-A3B probably 2 x 256, 128
subgroups) that is likely too few for the Arc 140V; the dense models and Gemma-4 26B-A4B have 256 or more. Not
verified with per-call times; the shape is kept since the loss is below the run-to-run noise.

### Flash attention prefill: QK split (Lunar Lake)

In the Intel prefill kernel (`flash_attn_prefill.comp`) a workgroup of 16 subgroups holds 256 / (head size / 64)
query rows: 32 for head size 512, 64 for 256. Only rows / 16 subgroups computed QK^T (2 for head size 512, 4 for
256), the others waited at the barrier; all 16 shared the PV product. Now 8 subgroups compute QK: each takes its
16 rows and 128 of the head dimension, keeps that part of Q in registers (no Q in shared memory any more), and the
partial scores are added in shared memory before the softmax. KV cells per iteration: 32 for head size 256, 16 for
512 (32 does not fit in 48 KB there).

Shapes tried (`fa-prefill-sweep.ps1`, probe patch), Gemma-4 31B / Qwen3.8-27B, pp1024 at depth 12288, flash
attention ms per call in the last graph, median of 2 alternating rounds (GFLOPS in brackets):

| Shape | Gemma-4 31B head 256 (SWA) | Gemma-4 31B head 512 (global) | Qwen3.8-27B head 256 |
|---|---|---|---|
| old (QK on rows / 16 subgroups) | 16.0 (4,296) | 258.1 (3,480) | 71.9 (4,659) |
| QK on all 16 subgroups, 16 cells | 20.3 (3,385) | 217.2 (4,116) | 75.1 (4,465) |
| slices of 128 (8 subgroups), 16 cells | 18.5 (3,710) | 198.6 (4,499) | 71.4 (4,707) |
| slices of 128, 32 cells (head size 256 only) | 15.2 (4,507) | - | 63.5 (5,282) |
| 512 threads (twice the rows, half the K/V reads), 16 cells | 20.2 (3,408) | 259.8 (3,439) | 89.3 (3,751) |

- Fewer slices were faster than one slice per subgroup (less to add up), and 16 instead of 32 cells per iteration
  cost head size 256 more than the split gained.
- Twice the rows per workgroup did not help, so the kernel is not limited by reading K/V.
- The new default takes the best row per head size: slices of 128, 32 cells for head size 256, 16 for 512.

New default vs `GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1` (`fa-prefill-check.ps1`, build ef7d063 + patch, q8_0 K/V,
`-ub 1024 -b 1024`, Dell Optimizer Ultra Performance, pp1024 t/s, median of alternating rounds):

| Model | Depth | old | new | |
|---|---|---|---|---|
| Gemma-4 31B UD-Q3_K_XL (6 rounds) | 12288 | 112.82 | 121.06 | +7%, faster in 5 of 6 rounds |
| Qwen3.8-27B UD-Q3_K_XL (3 rounds) | 12288 | 146.92 | 152.53 | +4%, never slower |
| Gemma-4 26B-A4B UD-IQ4_NL (3 rounds) | 12288 | 512.97 | 574.96 | +12%, +11-14% per round |
| Qwen3.6-35B-A3B UD-IQ3_S (3 rounds) | 12288 | 538.30 | 537.97 | unchanged |
| all four | 0 | | | unchanged |

Gemma-4 26B-A4B flash attention per call: head size 512 141.6 -> 111.4 ms, 256 6.6 -> 6.1 ms. Qwen3.6-35B-A3B
head size 256 46.0 -> 42.4 ms, too small a part of its prefill to show in pp. `test-backend-ops -o FLASH_ATTN_EXT`
(head size 256 / 512) passes 339/339 with the new and the old kernel; with the last slice of the partial scores
left out, 93 cases fail.

### Flash attention at 9-48 tokens and MXFP4 word loads (Lunar Lake)

Two Meteor Lake changes checked on Lunar Lake (driver 32.0.101.9028, build 66f94f033 with a probe patch,
`lunar-fa-mxfp4.ps1` and `lunar-defaults-check.ps1`, 2-3 alternating rounds).

With a q8_0 cache, 9-63 tokens ran the generic shader: the Intel decode kernels stopped at 8 tokens and the f16 copy
for the prefill kernel started at 64. The decode kernels read q8_0 directly and work for any number of tokens.
FLASH_ATTN_EXT per call at KV 16384 (test-backend-ops perf), q8_0, us, generic shader / decode kernel / f16 copy and
prefill kernel:

| shape (head size, KV heads x query heads) | 9 tokens | 16 tokens | 32 tokens | 48 tokens |
|---|---|---|---|---|
| 128, 4 x 8 (Qwen3-Coder) | 12,707 / 1,877 / 3,670 | 12,563 / 2,928 / 3,658 | 14,328 / 5,769 / 3,712 | 25,086 / 8,604 / 3,977 |
| 256, 2 x 8 (Qwen3.6) | 21,614 / 1,317 / 4,315 | 21,852 / 2,030 / 4,347 | 24,522 / 3,691 / 4,366 | 27,689 / 5,349 / 4,473 |
| 256, 8 x 2 (Gemma-4 sliding) | 21,704 / 3,484 / 11,292 | 21,468 / 3,954 / 11,308 | 29,654 / 7,809 / 11,331 | 37,217 / 11,492 / 17,925 |
| 512, 2 x 8 (Gemma-4 global) | 51,391 / 2,720 / 7,429 | 52,609 / 4,009 / 7,489 | 56,997 / 7,807 / 8,660 | 72,596 / 12,932 / 10,901 |
| 256, 4 x 6 (Qwen3.8 27B) | 21,608 / 2,580 / 7,293 | 21,877 / 3,901 / 7,303 | 27,652 / 7,588 / 7,393 | 49,823 / 10,987 / 9,661 |

Default now: q8_0 through the decode kernels up to 32 tokens (16 at head size 128, where the copy is ahead from 24),
the f16 copy from there. With f16 K/V the decode kernels are faster than the prefill kernel only for head size 256
with 8 query heads per KV head (9-16 tokens 2,632 -> 1,225-1,688 us at KV 16384, 563 -> 290-415 at KV 4096); for the
other shapes they are 0.5-0.9x, so f16 keeps 8 tokens there. `GGML_VK_XE_FA_DECODE_MAX_N` sets the limit.

MXFP4 MoE mat-vec with the Xe-LPG word loads and table-free decode (gpt-oss-20b, 32 experts, 4 used, 1 token): gate/up
483 -> 368 us, down 251 -> 187 us (1.31-1.34x); now the default on Xe2 too.

llama-bench `-fa 1`, new defaults against the old decode limit (`GGML_VK_XE_FA_DECODE_MAX_N=8`, which for q8_0 now
means the copy from 9 tokens) or the byte loads, 2 rounds:

| model | test | new | old |
|---|---|---|---|
| gpt-oss-20b UD-Q4_K_XL | tg128 (byte loads) | 37.79 | 32.81 (+15.2%) |
| Gemma-4 26B-A4B UD-IQ4_NL | pp16 / pp32 at depth 16384, q8_0 | 44.24 / 65.81 | 38.41 / 61.82 |
| Qwen3.6-35B-A3B UD-IQ3_S | pp16 / pp32 at depth 16384, q8_0 | 33.81 / 49.52 | 32.21 / 47.43 |
| Qwen3.6-35B-A3B UD-IQ3_S | pp16 / pp32 at depth 16384, f16 | 34.09 / 48.40 | 32.27 / 48.52 |

Against the release (generic shader from 9 tokens), q8_0 at depth 16384: Gemma-4 26B pp16 24.16 -> 43.38, pp32
39.34 -> 64.28; Qwen3.6 pp16 23.71 -> 35.22, pp32 36.15 -> 48.21 (f16 cache 42.92 / 67.78 and 32.01 / 48.13).

test-backend-ops on the Arc 140V: FLASH_ATTN_EXT 6147/6147 (also with the decode kernels forced up to 48 tokens),
local cases at 8-48 tokens 84/84 with each setting, MUL_MAT_ID 1321/1321 (MXFP4 100/100). KLD against CPU logits
(`-c 512`, 10 chunks, base `-ngl 0 --no-op-offload`), new / old: q8_0 at `-ub 16` Qwen3.6 0.01133 / 0.01172, Qwen3.8
27B 0.00374 / 0.00375, Qwen3-Coder 0.00611 / 0.00624, gpt-oss 0.00676 / 0.00736; f16 at `-ub 16` Qwen3.6 0.01175 /
0.01172 (CPU `-ub 256` 0.01022); gpt-oss `-ub 1` word / byte loads 0.00451 / 0.00453 (4 chunks).

### Against upstream's latest (2026-12-24)

`lunar-vs-upstream.ps1`, upstream d5805a3 (build 13683) vs the fork cfb9a9d20, and the same fork build with its Xe2
changes off (`fork-xe2off`: `GGML_VK_XE2_MMVQ_LEGACY=1 GGML_VK_XE2_FA_PH2_OLD_SHAPE=1
GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1 GGML_VK_XE_FA_DECODE_MAX_N=8 GGML_VK_GDN_TB=1 GGML_VK_GDN_COPY_V=-1`; the
MXFP4 word loads, the gpt-oss f32 accumulator, the IQ MMVQ shaders, the Gated DeltaNet variant and the mask skip have
no Xe2-only knob and stay on). 3 rounds (2 at depth 16384), the order of the three swapped every round, median t/s:

| Model | Test | upstream | fork | fork-xe2off | fork / upstream | fork / xe2off | xe2off / upstream |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | pp512 | 667.5 | 664.5 | 636.0 | 1.00x | 1.04x | 0.95x |
| | tg128 | 31.5 | 35.3 | 30.1 | 1.12x | 1.17x | 0.96x |
| Qwen3.6-35B-A3B UD-IQ3_S | pp512 | 644.9 | 657.1 | 627.9 | 1.02x | 1.05x | 0.97x |
| | tg128 | 29.5 | 32.2 | 28.6 | 1.09x | 1.12x | 0.97x |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | pp512 | 850.4 | 844.1 | 849.4 | 0.99x | 0.99x | 1.00x |
| | tg128 | 41.2 | 46.7 | 40.3 | 1.14x | 1.16x | 0.98x |
| Gemma-4 26B-A4B UD-IQ4_NL | pp512 | 792.4 | 825.7 | 823.6 | 1.04x | 1.00x | 1.04x |
| | tg128 | 22.1 | 25.1 | 22.2 | 1.14x | 1.13x | 1.00x |
| gpt-oss-20b UD-Q4_K_XL | pp512 | 985.0 | 970.9 | 969.5 | 0.99x | 1.00x | 0.98x |
| | tg128 | 30.5 | 37.9 | 31.3 | 1.24x | 1.21x | 1.03x |
| Qwen3.6 UD-IQ3_S, d16384, q8_0 cache | pp512 | 475.0 | 465.9 | 443.9 | 0.98x | 1.05x | 0.93x |
| | tg128 | 26.1 | 27.0 | 25.0 | 1.03x | 1.08x | 0.96x |

The token generation lead over upstream is the fork's Xe2 work (at depth 0 mostly the MMVQ selection and shapes, the
only one of the six knobs on that path). In prefill the Xe2 changes give 4-5% on Qwen3.6 (Gated DeltaNet) and 5% at
depth 16384, where upstream is still 2% ahead (its Intel prefill kernel for a quantized cache, #34246, and later
changes); the six knobs were turned off together here, the prefill ones one at a time below. Upstream's
Xe2 int8 coopmat matmul (#35560) does not change pp512 here.

The prefill knobs one at a time (`lunar-prefill-knobs.ps1`, same day, c696550b9, the same upstream build, pp512
only, 3 rounds at depth 0 and 2 at depth 16384 with `-fa 1` and a q8_0 cache, median t/s, ratio to the fork):

| Model | Test | fork | no QK split | Gated DeltaNet off | upstream |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | pp512 | 668.2 | 1.01x | 0.96x | 1.00x |
| Qwen3.6-35B-A3B UD-IQ3_S | pp512 | 661.4 | 1.00x | 0.96x | 0.99x |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | pp512 | 855.4 | 1.00x | - | 1.00x |
| Gemma-4 26B-A4B UD-IQ4_NL | pp512 | 823.9 | 0.99x | - | 0.95x |
| gpt-oss-20b UD-Q4_K_XL | pp512 | 887.1 | 0.76x | - | 1.01x |
| Qwen3.6 UD-IQ3_S | pp512 @ d16384 | 465.4 | 0.99x | 0.96x | 1.01x |
| Gemma-4 26B-A4B UD-IQ4_NL | pp512 @ d16384 | 480.1 | 0.92x | - | 0.91x |
| gpt-oss-20b UD-Q4_K_XL | pp512 @ d16384 | 599.3 | 0.92x | - | 1.06x |

No QK split is `GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1`, Gated DeltaNet off `GGML_VK_GDN_TB=1 GGML_VK_GDN_COPY_V=-1`
(Qwen3.6 only). The QK split is what keeps Gemma-4 (head size 512) 9% ahead of upstream at depth 16384: without it the
fork is at upstream's 438 t/s. The Gated DeltaNet changes give Qwen3.6 4% at any depth. Both stay. gpt-oss swings
between rounds (depth 0: 500-965 t/s, depth 16384: 470-645; the other models within about 2%), so its 0.76x without
the QK split (head size 64 has no QK split) and upstream's 1.06x are noise. Qwen3.6 at depth 16384 is level with
upstream (1.01x; the 0.98x above was noise).

### Rebase onto 6f5774124: upstream's q8_0 decode kernel

Upstream #30641 reads a q8_0 / q4_0 cache in the Intel flash attention decode kernels; the fork's own version was
dropped in the rebase. The fork's limits for 9-32 tokens (`GGML_VK_XE_FA_DECODE_MAX_N`) stay. Depth 16384, `-fa 1
-ub 16`, q8_0 cache, median of 4 alternating rounds, release e577a2d45 (old) vs rebased 4a71efd40 (new), driver
9150:

| Model | pp1 | pp2 | pp4 | pp8 | pp16 |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S, old | 24.50 | 42.40 | 70.31 | 90.00 | 34.40 |
| Qwen3.6-35B-A3B UD-IQ3_S, new | 24.36 (0.99x) | 40.03 (0.94x) | 66.27 (0.94x) | 86.08 (0.96x) | 33.42 (0.97x) |
| Gemma-4 26B-A4B UD-IQ4_NL, old | 19.00 | 32.28 | 49.12 | 67.75 | 42.37 |
| Gemma-4 26B-A4B UD-IQ4_NL, new | 19.00 (1.00x) | 31.73 (0.98x) | 48.21 (0.98x) | 64.54 (0.95x) | 41.36 (0.98x) |

An f16 cache is unchanged (0.99-1.02x). FLASH_ATTN_EXT per call at pp4 (perf logger): Qwen3.6 (head size 256, KV
16640) 732-741 -> 1,061-1,080 us, Gemma-4 global layers (head size 512) 1,694-1,737 -> 2,164 us, Gemma-4 sliding
layers unchanged (157 us).

Tried and not kept: the fork's q8_0 loader (16-bit words, one `bitfieldExtract` per value) and its V prefetch
(next V tile in registers during the multiply) on upstream's kernel: 0.94-0.97x of old as well, pp1 0.93x, sliding
layers 157 -> 187 us. The remaining difference is the V staging: the fork stored the dequantized V tile as TM x TK
tiles (stride TM), upstream stores rows of Bc. Kept upstream's kernel.

### Rebase onto d6d4bb970: runtime shader compile

`rebase1-check.ps1`, 2026-12-27, driver 32.0.101.9150: igpu b1bb8a5f0 (on upstream d6d4bb970, #33639, shaders compiled
at runtime with shaderc) against c696550b9 (before, glslc of Vulkan SDK 1.4.363), alternating, median t/s.
`test-backend-ops` with the new build: MUL_MAT iq\* 540/540, MUL_MAT_ID iq\* 189/189, mxfp4 82/82 and 101/101, q8_0
111/111, GATED_DELTA_NET 98/98.

| Model | pp512 | tg128 | pp512 @ d16384 | tg32 @ d16384 | load |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 1.02x | 1.00x | | | 7.0 -> 7.7 s |
| Qwen3.6-35B-A3B UD-IQ3_S | 1.00x | 1.00x | 0.98x | 1.00x | 8.5 -> 9.1 s |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 1.01x | 0.99x | | | 7.0 -> 7.7 s |
| Gemma-4 26B-A4B UD-IQ4_NL | 0.97x | 0.99x | 1.06x | 1.00x | 8.9 -> 9.7 s |
| gpt-oss-20b UD-Q4_K_XL | 1.00x | 1.01x | 1.02x | 1.00x | 7.2 -> 7.9 s |

Depth 16384 with `-fa 1` and a q8_0 cache, 2 rounds; the 0.97x and 1.06x of Gemma-4 are within its round-to-round
spread. Load is the wall time of a whole `llama-bench -p 0 -n 16` process, 3 rounds: +0.6-0.8 s every time (the
shaders are compiled again in every process), and 17.6 s instead of 9.1 s for the first run of Qwen3.6 IQ3_S with the
new build (the driver compiled the new pipelines; its cache holds them afterwards).

### Rebase onto upstream b13725

`rebase2-check.ps1`, 2026-12-27, driver 32.0.101.9150: the fork on upstream b13725 (3bc92c891, f1ff618b5) against
b1bb8a5f0 (on d6d4bb970), alternating, median t/s, 3 rounds (2 at depth 16384). `test-backend-ops` with the new build:
the same 12 groups as on Meteor Lake, all pass (MUL_MAT_EPILOGUE 249/249, MOE_DOWN_SUM 79/79).

| Model | pp512 | tg128 | pp2048 `-ub 2048` | pp512 @ d16384 | tg32 @ d16384 | load |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 1.01x | 1.04x | 1.12x | | | 8.0 -> 8.9 s |
| Qwen3.6-35B-A3B UD-IQ3_S | 0.99x | 1.03x | 1.01x | 1.03x | 1.03x | 9.1 -> 10.3 s |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 1.01x | 1.01x | | | | 8.0 -> 9.3 s |
| Gemma-4 26B-A4B UD-IQ4_NL | 0.96x | 1.01x | | 1.00x | 1.03x | 10.1 -> 10.4 s |
| gpt-oss-20b UD-Q4_K_XL | 1.12x | 1.08x | | 1.03x | 1.02x | 8.2 -> 9.0 s |

gpt-oss 1.12x / 1.08x at depth 0 is mostly a slow first old round (606 and 28.9 t/s). Load is +0.3-1.3 s; the
shaders of upstream's new paths are compiled too.

Gemma-4 pp512 is slower for real: 4 more alternating rounds (`next-ops.ps1`) gave 0.967x (old 813.9 / 824.7 / 828.0
and one 592.2, new 784.4-794.8). In the perf logger only the MoE gate_up matmul (IQ3_S, MUL_MAT_ID) changed: 6962 ->
8130 us per call (+17%); the IQ4_NL down projection 4920 -> 4975, the dense q8_0 matmuls the same. On Lunar Lake with
the Windows driver this matmul is the f16 XMX shader (`mul_mm.comp` with coopmat; the weights are dequantized into
shared memory), not integer dot MMQ, so the MMQ ID knobs do nothing (`lunar-iq3s-moe.ps1`: `GGML_VK_MMQID_K_SG=32`,
`GGML_VK_MMQID_BK=2`, the int8 conversion: new / old 0.95-0.98x every time). Upstream #34104 dequantizes IQ3_S and
IQ3_XXS 8 values per load (`LOAD_VEC_A=8`) instead of 4. With 4 again (`lunar-iq3s-lv4.ps1`, 4 alternating rounds,
pp512; gate_up per call, perf logger):

| model | old | new (8) | probe (4) |
|---|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL | 743.2 | 710.9 (0.956x) | 720.2 (0.969x) |
| Qwen3.6-35B-A3B UD-IQ3_S | 625.7 | 621.3 (0.993x) | 629.2 (1.006x) |
| Qwen3.6-35B-A3B UD-IQ2_XXS | 606.4 | 640.9 (1.057x) | 649.0 (1.070x) |
| Gemma-4 IQ3_S gate_up, us per call | 7,394 | 8,679 | 7,305 |

The fork now builds IQ3_S and IQ3_XXS with `LOAD_VEC_A=4` again: the gate_up matmul is back at the old time, the three
models +1.2-1.3% against upstream's 8 in these `-r 1` rounds. `-r 1` times the one run right after llama-bench's
warmup, which moves by several percent: the same three builds with `-r 10` and the perf logger (GPU time per graph,
median of the 10 timed runs) gave old 655.5 ms (634.5-658.7), new 688.3 ms (+5.0%; the gate_up alone is +38 ms), probe
655.5 ms (637-717); llama-bench 775.2 / 737.2 / 762.8 t/s (the probe's mean pulled down by two slow runs). So
`LOAD_VEC_A=8` was the whole regression and nothing is left outside the GPU op times. The warmup graph is 985-1059 ms
in all three builds (large q8_0 matmuls 3-6 ms instead of 1 ms): GPU time, not shader compile, which happens in the
warmup and is not timed. The scripts use `-r 5` from now on; llama-bench prints the mean, which one or two slow runs move, so builds are judged by the median of alternating rounds or of the perf logger GPU time per graph. On Meteor
Lake these types run integer dot MMQ in prefill, so the change does not reach them there. lavapipe: MUL_MAT 109/109,
MUL_MAT_ID 39/39 for IQ3_S / IQ3_XXS through `mul_mm.comp`; a scale error in the IQ3_S dequant fails 27/60 and 7/31, a
factor 2 in IQ3_XXS 22/49 and 3/8 (0.75 instead of 0.5 in the IQ3_XXS scale passed: the quantizer puts the 4-bit scale at 9-15 for the test data,
so the error is 0.25 / (s + 0.5) = 1.6-2.6% per block, NMSE about 3.5e-4 against the 5e-4 limit).

KLD of the prefill with `LOAD_VEC_A=4` (`lunar-kld-lv4.ps1`, 4fd2c2425, 20 chunks, -c 512, base CPU -ub 512; the text
is the current docs, so the values differ a little from the earlier runs): Qwen3.6-35B-A3B UD-IQ3_S fork 0.0109 / fork
off 0.0107 / CPU -ub 256 0.0103, UD-IQ2_XXS (IQ3_XXS tensors) 0.0114 / 0.0114 / 0.0113. No nan.

The first build of the port aborted on Qwen3.6 and Gemma-4 with "no IQ grid table": upstream's epilogue fusion
(#33412) creates matmul pipelines with extra bindings, and the fork told the grid-buffer MMVQ pipelines by their
binding count. They now carry a flag; MUL_MAT_EPILOGUE tests for IQ2_XXS, IQ2_S, IQ3_S and IQ4_NL were added.

KLD against CPU logits (`lunar-kld-next.ps1`, f1ff618b5; "decode, fork off" also
sets `GGML_VK_MOE_FUSE_MMVQ=1`). Mean KLD:

| Model | prefill fork / off (20 chunks) | decode `-ub 1` fork / off / no MMVQ (6 chunks) | q8_0 cache `-ub 1` / `-ub 16` / max n 8 | CPU `-ub 256` / CPU q8_0 |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 0.0128 / 0.0126 | 0.0118 / 0.0114 / 0.0112 | 0.0119 / 0.0116 / 0.0113 | 0.0110 / 0.0107 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.0068 / 0.0068 | 0.0069 / 0.0067 / 0.0066 | 0.0069 / 0.0069 / 0.0067 | 0.0070 / 0.0084 |
| gpt-oss-20b UD-Q4_K_XL | 0.0082 / 0.0082 | 0.0043 / 0.0070 / 0.0068 | 0.0054 / 0.0079 / 0.0063 | 0.0000 / 0.0075 |
| Qwen3.8-27B UD-Q3_K_XL | 0.0047 / 0.0047 | 0.0045 / 0.0044 / 0.0043 | 0.0045 / 0.0043 / 0.0043 | 0.0000 / 0.0036 |

No nan; every fork run is within 1-2 standard errors of its fork-off run. Prefill fork and fork off are identical for
Qwen3-Coder and gpt-oss (the prefill runs the XMX matmul, the fork's switches do not touch it).

## Qwen4 prompts: n_kv-wide mask instead of row lists (Lunar Lake)

The prefill of Qwen4-35B-A3B UD-IQ4_NL got slower between the releases igpu-b13418 and igpu-b13899 (the rebase onto
b13725), `lunar-pp-releases.ps1` (release zips, -b 2048 -ub 512, 2 rounds), pp512 at depth 0 / 8192: b13105 487 / 405,
b13418 512 / 411, b13899 498 / 268, b13907 511 / 274 t/s. Per op at pp2048 depth 0 only the attention grew (b13105
73 ms, b13907 652 ms for the 4 ubatches). Since b13725 the QSA layers attend through row lists (ggml_flash_attn_ext_rows):
one list per 8 tokens, sized n_group * pad(n_sel, 256) = 18432 cells, while the union of 8 selections is at most n_kv
cells (2048 at depth 2048) plus the tails; the rest is padding, masked, which the kernels read anyway.

`LLAMA_KV_ROWS_DISABLE=1` (the n_kv-wide mask for everything, as up to b13418), b13907: pp512 at depth 0 / 8192 /
32768 1.027x / 1.647x / 1.317x, tg64 1.033x / 0.998x / 0.832x. So prompts now take the mask with one sequence and
decode keeps the lists (`qwen4-qsa-mask.ps1`, 6c64bdd46, 2 rounds):

| test | lists (before) | prompts with the mask | mask for all |
|---|---|---|---|
| pp512 d0 | 511.7 | 528.2 (1.032x) | 526.3 |
| pp512 d8192 | 272.4 | 421.6 (1.548x) | 420.5 |
| pp512 d32768 | 205.4 | 274.4 (1.336x) | 276.3 |
| tg64 d0 | 20.0 | 23.1 | 23.5 |
| tg64 d8192 | 21.2 | 21.4 | 21.4 |
| tg64 d32768 | 19.9 | 20.3 | 18.8 |

With several sequences the lists stay (they skip the other sequences' cells of a unified cache).
`LLAMA_QSA_PROMPT_ROWS=1` restores the lists for prompts. A kernel that stops at the list's padding would let the lists
win for prompts too.

The row-list path on Lunar Lake (`qwen4-fa-probe.ps1`, `GGML_VK_PROBE_FA_LOG=1`): a list of 8 tokens counts as a decode
shape, and with a q8_0 cache it takes the generic scalar kernel (Br 8, Bc 32, over the f16 copy of the cache);
with an f16 cache the Xe decode kernel reads the lists. test-backend-ops at the Qwen4 prompt shape, ms per call, q8_0
/ f16: list 18432 with 2304 live 49.8 / 31.2, 8448 live 146.9 / 65.3, 18432 live 351.1 / 108.8, list 2304 42.7 /
10.4. With the model (`qwen4-f16-lists.ps1`, 2 rounds, t/s) against q8_0 with the mask: f16 with the mask pp512
d8192 / d32768 1.25x / 1.11x, tg64 1.11x / 1.07x; f16 with the lists 1.01x / 1.02x, tg64 1.11x / 1.01x. The q8_0 mask
baseline of that run was low (d8192 310 against 422 before), so the f16 gain needs another run before it becomes a
recommendation.

Block skip in the Xe FA prefill kernel (branch igpu-xe-fa-skip, 43f869604; not adopted): each workgroup scans the mask
of its rows once and skips blocks of p_per_iter keys that are -inf for every row, as `flash_attn_lpg` does on Meteor
Lake. `lunar-xe-fa-skip.ps1`: test-backend-ops FLASH_ATTN_EXT 6467/6467 with and without the skip, 6382/6467 with
wrong blocks marked (`GGML_VK_XE_FA_SKIP_BREAK=1`). t/s, 2 rounds, skip / no skip:

| model | test | ratio |
|---|---|---|
| Qwen4 | pp512 d0 / d8192 / d32768 | 0.974x / 0.953x / 0.997x |
| Qwen3.6 UD-IQ3_S | pp512 d0 / pp2048 d0 / pp512 d8192 | 0.987x / 0.985x / 0.909x |
| Qwen4 | tg64 d32768 (does not use the kernel: the noise) | 0.944x |

A workgroup holds 16 tokens (8 on the coopmat tile after folding 8 heads), and the union of their QSA picks leaves
almost no block empty; `flash_attn_lpg` holds 2 tokens. Fewer tokens per workgroup would cost the coopmat tile, so
the deep prefill on Lunar Lake stays at the mask path (the b13418 speed).

## What the profiles say (Lunar Lake, tg)

- Large dense mat-vecs (lm_head, big FFNs) reach about 100 GB/s of the ~136 GB/s theoretical bandwidth.
  Dense models are close to the limit; only fewer bytes per weight make them faster.
- GPU time is 96-97% of wall time, so host-side submission is not the bottleneck.
- How the IQ grid table reaches the shader matters: a GLSL constant array indexed per lookup was 2x slower than the
  shared memory copy on the Windows driver, while a storage buffer beat the shared memory copy by about 4%.
- Small MoE mat-vecs with IQ quants are limited by the cost of decoding each weight, not by bandwidth
  (about 100-115 G weights/s for IQ2_S/IQ3_S experts against about 150-230 for K-quants).
- IQ2_S MoE gate/up (m=512, k=2048, 60 us per call): removing parts of the decode in a test build gave 55 us without the sign apply,
  53 without the grid load, 49 when the grid address does not depend on loaded data, and 44 with no decode at all.
  So the chain of dependent loads costs more than the instruction count, and even without decode this shape
  stays at about 60 GB/s. Fewer rows per workgroup helped more than any of these (50 us at 4 rows); lane split did not help.
- Meteor Lake, small IQ MoE experts (Qwen3.6 IQ2_XXS / IQ2_S gate/up 512x2048, IQ2_S / IQ3_S down 2048x512):
  rows per workgroup 8 (default) / 4 / 2 / 1, the large workgroup and subgroup 16 / 32 with 4 rows were tried
  (`mtl-smallexp.ps1`, 5 alternating rounds). Per-call times moved by up to 5-15% (IQ2_XXS 6.0 -> 5.0 ms per token
  with the large workgroup, IQ2_S slower there), but tg128 stayed within noise on Qwen3.6 UD-IQ2_XXS (medians
  23.4-24.0, default 23.6) and the default was best on UD-IQ3_S (20.59 vs 19.70-20.52). Subgroup 32 was slower on
  both. The default stays.
- Lane split helps IQ3_S but makes IQ4_NL slower (k=704 down: 202 -> 245 us at 4 lanes, 349 us at 2),
  probably because neighbouring lanes then read different rows.
- `MUL_MAT_ADD` timings in the perf logger sometimes jump 2-3x without any change in wall time; treat that line with care.

## Release check: KLD against CPU logits (Lunar Lake)

`lunar-kld-release.ps1`, af75c79c4, README-igpu.md and docs/igpu joined, `-c 512`, `-fa 1`, base from the CPU (`-ngl 0
--no-op-offload`, `-ub 512`, 20 chunks). Prefill `-ub 512` (20 chunks) with the fork's prefill changes on and off
(`GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1 GGML_VK_GDN_TB=1 GGML_VK_GDN_COPY_V=-1`); decode `-ub 1`, so every matmul is a
mat-vec (6 chunks), with the fork's MMVQ selection, upstream's (`GGML_VK_XE2_MMVQ_LEGACY=1
GGML_VK_XE2_FA_PH2_OLD_SHAPE=1`) and no MMVQ (`GGML_VK_DISABLE_MMVQ=1`). Mean KLD (same top):

| model | CPU `-ub 256` | prefill fork / off | decode fork / off / no MMVQ |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 0.0124 (94.2%) | 0.0123 (94.0%) / 0.0126 (93.6%) | 0.0126 (95.2%) / 0.0118 (94.7%) / 0.0106 (95.0%) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.0070 (95.6%) | 0.0066 (95.5%) / same | 0.0061 (96.6%) / 0.0062 (96.5%) / 0.0058 (96.7%) |
| gpt-oss-20b UD-Q4_K_XL | 0 (99.98%) | 0.0075 (95.4%) / same | 0.0042 (96.6%) / 0.0051 (96.3%) / 0.0049 (96.5%) |
| Qwen3.8-27B UD-Q3_K_XL | 0 (100%) | 0.0041 (95.1%) / 0.0042 (94.9%) | 0.0037 (96.3%) / 0.0034 (96.7%) / 0.0035 (96.4%) |

No nan (gpt-oss with its f32 down projection). The fork's runs are within 1-2 standard errors of the runs without its
changes; Qwen3.6 decode with MMVQ is 0.002 above the f16 mat-vec, as expected from the q8_1 activations, with the
highest same top. Qwen3-Coder and gpt-oss use neither the QK split nor Gated DeltaNet, so their prefill runs are
identical. Gemma 4 it is left out (see mtp-kld.md).

Recheck at 626268b4b (the flash attention and MXFP4 changes since run only on Xe-LPG), same script and settings:
Qwen3.6 CPU `-ub 256` 0.0111, prefill 0.0124 / 0.0127, decode 0.0139 / 0.0126 / 0.0124; Qwen3-Coder 0.0068, 0.0066
/ same, 0.0070 / 0.0061 / 0.0060; gpt-oss 0, 0.0076 / same, 0.0045 / 0.0053 / 0.0051; Qwen3.8-27B 0, 0.0042 /
0.0042, 0.0039 / 0.0036 / 0.0036. Within 1-2 standard errors of the runs above and of the runs without the fork's
changes, no nan.

After the rebase onto 6f5774124 (`lunar-kld-rebase.ps1`, 4afebe3c1; the same runs plus a q8_0 cache, the decode
without the mask skip, `GGML_VK_XE_FA_NO_MASK_SKIP=1`, and `-ub 16` with a q8_0 cache against
`GGML_VK_XE_FA_DECODE_MAX_N=8`). Mean KLD:

| model | CPU `-ub 256` / q8_0 | prefill fork / off | decode fork / off / no MMVQ | q8_0 `-ub 1` | q8_0 `-ub 16` fork / max n 8 |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 0.0114 / 0.0114 | 0.0126 / 0.0126 | 0.0121 / 0.0120 / 0.0116 | 0.0125 | 0.0112 / 0.0114 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.0072 / 0.0082 | 0.0065 / same | 0.0069 / 0.0066 / 0.0068 | 0.0073 | 0.0066 / 0.0066 |
| gpt-oss-20b UD-Q4_K_XL | 0 / 0.0077 | 0.0069 / same | 0.0046 / 0.0066 / 0.0066 | 0.0072 | 0.0090 / 0.0075 |
| Qwen3.8-27B UD-Q3_K_XL | 0 / 0.0036 | 0.0048 / 0.0049 | 0.0046 / 0.0043 / 0.0043 | 0.0045 | 0.0042 / 0.0042 |

Within 1-2 standard errors (gpt-oss `-ub 16` +-0.0013), no nan. The runs without the mask skip are bit-identical to
the fork's: a skipped chunk adds exactly zero.

Release check at 84904db88 (`kld-release.ps1`; since igpu-b13899-075a068 the MoE epilogue in the `mul_mm.comp` store).
Base from the CPU (f16 cache, `-ub 512`), prefill 20 chunks, decode `-ub 1` 6 chunks; prefill off:
`GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1 GGML_VK_GDN_TB=1 GGML_VK_GDN_COPY_V=-1 GGML_VK_NO_MOE_W_FUSE=1`, decode off as
above. test-backend-ops MUL_MAT 3964/3964, MUL_MAT_ID 1753/1753, MUL_MAT_ID_FUSION 46/46, ADD_ID 73/73,
FLASH_ATTN_EXT 6467/6467. Mean KLD:

| model | CPU `-ub 256` / q8_0 | `-ub 512` fork / off | `-ub 2048` fork / off | q8_0 `-ub 512` fork | decode fork / off |
|---|---|---|---|---|---|
| gpt-oss-20b UD-Q4_K_XL | 0 / - | 0.0065 / same | same / same | | 0.0092 / 0.0068 (**) |
| Qwen3.6-35B-A3B UD-IQ3_S | 0.0106 / 0.0101 | 0.0117 / 0.0118 | same / same | 0.0114 | 0.0107 / 0.0106 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.0068 / 0.0076 | 0.0060 / same | same / same | 0.0067 | 0.0060 / 0.0062 |
| Qwen4-35B-A3B UD-IQ4_NL | 0.0242 / 0.0222 | 0.0265 / same | 0.0273 / 0.0266 | 0.0275 | 0.0268 / 0.0270 |
| Qwen3.8-27B UD-Q3_K_XL | 0 / 0.0035 | 0.0042 / 0.0042 | same / same | 0.0043 | 0.0038 / 0.0034 |

Within 1-2 standard errors, no nan. The MoE epilogue rounds as the unfused ops, so gpt-oss, Qwen3-Coder and Qwen4 at
`-ub 512` are identical with it on and off. (**) gpt-oss decode +-0.0024 over 6 chunks; over 20 chunks
(`lunar-oss-dec.ps1`) fork 0.006486 +/- 0.000754, off 0.006710 +/- 0.000485, same top 96.57% both.
