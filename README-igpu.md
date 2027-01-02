# llama.cpp for integrated GPUs (Vulkan)

> [!NOTE]
> **Upstreaming welcome.** Feel free to take anything here and submit it to
> [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). No need to ask me.
>
> All of this code was written with an AI assistant (Claude); I chose the
> targets, measured everything on real hardware, and decided what to keep.
> That is why it lives in a fork. Before you open a PR, please read upstream's
> [AGENTS.md](https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md):
> you need to understand and be able to defend the change yourself, write the
> PR text yourself, and disclose the AI involvement.
>
> A link back is appreciated but not required.

A fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for **integrated GPUs**:
Intel Meteor Lake (Arc Xe-LPG, no matrix cores) for prefill and Lunar Lake (Arc 140V, Xe2) for token generation,
with a focus on **low-bit quants (Q2-Q4, IQ\*)** that people actually run on laptops: MoE models at 2-4 bits per weight.

Everything here is in the Vulkan backend. Other backends are untouched.

## What is different from upstream

| Area | Change | Status |
|---|---|---|
| Prefill, IQ2_S | integer dot (q8_1) MMQ shaders for mul_mat and mul_mat_id. Upstream since #34096; the fork uses that code since the rebase onto b13725 | upstream |
| Prefill, IQ4_NL | integer dot MMQ shaders (upstream only had them on coopmat GPUs). Upstream since #31764; the fork uses that code since the rebase onto 6f5774124 | upstream |
| Prefill, IQ2_XXS / IQ2_XS / IQ3_XXS | integer dot MMQ shaders. IQ2_XXS / IQ2_XS upstream since #34096 (the fork uses that code since the rebase onto b13725); IQ3_XXS is the fork's, on upstream's helpers | IQ3_XXS measured (Qwen3.6 UD-IQ2_XXS) |
| Prefill, MoE (`mul_mat_id` integer dot MMQ) | a tile covers up to BN rows of one expert; columns past the rows the expert has are no longer loaded or multiplied. With 128-256 experts most of a 64-column tile is empty at pp512 | measured on Meteor Lake |
| Prefill with a quantized KV cache (e.g. `-ctk q8_0 -ctv q8_0`), Xe2 | upstream converts the cache to f16 before flash attention, but then still checked the original type for the Intel flash attention kernels (`xe_fa`) and fell back to the generic scalar shader, 10x slower. The converted cache now uses the Intel kernels. `GGML_VK_XE_FA_NO_DEQUANT=1` restores the old behavior | measured on Lunar Lake |
| Token generation with a q8_0 KV cache, Xe2 | the Intel flash attention decode kernels read q8_0 K/V directly (dequantized on load) instead of falling back to the generic shader. Upstream since #30641 (also q4_0); the fork uses that code since the rebase onto 6f5774124 and `GGML_VK_XE_FA_NO_Q8_DECODE` is gone. Upstream's kernel is 1.25-1.46x slower per call than the fork's at 2-16 tokens at depth 16384 (pp2-pp16 2-6% slower, tg unchanged; see lunar-lake.md) | upstream; measured on Lunar Lake |
| Flash attention at 9-32 tokens (MTP drafts, small ubatches), Xe2 | the Intel decode kernels run up to 32 tokens with a q8_0 cache (16 at head size 128) and the f16 copy for the prefill kernel starts there; before, 9-63 tokens ran the generic shader (6-19x slower per call). f16 K/V: up to 16 tokens at head size 256 with 8+ query heads per KV head (Qwen3.6). `GGML_VK_XE_FA_DECODE_MAX_N` sets the limit | measured on Lunar Lake |
| Token generation with flash attention and an SWA mask, Xe2 | the Intel flash attention decode kernels skip KV chunks whose mask is -inf for every query row (SWA cells outside the window): phase 1 does not load K and writes P = 0, phase 2 does not load V or multiply for a block of such chunks (Gemma-4 31B tg64 at depth 12288 +9%). `GGML_VK_XE_FA_NO_MASK_SKIP=1` turns it off | measured on Lunar Lake |
| Token generation with flash attention, Xe2, head size >= 256 | phase 2 of the Intel flash attention decode kernels (PV) uses blocks of 128 cells and 32 output columns per workgroup instead of 256 and 16 when pv_ratio <= 16 and the head size is a multiple of 32 (tg64 at depth 12288: Gemma-4 31B +4%, Qwen3.8-27B +2%, Gemma-4 26B-A4B +1.6%, Qwen3.6-35B-A3B -0.8%; depth 0 unchanged). `GGML_VK_XE2_FA_PH2_OLD_SHAPE=1` restores the old shape | measured on Lunar Lake |
| Prefill with flash attention, Xe2, head size 256 / 512 | the Intel flash attention prefill kernel computed QK^T on 2 (head size 512) or 4 (256) of 16 subgroups; QK is now split along the head dimension in slices of 128 over 8 subgroups, the partial scores are added in shared memory (32 KV cells per iteration for head size 256, 16 for 512). pp1024 at depth 12288: Gemma-4 26B-A4B +12%, Gemma-4 31B +7%, Qwen3.8-27B +4%, Qwen3.6-35B-A3B unchanged; depth 0 unchanged. `GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1` restores the old kernel | measured on Lunar Lake |
| Prefill with flash attention, Xe-LPG iGPU | the generic flash attention shader uses other tiles per head size and shader: head size 256, integer dot version (quantized K, e.g. `-ctk q8_0`): 16 query rows and 256 threads instead of 8 and 128; head size 256, f16: 4 rows and d split 4; head size 512 (Gemma-4 global layers): 256 threads, and 4 rows for f16. `GGML_VK_XE1_FA_DEFAULT_TILE=1` restores the old shapes | measured on Meteor Lake |
| Token generation with flash attention, Xe-LPG iGPU | the generic flash attention shader uses 256 threads per workgroup instead of 128 when it runs one token (also with GQA rows); head size 512 uses 512 threads and half the KV splits, and with 8 GQA rows row split 8 instead of 4 (row split 4 spilled registers). `GGML_VK_XE1_FA_DECODE_WG128=1` restores 128, `GGML_VK_XE1_FA_DECODE_RS4=1` row split 4 | measured on Meteor Lake |
| Token generation with flash attention and a quantized K cache, Xe-LPG iGPU | head size 64 (gpt-oss: 8 query heads per KV head, tile of 4 rows) ran without GQA; a workgroup now takes 4 query heads of one KV head (GQA fold). f16 keeps GQA off (slower). `GGML_VK_XE1_FA_NO_GQA_FOLD=1` turns it off | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, dense Q8_0 | the integer dot shader (`mul_mmq.comp`) sums all rows of the register tile word by word (independent DP4a chains side by side), then does each row's scale math (`MMQ_IL`); same sums, same order | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, dense Q8_0, Q5_0, Q4_K, Q5_K and Q6_K | the weights are converted to int8 + f32 scales in groups of 16 rows (Q5_0 exactly, values -16..15; Q4_K / Q5_K exactly, with their mins; Q6_K exactly, with an int8 scale per 16 values), then a register matmul without shared memory (one lane per output row, activations spread with subgroup broadcasts, `mul_mmq_reg_q8_0.comp`) replaces MMQ: Q8_0 2.1-2.3 -> 4.4-6.6 TOPS, Q4_K 3.0-3.3 -> 4.6-6.5, Q5_K matmuls 3.4-4.8x faster, Q6_K 1.2-1.9 -> 3.7-6.1 TOPS, Q5_0 (gpt-oss) matmuls 2.0-2.3x faster. `GGML_VK_MMQ_REG=0` turns it off | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, dense integer dot matmul at large batches | each tile of A (weights) does 8 tiles of B one after another (`MMQ_SWZ`, `GGML_VK_MMQ_SWZ`), so the weights stay in cache at `-ub 2048` | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, MoE K-quants and IQ1-IQ3 | the MoE integer dot matmul (MUL_MAT_ID) of these types runs with subgroup size 8 instead of 16, like the other MoE types; at 16 it spilled registers | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, MoE Q2_K and Q3_K | a register matmul for MUL_MAT_ID (`mul_mmq_reg_id.comp`): tiles of 8 rows of one expert per subgroup, the Q2_K / Q3_K weights read in place (Q2_K with the scales multiplied into the 2-bit values), activations spread with subgroup broadcasts; Q2_K 1.7-2.1 -> 4.0-4.5 TOPS, Q3_K 1.4-1.9 -> 1.6-2.0. `GGML_VK_MMQID_REG=0` turns it off | measured on Meteor Lake |
| Prefill flash attention, Xe-LPG iGPU, head size 64, 128, 256 and 512 with f16 K/V (a q8_0 cache through an f16 copy) | new kernel `flash_attn_lpg.comp` from 1 token (2 with 2 query heads per KV head; a q8_0 cache read directly below 32 tokens, through an f16 copy from there) (mask, sinks, no softcap / ALiBi, up to 16 query heads per KV head; 6 uses 12 of 16 lanes): lane = query, K / V read by the lanes and handed out with subgroupBroadcast, only Q, P and the row max / sum in shared memory, so several workgroups fit on an Xe-core. Qwen3-Coder-30B-A3B FLASH_ATTN_EXT at pp2048 -ub 2048 2.06 -> 0.90 s (1.6 -> 3.7 TFLOPS as counted, about half real); head size 256 with 16 subgroups: Qwen3.6 0.42 -> 0.18 s, Gemma-4 sliding window layers 1.34 -> 0.49 s; head size 512 with 32 subgroups and blocks of 128 keys: Gemma-4 global layers 0.68 -> 0.19 s; head size 64 with sinks (gpt-oss, the sink added to the row sum, or by the split-K reduce): at depth 16384 FLASH_ATTN_EXT 248 -> 108 ms per call at 512 tokens, 1.50 -> 1.08 ms at 1 token, pp512 1.73-1.91x, tg32 1.11-1.39x. A q8_0 K and V cache (both q8_0, 64 tokens or more) is converted per layer into a reused f16 scratch (upstream's `use_dequant_kv`, which was off on Xe1) and runs the same kernel. With few tokens the keys are split over workgroups (`GGML_VK_LPG_FA_SPLIT_WG`, aiming at 128) and upstream's split-K reduce combines them: at depth 16384 tg and MTP verify steps of 2-8 tokens 1.4-5x per call. `GGML_VK_LPG_FA=0` turns it off | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, MoE IQ2_S, IQ3_S and MXFP4 from 48 rows per expert | the weights of a few experts at a time (`GGML_VK_MMQID_W8_MB`, 256 MB) are converted to int8 with a scale per 32 values (1.125 bytes per weight, exact; MXFP4 as 2 * E2M1 with an f32 scale), then the MoE register matmul runs on them; matmul 3.2-4.5 TOPS instead of MMQ 0.8-1.8, the conversion 7-15 ms per op at 51-66 GB/s. The conversion costs per weight and the matmul saves per row, so it runs from 48 mean rows per expert (tokens * used / experts: Qwen3.6 1536 tokens, Gemma-4 768, gpt-oss 384). `GGML_VK_MMQID_W8=0` turns it off, `GGML_VK_MMQID_W8_MIN_ROWS` sets the threshold | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, MoE Q2_K and Q3_K | the MoE integer dot matmul loads 2 K blocks per shared memory step (`MMQID_BK_STEP`, `GGML_VK_MMQID_BK`); Q2_K spill 864 -> 384 bytes | measured on Meteor Lake |
| Prefill without flash attention, Xe-LPG iGPU, buffers allocated after the weights | on Meteor Lake a buffer allocated after 11-15 GB of other allocations is slow for latency-bound kernels: SOFT_MAX of the KQ matrix took 0.6-0.9 us per row instead of 0.15-0.26 (4x). `GGML_VK_EARLY_POOL_MB=<n>` allocates n MB at device init, before the weights, and places the buffers allocated once weights exist (compute buffer, KV cache, prealloc) in it; buffers that do not fit are allocated as before. Off by default (the pool always takes its RAM); the log at exit shows the peak use. Lunar Lake: no consistent gain | measured on Meteor Lake and Lunar Lake |
| gpt-oss on GPUs with f16 cooperative matrix accumulators (Lunar Lake / Xe2) | the MoE down projection of the last layers sums past the f16 limit (65504) in the XMX matmul, which accumulates in f16 for quantized weights: inf, then nan (perplexity nan from the third 512-token chunk with `-fa 0` and `-fa 1`, also in upstream's code path). The model now asks for f32 accumulation (precision policy) for `ffn_down_exps` of gpt-oss only; Lunar Lake perplexity 16.05, pp512 / pp2048 within the noise. `LLAMA_GPT_OSS_DOWN_F16ACC=1` restores the old behavior | measured on Lunar Lake; Meteor Lake unchanged |
| Prefill, IQ1_S / IQ1_M | integer dot MMQ shaders (`8 * (grid + delta)` is an exact int8); UD-IQ2_XXS quants also contain many IQ1_S tensors. Upstream since #34096; the fork uses that code since the rebase onto b13725 | upstream |
| Qwen3.5/3.6 (Gated DeltaNet) | `gated_delta_net` variant that shares each token's k/q between 16 subgroups via shared memory (Intel only) | measured |
| Qwen3.5/3.6 prefill, Xe2 | that variant loads k/q/g/beta of 8 tokens per shared memory block, so the workgroup waits once per 8 tokens instead of every token; calls with more than 1024 tokens keep 1 token per block (slower with 8). `GGML_VK_GDN_TB=N` sets the block size | measured on Lunar Lake |
| Qwen3.5/3.6 prefill, Xe2, more than 512 tokens per call | v of the delta net is a strided view (32-40 KB per token); the Intel variant now reads it from a contiguous copy (`GGML_VK_GDN_COPY_V`) | measured on Lunar Lake |
| Token generation, IQ2_S / IQ3_S / IQ4_NL | integer dot mat-vec (MMVQ) shaders, incl. MoE (`mul_mat_vec_id`) | measured on Lunar Lake |
| Token generation, IQ2_XXS / IQ2_XS / IQ3_XXS | integer dot mat-vec (MMVQ) shaders, incl. MoE; grid from the storage buffer like IQ2_S / IQ3_S | measured on Lunar Lake |
| Token generation, Xe2 + Windows driver | MMVQ for every type that has it (upstream: Q2_K/Q3_K/Q6_K only), tuned rows per workgroup (Q6_K: 4); dense Q3_K with one subgroup and 2 rows instead of the large workgroup (Gemma-4 31B tg +2.7%), dense IQ3_S / IQ3_XXS 4 rows instead of 8 (Qwen3.8-27B tg +2.1%); IQ3_S MoE 4 rows instead of 16 (Gemma-4 26B-A4B tg +3%, Qwen4-35B-A3B UD-IQ3_S +1.5%) | measured on Lunar Lake |
| Token generation, IQ2_S / IQ3_S | MMVQ reads the grid tables from a small storage buffer instead of copying them into shared memory in every workgroup (token generation launches many small workgroups); `GGML_VK_MMVQ_IQ_SHMEM=1` selects the shared memory copy, kept bit-packed (IQ2_S 8 KiB -> 2 KiB, IQ3_S 2 KiB -> 1 KiB) | measured on Lunar Lake |
| Token generation, Qwen3.5/3.6 and other delta-net models | when a ubatch reads its single recurrent state from the cell it writes back to (one sequence), use a view of that cell instead of gathering a copy with `GET_ROWS` (graph change, all backends) | measured on Lunar Lake |
| Token generation, Xe-LPG iGPU + Windows driver | MMVQ per type: Q2_K, Q3_K, Q4_K, Q5_K, IQ2_XXS, IQ2_S, IQ4_XS, IQ3_S for k < 2048, MXFP4 MoE, dense Q8_0 and dense Q6_K (4 rows) with the large workgroup, dense Q2_0 (Ternary Bonsai 2.5 27B tg128 6.03 -> 7.31 t/s); fp16 for the rest (upstream: fp16 for every type) | measured on Meteor Lake |
| Token generation, Xe-LPG and Xe2, MXFP4 MoE (gpt-oss) | the mat-vec reads one 17-byte block per lane as 5 aligned words (shifted) instead of single bytes, and decodes the E2M1 codes with integer arithmetic instead of a shared-memory table; 48 -> 59 GB/s, gpt-oss-20b tg128 +21%. Also on Xe2: tg128 +15%. `GGML_VK_MXFP4_MMVQ_WORD=0` turns it off | measured on Meteor Lake and Lunar Lake |
| Prefill, Xe2 (f16 XMX matmul), IQ3_S / IQ3_XXS | upstream #34104 dequantizes 8 values per load (`LOAD_VEC_A=8`); the fork builds these two types with 4 again. Gemma-4 26B-A4B IQ3_S MoE gate_up per call 8,679 -> 7,305 us (b1bb8a5f0: 7,394), pp512 +1.3%, Qwen3.6 UD-IQ3_S and UD-IQ2_XXS +1.2-1.3%. Meteor Lake runs MMQ for them | measured on Lunar Lake |
| Token generation, MoE models, Intel | upstream fuses the MoE down projection with the expert sum (MOE_DOWN_SUM, #33745), a kernel without integer dot; where MMVQ would run the down projection the fusion is skipped (Meteor Lake tg128, plain port -> skipped: Qwen3-Coder-30B-A3B 8.8 -> 31.9, gpt-oss-20b 19.7 -> 27.2 t/s, two sessions). `GGML_VK_MOE_FUSE_MMVQ=1` keeps the fusion | measured on Meteor Lake |
| Prefill, MoE, Xe2 (f16 XMX matmul) | the MUL with the router weights after the MoE down projection runs in the store of the MUL_MAT_ID matmul (`mul_mm.comp`; upstream fuses it only into the mat-vec path), also with Gemma-4's per-expert scale, which then needs no separate pass; same result to the bit. GPU time per graph Gemma-4 26B-A4B pp512 / pp1024 -8% / -10%, Qwen3.6-35B-A3B -7% / -4%, Qwen3-Coder-30B-A3B -5% / -2%; gpt-oss's expert biases (ADD_ID after gate, up and down) are added in the same store, gpt-oss-20b pp512 / pp1024 / pp2048 -3% / -7% / -8%. `GGML_VK_NO_MOE_W_FUSE=1` turns it off | measured on Lunar Lake |
| Prefill, MoE, Xe-LPG (MMQ, register / int8 kernels) | the same epilogue (router weights, per-expert scale, ADD_ID biases) in the MUL_MAT_ID store of `mul_mmq.comp` and `mul_mmq_reg_id.comp`. GPU time per graph Gemma-4 26B-A4B pp512 -6%, Qwen3-Coder pp512 / pp2048 -6% / -4%, Qwen3.6 pp512 / pp2048 -1% / -5%, gpt-oss-20b -5% / -6% | measured on Meteor Lake |
| Token generation, MMVQ | optional lane split: several rows per subgroup, a few lanes per row (`GGML_VK_MMVQ_LANES`); on by default only for IQ3_S MoE on Xe2 (8 lanes per row) | measured on Lunar Lake |
| Qwen4 (QSA sparse attention) prefill, one sequence | since the rebase onto b13725 a prompt attended through row lists of the picked cells, one list per 8 tokens sized for 8 selections: mostly padding, which the Vulkan flash attention reads anyway (Lunar Lake pp512 at depth 8192 fell from about 410 to 270 t/s). Prompts now take the n_kv-wide mask of the builds up to b13418; decode and MTP drafts keep the lists (faster there at depth 32768). pp512 at depth 8192 / 32768: Lunar Lake 1.55x / 1.34x, Meteor Lake 1.43x / 1.21x; tg within the noise. `LLAMA_QSA_PROMPT_ROWS=1` keeps the lists for prompts (graph change, all backends) | measured on Meteor Lake and Lunar Lake |
| Meteor Lake, flash attention over K/V row lists (Qwen4 QSA) | `flash_attn_lpg.comp` reads the cache cell of each key from the row list (head size 128 / 256, f16 or q8_0 in place) instead of the generic kernel, and skips blocks of 64 keys that no query of a workgroup sees (the mask path too). Per call at the Qwen4 prompt shape 2.7-3.5x (q8_0), 4.7-5.4x (f16); pp512 at depth 32768: mask 126 -> 146-150, lists 168-177 t/s. `LLAMA_QSA_PROMPT_ROWS=<n>` takes the lists for prompts from n cache cells; recommended on Meteor Lake: 16384. `GGML_VK_LPG_FA_ROWS=0` keeps the generic kernel | measured on Meteor Lake |

Upstream already has integer dot MMQ for Q2_K..Q6_K, Q4_0/Q4_1/Q5_x/Q8_0, IQ1_S/IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S, IQ3_S, IQ4_XS and MXFP4.

## Measured results

![Meteor Lake: upstream vs this fork](docs/igpu/igpu-meteor-lake.png)

![Lunar Lake: upstream vs this fork](docs/igpu/igpu-lunar-lake.png)

The charts are drawn from the tables below by `docs/igpu/make_charts.py`; each chart compares numbers from one session.

Measuring on the Meteor Lake laptop: run-to-run noise is 5-10%, and the machine state can move the absolute numbers by
25-30%. Seen so far: the package power stuck near 40 W on AC until something switched the limit up, and thermal
throttling (HWiNFO) with the room heated, gone with the heating off (about 20 C lower). Compare settings in
alternating rounds within one session, and judge by the median of the rounds (or of the perf logger GPU time per graph),
not by llama-bench's mean, which one or two slow runs move; treat absolute numbers from different sessions with care.
The power and thermal state moves the numbers a lot on Meteor Lake and now and then on Lunar Lake: with Dell
Optimizer "Ultra Performance", thermal throttling made Gemma-4 31B pp1024 at depth 12288 range 95-123 t/s within one
session on Lunar Lake. The scripts write the Windows power plan and the AC state into `summary.md`, but the Dell
Optimizer mode is not visible there (WMI and the registry show "Balanced" while Ultra Performance is on).

### Meteor Lake: upstream vs this fork

`vs-upstream.ps1` ([docs/igpu](docs/igpu/vs-upstream.ps1)), 2026-12-27: Core Ultra 5 135H, driver 32.0.101.9150,
Windows power mode "best performance", on AC. Upstream's latest (b13725, 3bc92c891) vs this fork b1bb8a5f0 (on
upstream d6d4bb970), `llama-bench` defaults, 3 alternating rounds (2 at depth 16384), median t/s:

| model | pp512 upstream | pp512 fork | tg128 upstream | tg128 fork |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 139.2 | 361.0 (2.59x) | 21.2 | 22.4 (1.06x) |
| Qwen3.6-35B-A3B UD-IQ3_S | 127.9 | 337.8 (2.64x) | 17.6 | 19.6 (1.11x) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 35.0 | 478.8 (13.7x) | 7.8 | 31.4 (4.03x) |
| Gemma-4 26B-A4B UD-IQ4_NL | 112.2 | 367.2 (3.27x) | 14.5 | 15.7 (1.08x) |
| gpt-oss-20b UD-Q4_K_XL | 294.5 | 363.3 (1.23x) | 17.1 | 26.1 (1.53x) |

At depth 16384 with `-fa 1 -ctk q8_0 -ctv q8_0` (pp512 / tg32): Qwen3.6 UD-IQ3_S 40.9 -> 215.7 (5.27x) / 12.8 -> 16.2
(1.27x), Gemma-4 33.8 -> 190.4 (5.63x) / 9.2 -> 12.8 (1.39x), gpt-oss 100.4 -> 195.5 (1.95x) / 10.4 -> 17.8 (1.71x).

Upstream has no settings for Xe-LPG: its MoE integer dot matmul runs at subgroup size 16 and spills registers (the
fork uses 8), its MoE Q2_K / Q3_K prefill stays at about 35 t/s, and it uses the fp16 mat-vec for every type. Its
IQ2 prefill went 74.9 -> 139.2 since 2026-12-19 (upstream ee46715) with its own IQ1/IQ2 integer dot MMQ (#34096);
its Qwen3-Coder tg128 went 19.2 -> 7.8. The fork's results were checked against CPU logits (meteor-lake.md). The
older comparisons (2026-12-16 and 2026-12-19, pp2048 with `-ub 2048`) are in the git history of this file.

### Lunar Lake: upstream vs this fork

`vs-upstream.ps1`, 2026-12-27: Core Ultra 7 268V (Arc 140V), driver 32.0.101.9150, Windows power mode "best
performance", on AC. Upstream's latest (b13725, 3bc92c891) vs this fork b1bb8a5f0 (on upstream d6d4bb970),
`llama-bench` defaults, 3 alternating rounds (2 at depth 16384), median t/s:

| model | pp512 upstream | pp512 fork | tg128 upstream | tg128 fork |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 656.2 | 660.7 (1.01x) | 31.8 | 35.3 (1.11x) |
| Qwen3.6-35B-A3B UD-IQ3_S | 642.5 | 662.7 (1.03x) | 29.0 | 32.0 (1.10x) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 856.6 | 851.7 (0.99x) | 41.4 | 46.6 (1.13x) |
| Gemma-4 26B-A4B UD-IQ4_NL | 787.8 | 823.8 (1.05x) | 22.1 | 25.2 (1.14x) |
| gpt-oss-20b UD-Q4_K_XL | 986.5 | 972.1 (0.99x) | 30.5 | 38.0 (1.25x) |

At depth 16384 with `-fa 1 -ctk q8_0 -ctv q8_0` (pp512 / tg32): Qwen3.6 UD-IQ3_S 459.6 -> 466.4 (1.01x) / 26.0 -> 27.0
(1.04x), Gemma-4 421.7 -> 477.3 (1.13x) / 18.2 -> 20.6 (1.13x), gpt-oss 652.5 -> 612.8 (0.94x) / 25.1 -> 30.0 (1.20x).

Token generation is 10-25% faster than upstream's latest: the fork's Xe2 changes make that difference (with them off
by their knobs tg128 was 0.96-1.03x of upstream d5805a3, lunar-lake.md). Prefill at depth 0 is the same as upstream
(the same XMX matmuls; upstream's new Xe2 int8 coopmat matmuls, #35560, do not change that). At depth 16384 the fork's
QK split keeps Gemma-4 13% ahead; for gpt-oss (head size 64) upstream is 6% ahead, also in the 2026-12-24 run, which
the next rebase looks into. Note: the older tables in [lunar-lake.md](docs/igpu/lunar-lake.md) that name "UD-IQ3_S"
were measured with a file that was actually UD-IQ3_XXS.


## Latest results (December 2026)

The charts and tables above are from 2026-12-27 (b1bb8a5f0 against upstream b13725) and include every row below.

Since then the fork itself is on upstream b13725 (3bc92c891). Against b1bb8a5f0, alternating rounds on the same day:

| GPU | pp512 | tg128 | pp2048 `-ub 2048` | depth 16384, q8_0 cache | load |
|---|---|---|---|---|---|
| Meteor Lake | 0.98-1.08x | 0.99-1.08x | 1.03-1.07x | 0.98-1.04x | 0.98-1.14x |
| Lunar Lake | 0.99-1.01x (Gemma-4 0.97x), gpt-oss 1.12x (noise) | 1.01-1.08x | 1.01-1.12x | 1.00-1.03x | 1.03-1.16x |

Five models each; the slower Meteor Lake gpt-oss rows (pp512 0.96x, tg32 at depth 16384 0.92x) were 1.00x and 1.02x
in 4 more rounds. Lunar Lake Gemma-4 26B-A4B pp512 was 4% slower: its IQ3_S MoE gate_up matmul took 17% longer from upstream #34104
(IQ3_S / IQ3_XXS dequant with `LOAD_VEC_A=8`). The fork builds them with 4 again, which brings that matmul back to the
old time; with `-r 10` the GPU time per pp512 graph is the same as b1bb8a5f0 again (655.5 ms, upstream's 8: 688.3 ms; lunar-lake.md). KLD against CPU logits on both GPUs within 1-2 standard errors of the runs without the fork's paths
(meteor-lake.md, lunar-lake.md).

Since the release igpu-b13899-075a068, Lunar Lake: the router-weight MUL runs in the MoE matmul store (lunar-lake.md),
perf logger GPU ms per graph, alternating: Gemma-4 26B-A4B UD-IQ4_NL pp512 618.0 -> 568.1 (0.919x), pp1024 1,142.9 ->
1,025.6 (0.897x); Qwen3.6-35B-A3B UD-IQ3_S 0.927x, 0.960x; Qwen3-Coder-30B-A3B 0.950x, 0.977x. With the ADD_ID biases in the same store,
gpt-oss-20b UD-Q4_K_XL pp512 / pp1024 / pp2048 0.972x / 0.931x / 0.917x. Same result to the bit for all four.
Meteor Lake, the same epilogue in the MMQ and register / int8 stores: Gemma-4 pp512 1,410.3 -> 1,330.8 ms (0.944x);
gpt-oss-20b pp512 / pp2048 0.947x / 0.938x, Qwen3-Coder 0.936x / 0.958x, Qwen3.6 pp2048 0.955x; KLD 0 on all four.
Meteor Lake, dense Q5_0 on the register matmul: gpt-oss-20b pp512 / pp2048 GPU ms per graph 1,387.9 -> 1,313.6 (0.946x) /
4,000.7 -> 3,735.3 (0.934x), its Q5_0 matmuls 2.0-2.3x faster; KLD against CPU logits 0.005700 (MMQ 0.005490).
Meteor Lake, dense Q2_0 with MMVQ: Ternary Bonsai 2.5 27B tg128 6.03 -> 7.31 t/s (1.21x), KLD at `-ub 1` 0.000132
(fp16 mat-vec 0.000069).
Qwen4-35B-A3B UD-IQ4_NL prompts with the n_kv-wide mask instead of the row lists (the b13725 rebase had made them
slower; `qwen4-qsa-mask.ps1`, 2 rounds, -b 2048 -ub 512): pp512 at depth 0 / 8192 / 32768 Lunar Lake 512 / 272 / 205 ->
528 / 422 / 274 t/s, Meteor Lake 305 / 156 / 115 -> 295 / 223 / 139; tg64 within the noise.
Meteor Lake, Qwen4 row lists on the Xe-LPG kernel with `LLAMA_QSA_PROMPT_ROWS=16384` (`mtl-qsa-rows-min.ps1`, 2 rounds,
noisy): pp512 at depth 8192 / 16384 / 32768 222 / 163 / 177 t/s against the mask 213 / 173 / 146 of the same build
(the igpu before: about 214 / - / 126); tg64 at depth 32768 11.8-12.4 against 12.4 with the generic kernel.

Changes since 2026-12-04:

| GPU | Change | Result |
|---|---|---|
| Meteor Lake | MoE integer dot matmul for K-quants and IQ1-IQ3 at subgroup size 8 (was 16, spilled 4.5-5.7 KB of registers) | pp512 Qwen3-Coder-30B-A3B UD-Q2_K_XL 71.6 -> 211.9 (2.96x), Gemma-4 26B-A4B UD-IQ4_NL 153.7 -> 206.2 (1.34x), Qwen4-35B-A3B UD-IQ4_NL 140.7 -> 182.1 (1.29x), Qwen3.6-35B-A3B UD-IQ3_S 175.3 -> 203.1 (1.16x) |
| Meteor Lake | dense Q8_0 integer dot matmul with interleaved DP4a chains (was spilling 2880 bytes) | pp512 Gemma-4 26B-A4B 152.3 -> 182.2 (+19.7%) |
| Meteor Lake | dense integer dot matmul does 8 tiles of B per tile of A | Gemma-4 26B-A4B pp2048 (`-ub 2048`, `-fa 0`) 219.5 -> 243.1 (+10.8%); pp512 unchanged |
| Meteor Lake | MoE Q2_K / Q3_K with 2 K blocks per shared memory step | Qwen3-Coder-30B-A3B UD-Q2_K_XL pp512 272.7 -> 293.9 (+7.8%), pp2048 (`-ub 2048`) 209.6 -> 216.4 |
| Meteor Lake | dense Q5_0 with the register matmul (converted to int8, values -16..15, the Q8_0 kernel) instead of MMQ | gpt-oss-20b UD-Q4_K_XL (`-ub` = p) perf logger GPU ms per graph pp512 1,387.9 -> 1,313.6 (0.946x), pp2048 4,000.7 -> 3,735.3 (0.934x); Q5_0 matmuls per graph 127.0 -> 62.8 ms, 456.9 -> 194.9 ms |
| Meteor Lake | dense Q8_0 with the register matmul (weights converted to int8 rows first) instead of MMQ | Gemma-4 26B-A4B (`-ub` = p) pp512 265.3 -> 331.7 (+25%), pp1024 267.6 -> 349.0 (+30%), pp2048 236.7 -> 297.3 (+26%); tg128 unchanged |
| Meteor Lake | dense Q6_K with the register matmul (int8 values -32..31, the integer sum of each 16-value half scaled in float) instead of MMQ | Qwen3.6-35B-A3B UD-IQ3_S (dense q6_K 35-37% of the prefill): pp512 285.8 -> 340.7 (+19%), pp2048 `-ub 2048` 326.7 -> 432.9 (+33%), `-fa 1`, early pool on; Qwen3.6 UD-IQ2_XXS and Qwen3-Coder within the noise |
| Meteor Lake | dense Q5_K with the register matmul (Q4_K converter plus the fifth bit) instead of MMQ | Qwen3-Coder-30B-A3B UD-Q2_K_XL pp1024 per op: q5_K matmuls 79 -> 22 ms per graph; t/s within the noise (few q5_K tensors) |
| Meteor Lake | dense Q4_K with the register matmul (converted to int8 with its mins) instead of MMQ | Qwen3-Coder-30B-A3B UD-Q2_K_XL (`-ub` = p) pp512 372.2 -> 400.1 (+7.5%), pp2048 241.9 -> 250.6 (+3.6%) |
| Meteor Lake | MoE Q2_K with the register matmul instead of MMQ | Qwen3-Coder-30B-A3B UD-Q2_K_XL (`-ub` = p) pp512 281.9 -> 354.6 (+26%), pp2048 213.8 -> 238.0 (+11%) |
| Meteor Lake | MoE IQ2_S / IQ3_S converted to int8 in steps of 256 MB, then the register matmul, from 1536 tokens | `-ub` = p, `-fa 1`, early pool on, w8 forced: Qwen3.6-35B-A3B UD-IQ3_S pp2048 402.8 -> 439.9 (+9.2%), Gemma-4 26B-A4B UD-IQ4_NL 330.4 -> 359.9 (+8.9%), Qwen3.6 UD-IQ2_XXS unchanged; pp1024 -3 to +3%, pp512 -5 to -14% (stays on MMQ by default) |
| Meteor Lake | prefill flash attention kernel for head size 128, f16 K/V | Qwen3-Coder-30B-A3B UD-Q2_K_XL, `-fa 1`, early pool on, 3 alternating rounds: pp512 448.2 -> 496.8 (+11%), pp2048 -ub 512 329.5 -> 437.8 (+33%), pp2048 -ub 2048 357.6 -> 468.7 (+31%), pp512 at depth 16384 24.1 -> 90.7 (3.8x); `-fa 1` is now faster than `-fa 0` for this model at every size measured |
| Meteor Lake | prefill flash attention kernel for head size 256, f16 K/V | `-fa 1`, early pool on, 2 alternating rounds (`-ub` = p): Qwen3.6-35B-A3B UD-IQ3_S pp512 unchanged, pp2048 424-448 -> 447-475 (+6%), pp512 at depth 16384 120 -> 213-225 (+80%, now above `-fa 0` 165); Gemma-4 26B-A4B UD-IQ4_NL pp512 328 -> 363-367 (+11%), pp2048 334-362 -> 405-418 (+15-20%), depth 16384 unchanged (head size 512 layers) |
| Meteor Lake | q8_0 KV cache on the prefill flash attention kernel (per-layer f16 copy) | `-fa 1`, early pool on, 3 alternating rounds, q8_0 old -> new (f16 cache): Qwen3-Coder-30B-A3B pp512 404.2 -> 450.0 (462.1), pp2048 -ub 2048 327.3 -> 477.2 (485.3), pp512 at depth 16384 28.4 -> 93.1 (89.9); Qwen3.6-35B-A3B UD-IQ3_S 314.3 -> 346.3 (342.3), 436.7 -> 451.5 (471.5), 136.1 -> 224.6 (226.0); Gemma-4 287.8 -> 325.2 (345.7), 334.8 -> 373.6 (398.3), depth 16384 71.8 -> 73.4 (99.3, head size 512 layers) |
| Meteor Lake | prefill flash attention kernel for head size 512 (Gemma-4 global layers) | Gemma-4 26B-A4B UD-IQ4_NL, `-fa 1`, early pool on, 3 alternating rounds: pp512 379.1 -> 385.5, pp2048 -ub 2048 422.3 -> 481.5 (+14%), pp512 at depth 16384 103.2 -> 231.3 (2.2x, `-fa 0` 178.8); q8_0 cache 315.6 -> 368.4, 378.3 -> 463.0, 80.3 -> 219.2. `-fa 1` is now faster than `-fa 0` for Gemma-4 at every size measured |
| Meteor Lake | MoE MXFP4 converted to int8 for the register matmul; the int8 threshold in mean rows per expert (48) instead of tokens (1536) | gpt-oss-20b UD-Q4_K_XL (`-ub` = p, `-fa 1`, early pool, 5 alternating rounds, int8 forced): pp128 202.1 -> 147.9 (-27%, MMQ by default), pp256 271.2 -> 240.9 (-11%, MMQ by default), pp512 311.4 -> 328.8 (+5.6%), pp1024 376.4 -> 430.6 (+14%), pp2048 365.5 -> 442.3 (+21%). Gemma-4 26B-A4B UD-IQ4_NL pp1024 (64 rows, int8 now on) 398.2 -> 430.0 (+8.0%) |
| Meteor Lake | MXFP4 MoE mat-vec with word loads and table-free decode | gpt-oss-20b UD-Q4_K_XL tg128, 5 alternating rounds, early pool: 21.80 -> 26.41 t/s (+21%); MoE mat-vec 368 -> 300 us per call (48 -> 59 GB/s) |
| Meteor Lake | `flash_attn_lpg` thresholds for few tokens (MTP drafts, small ubatches): f16 from 8 tokens (512: 4) instead of 16, q8_0 from 2-32 instead of 64 | FLASH_ATTN_EXT per call (test-backend-ops perf, model shapes, KV 4096 and 16384, 3 rounds): f16 at 8 tokens 1.4-2.6x; q8_0 at 16-32 tokens 1.4-6.5x (Gemma-4 global hs512 at 32 tokens 86.7 -> 13.5 ms). llama-bench pp8 at depth 16384 (`-ub 8`): Qwen3-Coder 19.04 -> 20.87, Qwen3.6 39.20 -> 42.04 |
| Meteor Lake | `flash_attn_lpg` with a split over the keys, from 1 token; 6 query heads per KV head (Ternary Bonsai / Qwen3.8 27B) | FLASH_ATTN_EXT at KV 16384 per call against the release: tg 1.35-2.0x, 2-8 tokens 1.8-5x, 6 heads at 512 tokens 2.4x. llama-bench at depth 16384 (f16 cache): Qwen3.6 tg 17.10 -> 17.49, pp4 38.0 -> 42.1, pp8 42.8 -> 59.4; Ternary Bonsai 27B tg 5.22 -> 5.47, pp4 (an MTP verify step) 15.6 -> 20.1 (+29%), pp512 25.4 -> 33.5 (+32%) |
| Meteor Lake | `flash_attn_lpg_q8` reads a q8_0 cache directly below 32 tokens (64 with 2 query heads per KV head); the f16 copy only from there | FLASH_ATTN_EXT at KV 16384 per call, q8_0 through the copy / direct: 1-16 tokens 1.3-3.6x (Gemma-4 global layers at 1 token 4,185 -> 1,178 us; f16 1,059). llama-bench at depth 16384, q8_0 cache: Gemma-4 tg 10.77 -> 12.74 (+18%, f16 12.03), Qwen3.6 tg 17.36 -> 17.18 (noise) |
| Meteor Lake | compute buffer, KV cache and prealloc in memory allocated before the weights (`GGML_VK_EARLY_POOL_MB=3072`, opt-in; size it to compute + KV + 512 MB) | pp2048 (`-ub 2048`, `-fa 0`): Qwen3-Coder-30B-A3B 255.6 -> 323.3 (+26%), gpt-oss-20b 239.8 -> 293.0 (+22%), Qwen3.6-35B-A3B 279.6 -> 316.2 (+13%), Gemma-4 26B-A4B 306.7 -> 342.9 (+12%; with `-fa 1` 300.1 -> 338.5); pp512 0 to +6%; tg128 unchanged; perplexity identical |
| Lunar Lake | IQ3_S MoE mat-vec with 4 rows instead of 16 | tg128 Gemma-4 26B-A4B 23.29 -> 24.09, Qwen4-35B-A3B UD-IQ3_S 23.94 -> 24.31 |
| Lunar Lake | dense 27B: keep `-ub 1024` (see Recommended settings) | Qwen3.8-27B pp2048 `-ub 1024` 185, `-ub 2048` 155 t/s |
| Lunar Lake | Gated DeltaNet reads v from a contiguous copy above 512 tokens per call | GATED_DELTA_NET per call at 1024 tokens: Qwen3.8-27B 23.4 -> 15.4 ms (graph -6.6%), Qwen3.6-35B-A3B 10.9 -> 8.9 ms (graph -4.4%); pp1024 Qwen3.6 658.4 -> 689.9 t/s |
| Lunar Lake | MXFP4 MoE mat-vec with the Xe-LPG word loads and table-free decode | gpt-oss-20b UD-Q4_K_XL tg128, 2-3 alternating rounds: 31.54 -> 36.02 and 32.81 -> 37.79 t/s (+14-15%); MoE mat-vec 1.31-1.34x per call |
| Lunar Lake | flash attention decode kernels up to 32 tokens with a q8_0 cache (16 at head size 128; before: generic shader at 9-63 tokens), f16 up to 16 at head size 256 with 8 query heads per KV head | depth 16384, `-ub` = p, q8_0 cache, release -> new: Gemma-4 26B-A4B pp16 24.16 -> 43.38, pp32 39.34 -> 64.28; Qwen3.6-35B-A3B pp16 23.71 -> 35.22, pp32 36.15 -> 48.21 (f16 cache 32.01 / 48.13); KLD unchanged |

Where prefill time goes now: on Meteor Lake the matmuls are 72-92% of the GPU time, at 1.5-2.9 TOPS dense (Q8_0 now
4.4-6.6) against a measured DP4a ceiling of about 10 TOPS in a Vulkan shader. On Lunar Lake every prefill matmul runs the f16 XMX shader
at 9-15 TOPS dense; the upstream int8 XMX shader gives wrong results or is slower there. Details in the pages below.

## Detailed pages

- [Meteor Lake measurements](docs/igpu/meteor-lake.md): prefill (MMQ, IL, MoE subgroup size, DP4a ceiling, per-op
  breakdown), token generation, flash attention per head size, row split and GQA fold, long context prefill
- [Lunar Lake measurements](docs/igpu/lunar-lake.md): prefill (Gated DeltaNet, int8 XMX attempt, per-op breakdown),
  token generation (MMVQ shapes, host time, barriers), ternary Q2_0, dense 27-31B models, flash attention QK split,
  profiles
- [Token generation: memory bandwidth per layer and quant type](docs/igpu/tg-bandwidth.md) (both GPUs)
- [MTP verification and KLD checks](docs/igpu/mtp-kld.md)
- [Knobs for experiments](docs/igpu/knobs.md): environment variables for A/B runs
- [Roadmap and not planned](docs/igpu/roadmap.md)

## Recommended settings on iGPUs

- MoE models: use a larger ubatch than the default 512 for long prompts. More tokens per batch means more tokens
  per expert and better use of each matmul tile. Measured with Qwen3.6-35B-A3B UD-IQ3_S, pp2048 (5095e8b):
  Lunar Lake `-ub 512` 631, `-ub 1024` 711, `-ub 2048` 671 t/s; Meteor Lake 142, 155, 160 t/s.
  So `-b 2048 -ub 1024` on Lunar Lake, `-b 2048 -ub 2048` on Meteor Lake (Gemma-4 26B-A4B: `-ub 2048` measured earlier).
- Dense 27B on Lunar Lake: keep `-ub 1024` or less. Qwen3.8-27B UD-Q3_K_XL pp2048, each run a new process, 4
  alternating rounds (4e87f3b): `-ub 1024` 184.3-186.2, `-ub 2048` 154.0-157.5 t/s. Peak device memory 13.5 GiB at
  `-ub 1024`, 14.9 GiB at `-ub 2048`, of the 16 GB the GPU may use. pp512 / pp1024 / pp4096 at `-ub 1024`: 215.8 /
  209.1 / 201.3 t/s.
- Lunar Lake, models near the 16 GB GPU limit: close other programs that use GPU memory (browser, IDE) before
  benchmarks. With them open, some runs of the 27B had every matmul about 3x slower (3.1-4.4 instead of 9-11 TFLOPS)
  while flash attention and the other ops kept their speed, pp2048 63.7 instead of 158 t/s; with 20 GB RAM free,
  none of 10 runs was slow. Likely the driver moving buffers in and out of the GPU's share (not checked directly).
- Meteor Lake, models of 10 GB or more: set `GGML_VK_EARLY_POOL_MB` to the Vulkan0 compute buffer plus the KV
  buffer(s) that llama.cpp prints at startup (`sched_reserve: Vulkan0 compute buffer size`, `llama_kv_cache: Vulkan0
  KV buffer size`) plus about 512 MB, e.g. `$env:GGML_VK_EARLY_POOL_MB=4096`. The KV buffer depends on the cache
  type: a q8_0 cache is 53% of f16 (Qwen3-Coder-30B-A3B at 32k context about 3.1 GB f16 / 1.7 GB q8_0, Qwen3.6-35B-A3B
  0.66 / 0.35 GB), so the pool can be smaller with q8_0. Buffers allocated after the weights are
  slow for latency-bound kernels on this GPU; with the pool, the compute buffer and KV cache use memory allocated
  before the weights. Biggest gain with `-fa 0` (SOFT_MAX of the KQ matrix): pp2048 `-ub 2048 -fa 0` +12-26% on four
  MoE models (`mtl-early-pool.ps1`); one 4096-token chunk with `-ub 2048 -fa 0` 3-37% less time, `-fa 1` 1-12%,
  16384 tokens `-fa 0` 4-18% (gpt-oss once +12%, one run each; `mtl-pool-size.ps1`). With `-ub 2048` the compute
  buffer alone is 1.5-3.4 GB, so 3 GB is often too small: what does not fit is allocated as before and gains nothing.
  The pool always takes its RAM; at exit the log (`-lv 4` in the llama.cpp tools) prints `early pool: peak X of Y MB
  used, N buffers did not fit`. The flash attention table below was measured without the pool, so `-fa 0` is now
  closer at short context (pp2048 `-ub 2048`: Qwen3-Coder 323 / 368, gpt-oss 293 / 352, Qwen3.6 316 / 314, Gemma-4
  343 / 339 t/s `-fa 0` / `-fa 1`). Not on Lunar Lake: SOFT_MAX is fast there without the pool, and the t/s
  differences were within the noise (see lunar-lake.md).
- Meteor Lake, Qwen4 (QSA): `$env:LLAMA_QSA_PROMPT_ROWS=16384`, so prompts at a depth of 16k or more go through the
  K/V row lists on `flash_attn_lpg` (pp512 at depth 32768 1.15-1.2x against the mask, equal at 16384). Not on Lunar
  Lake: there the lists take a slower kernel and the mask (the default) is faster at every depth.
- Meteor Lake, flash attention: on (`-fa 1`, the default) for every model measured, with an f16 or a q8_0 cache,
  since the prefill kernel `flash_attn_lpg.comp` covers head size 64, 128, 256 and 512 (pp512 at depth 16384, `-fa 1`
  / `-fa 0`: Qwen3.6 213-225 / 165-167 t/s, Gemma-4 231 / 179, gpt-oss 197.5 / 78.5 with tg32 18.3 / 15.5). The tables
  below are from before the new kernel. `mtl-fa-check.ps1`, 21094e517, f16 cache, `-r 1`, median of 3 alternating rounds, t/s
  `-fa 0` / `-fa 1`:

  | model | pp512 | pp512 d8192 | pp2048 `-ub 2048` | pp2048 `-ub 2048` d8192 | tg128 | tg128 d8192 |
  |---|---|---|---|---|---|---|
  | Qwen3.6-35B-A3B UD-IQ3_S | 265.2 / 278.4 | **211.3** / 164.3 | 294.3 / **316.9** | **194.1** / 179.1 | 21.4 / 21.3 | 19.5 / 19.0 |
  | Gemma-4 26B-A4B UD-IQ4_NL | 259.3 / 278.5 | **205.2** / 131.5 | 250.5 / 246.6 | **168.8** / 135.3 | 16.8 / 16.8 | 14.8 / 14.5 |
  | gpt-oss-20b UD-Q4_K_XL | 309.8 / 333.2 | 155.3 / **208.3** | 244.8 / **350.1** | - | 22.4 / 22.5 | **17.7** / 15.9 |

  The generic flash attention shader computes about 0.55-0.8 TFLOPS on this GPU at any depth, the f16 matmuls of
  `-fa 0` about 1.5. At depth 0 flash attention still wins because it skips the masked half of a causal batch, which
  `-fa 0` computes anyway; at depth 8192 almost nothing is masked (`mtl-attn.ps1`, see meteor-lake.md). Older
  measurement, `mtl-fa-depth.ps1`, build a6e6b61, one run each, t/s (fa0 f16 / fa1 f16 / fa1 q8_0):

  | model | depth | pp512 | tg32 |
  |---|---|---|---|
  | Qwen3.6-35B-A3B UD-IQ3_S | 4096 | **183.5** / 163.3 / 161.6 | 19.0 / 19.3 / 19.2 |
  | | 8192 | **162.3** / 136.4 / 142.1 | 18.7 / 18.5 / 18.4 |
  | | 16384 | **120.4** / 96.9 / 91.8 | 17.0 / 17.4 / 16.0 |
  | Gemma-4 26B-A4B UD-IQ4_NL | 4096 | **160.1** / 127.4 / 117.9 | **15.0** / 13.6 / 13.4 |
  | | 8192 | **146.0** / 108.5 / 89.2 | **14.1** / 12.4 / 11.8 |
  | | 16384 | **118.3** / 77.0 / 60.1 | **13.4** / 10.6 / 11.1 |
  | gpt-oss-20b UD-Q4_K_XL | 4096 | 224.7 / 242.1 / **246.4** | **20.2** / 18.6 / 18.7 |
  | | 8192 | 156.7 / **207.3** / 174.2 | **18.9** / 15.6 / 17.8 |
  | | 16384 | 81.3 / 99.0 / **109.1** | 14.0 / 12.3 / **14.9** |

  Without flash attention the KQ and KQV products run as ordinary matmuls, which this GPU (no matrix cores) does
  better than the generic flash attention shader for head size 256 and 512. gpt-oss (head size 64, sliding window
  of 128 in half the layers, sinks) is the exception. An older note here recommended flash attention with a q8_0
  cache for Meteor Lake long prompts; that compared it with flash attention on an f16 cache, not with `-fa 0`.
  Costs of `-fa 0`: the KQ matrix is kept in the compute buffer (16 heads x ubatch x context x 4 bytes, about
  0.55 GB at `-ub 512` and 16k, 2.2 GB at `-ub 2048`), and the V cache cannot be quantized.
- KV cache: q8_0 costs little speed now. Lunar Lake, Qwen3.6 at 16k context: prefill f16 472 / q8_0 445 t/s,
  token generation f16 29.0 / q8_0 27.2 t/s (before: 167 and 23.2). Meteor Lake: with `-fa 1` a q8_0 cache now
  prefills about as fast as f16 (it goes through a per-layer f16 copy into the new kernel), e.g. pp512 at depth 16384
  f16 / q8_0: Qwen3-Coder 89.9 / 93.1 t/s (q8_0 before 28.4), Gemma-4 231 / 219 (before 80). Token generation on
  Meteor Lake at depth 16384: Qwen3.6 f16 17.7 / q8_0 17.8 t/s, Gemma-4 was 13.1 / 11.4 (-13%: the q8_0 decode
  of its head size 512 layers took twice the time of f16), which reading q8_0 directly in the kernel fixed: Gemma-4
  f16 12.03 / q8_0 12.74. f16 is still slightly faster on Lunar Lake; with few attention layers (Qwen3.6: 10 of 40)
  the f16 cache is small, e.g. about 670 MB at 32k context.
- Ternary Bonsai 2.5 27B (Q2_0): use the `-mtp` file with `--spec-type draft-mtp --spec-draft-n-min 0
  --spec-draft-n-max 7 --spec-draft-p-min 0.6` and Prism's sampling, `--temp 1.0 --top-k 20 --top-p 0.95`, plus
  `--presence-penalty 1.0`. Lunar Lake 21.9 t/s against 11.7 without MTP (see "Ternary Q2_0 on Lunar Lake").
  The f16 cache is about 64 KB per token (16 attention layers), 2 GB at 32k context.
- MTP with `-ub 2048` and little memory left: add `--spec-draft-n-ubatch 128`. Without it the draft context takes
  the target's `-ub`, and its compute buffer is sized for that. Lunar Lake, `-ub 2048`, q8_0 cache, n-max 3: draft
  compute buffer Qwen3.6 (built-in head) 288 + 96 -> 18 + 6 MiB, Gemma-4 with the head file 312 + 120 -> 19.5 + 7.5
  MiB, GPU memory of the process -375 / -406 MiB; prompt and token generation t/s and the accepted drafts unchanged.
  It matters most with a DFlash draft: Muse-Glimmer 1.5 30B UD-Q4_K_XL with its DFlash draft (Q4_K_M) 2374 + 68 ->
  125 + 4 MiB, process -2.46 GB (21.3 -> 18.8 GB), token generation 13.0 -> 12.9 t/s (-1%), prompt t/s and accepted
  drafts unchanged. About a quarter of that at the default `-ub 512`. Keep the value at least the draft's block
  (`dflash.block_size`, 16 for this draft) times the parallel slots.
- `-fa 0` with a quantized K cache (`-ctk q8_0`): avoid on Vulkan. The KQ matmul then reads a strided quantized K
  view, which the Vulkan backend does not support, so it runs on the CPU. Meteor Lake d8192: Gemma-4 26B-A4B tg32
  14.5 -> 8.4 t/s, Qwen3.6-35B-A3B 19.2 -> 12.9 t/s. With `-fa 0` keep the f16 cache.
- Qwen4 (`qwen4exp`, per-layer n-gram embeddings): load with `-lm none -lzm on`, not `-lm mmap`. On an iGPU the
  Vulkan backend reports no mmap support (`mmap_support = !is_integrated_gpu`): the weights are copied into Vulkan
  buffers anyway, so mmap only doubles the memory. `-lzm on` reads the per-layer embedding table on demand from the
  file and works without mmap; it has to be given explicitly, because the default `auto` turns lazy reading off on
  an iGPU. `-ot per_layer_token_embd=CPU` is not needed: lazy tensors get their buffer type before the `-ot`
  overrides are applied. The log shows `tensor per_layer_token_embd (size = ... MiB) lazy read enabled`. Not measured:
  `-lzm off` (the whole table in RAM, no random reads from the SSD during generation) against `-lzm on`.
  Lunar Lake, Qwen4-35B-A3B UD-IQ3_S (27.75 GiB): pp512 421 / 435 t/s, tg128 17.8 / 18.7 t/s (`-fa 0` / `-fa 1`);
  perplexity on this README (8 x 512) 4.950 / 4.935.

## Known issue: gpt-oss gives nan on Lunar Lake (Arc 140V, Xe2) with Vulkan (fixed here)

Symptom: with gpt-oss-20b (MXFP4 experts) all logits of some tokens become nan; `llama-perplexity` shows `nan` from
the third 512-token chunk of README-igpu.md, with and without `-fa`, on Vulkan devices with cooperative matrix f16
accumulators (seen on Lunar Lake / Xe2; Meteor Lake is fine). Cause: the MoE down projection of the last layers sums
past the f16 limit (65504) in the matmul, which accumulates in f16 for quantized weights; the same code is in
upstream (upstream issue [#18969](https://github.com/ggml-org/llama.cpp/issues/18969) describes the same overflow on
an Intel iGPU). This fork asks for f32 accumulation for that one matmul (88443b560), at no measurable cost. With an
upstream build, `GGML_VK_DISABLE_COOPMAT=1` or `GGML_VK_DISABLE_F16=1` avoids it at some prefill speed. Details:
lunar-lake.md, "gpt-oss nan".

## Correctness

Every new shader is checked with `test-backend-ops` (`MUL_MAT`, `MUL_MAT_ID`, `GATED_DELTA_NET`) against the CPU backend,
and each check was confirmed to fail when the shader is deliberately broken.
The packed grid tables were also checked offline against all entries of the original tables, since a one-step error in
a single level (42 instead of 43) stays inside the test tolerance.
Run them on your own GPU before trusting numbers:

```
test-backend-ops -o MUL_MAT    -b Vulkan0 -p "type_a=iq(1_s|1_m|2_xxs|2_xs|2_s|3_xxs|3_s|4_nl)"
test-backend-ops -o MUL_MAT_ID -b Vulkan0 -p "type_a=iq(1_s|1_m|2_xxs|2_xs|2_s|3_xxs|3_s|4_nl)"
test-backend-ops -o GATED_DELTA_NET -b Vulkan0
```

To check a lane split setting, run `MUL_MAT_ID` with the same `GGML_VK_MMVQ_ID_LANES` value.

The random test data hardly covers some quant fields: for IQ3_XXS the quantizer sets the 4-bit block scale to 9-15
(lunar-lake.md), so an error that matters only for small scales passes the tests. New or rewritten IQ dequant code is
therefore also checked with KLD on a real model.

On GPUs with matrix cores (e.g. Lunar Lake / Xe2) upstream uses a different matmul path, so the new MMQ shaders are
not used there. Set `GGML_VK_DISABLE_COOPMAT=1` to exercise them anyway.

Perplexity catches what the per-op tests miss: overflow of f16 accumulators in a real model (gpt-oss on Lunar Lake,
see lunar-lake.md). A quick run on a few chunks of this README (`llama-perplexity -f README-igpu.md -c 512 --chunks 4`)
must give a finite value with and without `-fa`. Before a release the fork's matmul paths are checked against CPU
logits with the KL divergence (`llama-perplexity --kl-divergence`, base from `-ngl 0 --no-op-offload`), with the
paths on and off, on Meteor Lake and Lunar Lake. Last check: 84904db88 (on upstream b13725), both GPUs within 1-2
standard errors of the runs without the fork's paths, no nan (meteor-lake.md, lunar-lake.md).

MTP and KLD checks: [docs/igpu/mtp-kld.md](docs/igpu/mtp-kld.md).

## Keeping up with upstream

```
git fetch upstream
git rebase upstream/master
```

Since 2026-12-27 the fork is on upstream d6d4bb970 (#33639): shaders are embedded as GLSL source and compiled at
runtime with shaderc, so glslc is no longer needed. The first configure downloads the shaderc sources from GitHub and
the first build takes longer. Each shader variant is compiled the first time it is used, which adds to the model load
and the first run: +1.7-3.7 s per process on Meteor Lake, +0.6-0.8 s on Lunar Lake; speed is unchanged on both (all
tests within noise, meteor-lake.md and lunar-lake.md).

Since 2026-12-27 the fork is on upstream b13725 (3bc92c891). Upstream's IQ1/IQ2 integer dot MMQ (#34096) replaced the
fork's (as fast on Meteor Lake); the fork's MMVQ shaders use upstream's mat-vec tables and `store_output()`, its MMQ
switches moved to spec constants 13-15, and its tests are in `tests/test-backend-ops/attention.cpp` and `gemm.cpp`.
