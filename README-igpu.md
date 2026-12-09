# llama.cpp for integrated GPUs (Vulkan)

A fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for **integrated GPUs**:
Intel Meteor Lake (Arc Xe-LPG, no matrix cores) for prefill and Lunar Lake (Arc 140V, Xe2) for token generation,
with a focus on **low-bit quants (Q2-Q4, IQ\*)** that people actually run on laptops: MoE models at 2-4 bits per weight.

Everything here is in the Vulkan backend. Other backends are untouched.

## What is different from upstream

| Area | Change | Status |
|---|---|---|
| Prefill, IQ2_S | integer dot (q8_1) MMQ shaders for mul_mat and mul_mat_id | measured |
| Prefill, IQ4_NL | integer dot MMQ shaders (upstream only had them on coopmat GPUs) | measured |
| Prefill, IQ2_XXS / IQ2_XS / IQ3_XXS | integer dot MMQ shaders | measured (Qwen3.6 UD-IQ2_XXS) |
| Prefill, MoE (`mul_mat_id` integer dot MMQ) | a tile covers up to BN rows of one expert; columns past the rows the expert has are no longer loaded or multiplied. With 128-256 experts most of a 64-column tile is empty at pp512 | measured on Meteor Lake |
| Prefill with a quantized KV cache (e.g. `-ctk q8_0 -ctv q8_0`), Xe2 | upstream converts the cache to f16 before flash attention, but then still checked the original type for the Intel flash attention kernels (`xe_fa`) and fell back to the generic scalar shader, 10x slower. The converted cache now uses the Intel kernels. `GGML_VK_XE_FA_NO_DEQUANT=1` restores the old behavior | measured on Lunar Lake |
| Token generation with a q8_0 KV cache, Xe2 | the Intel flash attention decode kernels read q8_0 K/V directly (dequantized on load) instead of falling back to the generic shader. `GGML_VK_XE_FA_NO_Q8_DECODE=1` restores the old behavior | measured on Lunar Lake |
| Token generation with flash attention and an SWA mask, Xe2 | the Intel flash attention decode kernels skip KV chunks whose mask is -inf for every query row (SWA cells outside the window): phase 1 does not load K and writes P = 0, phase 2 does not load V or multiply for a block of such chunks (Gemma-4 31B tg64 at depth 12288 +9%). `GGML_VK_XE_FA_NO_MASK_SKIP=1` turns it off | measured on Lunar Lake |
| Token generation with flash attention, Xe2, head size >= 256 | phase 2 of the Intel flash attention decode kernels (PV) uses blocks of 128 cells and 32 output columns per workgroup instead of 256 and 16 when pv_ratio <= 16 and the head size is a multiple of 32 (tg64 at depth 12288: Gemma-4 31B +4%, Qwen3.8-27B +2%, Gemma-4 26B-A4B +1.6%, Qwen3.6-35B-A3B -0.8%; depth 0 unchanged). `GGML_VK_XE2_FA_PH2_OLD_SHAPE=1` restores the old shape | measured on Lunar Lake |
| Prefill with flash attention, Xe2, head size 256 / 512 | the Intel flash attention prefill kernel computed QK^T on 2 (head size 512) or 4 (256) of 16 subgroups; QK is now split along the head dimension in slices of 128 over 8 subgroups, the partial scores are added in shared memory (32 KV cells per iteration for head size 256, 16 for 512). pp1024 at depth 12288: Gemma-4 26B-A4B +12%, Gemma-4 31B +7%, Qwen3.8-27B +4%, Qwen3.6-35B-A3B unchanged; depth 0 unchanged. `GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1` restores the old kernel | measured on Lunar Lake |
| Prefill with flash attention, Xe-LPG iGPU | the generic flash attention shader uses other tiles per head size and shader: head size 256, integer dot version (quantized K, e.g. `-ctk q8_0`): 16 query rows and 256 threads instead of 8 and 128; head size 256, f16: 4 rows and d split 4; head size 512 (Gemma-4 global layers): 256 threads, and 4 rows for f16. `GGML_VK_XE1_FA_DEFAULT_TILE=1` restores the old shapes | measured on Meteor Lake |
| Token generation with flash attention, Xe-LPG iGPU | the generic flash attention shader uses 256 threads per workgroup instead of 128 when it runs one token (also with GQA rows); head size 512 uses 512 threads and half the KV splits, and with 8 GQA rows row split 8 instead of 4 (row split 4 spilled registers). `GGML_VK_XE1_FA_DECODE_WG128=1` restores 128, `GGML_VK_XE1_FA_DECODE_RS4=1` row split 4 | measured on Meteor Lake |
| Token generation with flash attention and a quantized K cache, Xe-LPG iGPU | head size 64 (gpt-oss: 8 query heads per KV head, tile of 4 rows) ran without GQA; a workgroup now takes 4 query heads of one KV head (GQA fold). f16 keeps GQA off (slower). `GGML_VK_XE1_FA_NO_GQA_FOLD=1` turns it off | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, dense Q8_0 | the integer dot shader (`mul_mmq.comp`) sums all rows of the register tile word by word (independent DP4a chains side by side), then does each row's scale math (`MMQ_IL`); same sums, same order | measured on Meteor Lake |
| Prefill, Xe-LPG iGPU, MoE K-quants and IQ1-IQ3 | the MoE integer dot matmul (MUL_MAT_ID) of these types runs with subgroup size 8 instead of 16, like the other MoE types; at 16 it spilled registers | measured on Meteor Lake |
| Prefill, IQ1_S / IQ1_M | integer dot MMQ shaders (`8 * (grid + delta)` is an exact int8); UD-IQ2_XXS quants also contain many IQ1_S tensors | tests pass on Meteor Lake |
| Qwen3.5/3.6 (Gated DeltaNet) | `gated_delta_net` variant that shares each token's k/q between 16 subgroups via shared memory (Intel only) | measured |
| Qwen3.5/3.6 prefill, Xe2 | that variant loads k/q/g/beta of 8 tokens per shared memory block, so the workgroup waits once per 8 tokens instead of every token; calls with more than 1024 tokens keep 1 token per block (slower with 8). `GGML_VK_GDN_TB=N` sets the block size | measured on Lunar Lake |
| Token generation, IQ2_S / IQ3_S / IQ4_NL | integer dot mat-vec (MMVQ) shaders, incl. MoE (`mul_mat_vec_id`) | measured on Lunar Lake |
| Token generation, IQ2_XXS / IQ2_XS / IQ3_XXS | integer dot mat-vec (MMVQ) shaders, incl. MoE; grid from the storage buffer like IQ2_S / IQ3_S | measured on Lunar Lake |
| Token generation, Xe2 + Windows driver | MMVQ for every type that has it (upstream: Q2_K/Q3_K/Q6_K only), tuned rows per workgroup (Q6_K: 4); dense Q3_K with one subgroup and 2 rows instead of the large workgroup (Gemma-4 31B tg +2.7%), dense IQ3_S / IQ3_XXS 4 rows instead of 8 (Qwen3.8-27B tg +2.1%); IQ3_S MoE 4 rows instead of 16 (Gemma-4 26B-A4B tg +3%, Qwen4-35B-A3B UD-IQ3_S +1.5%) | measured on Lunar Lake |
| Token generation, IQ2_S / IQ3_S | MMVQ reads the grid tables from a small storage buffer instead of copying them into shared memory in every workgroup (token generation launches many small workgroups); `GGML_VK_MMVQ_IQ_SHMEM=1` selects the shared memory copy, kept bit-packed (IQ2_S 8 KiB -> 2 KiB, IQ3_S 2 KiB -> 1 KiB) | measured on Lunar Lake |
| Token generation, Qwen3.5/3.6 and other delta-net models | when a ubatch reads its single recurrent state from the cell it writes back to (one sequence), use a view of that cell instead of gathering a copy with `GET_ROWS` (graph change, all backends) | measured on Lunar Lake |
| Token generation, Xe-LPG iGPU + Windows driver | MMVQ per type: Q2_K, Q3_K, Q4_K, Q5_K, IQ2_XXS, IQ2_S, IQ4_XS, IQ3_S for k < 2048, MXFP4 MoE, dense Q8_0 and dense Q6_K (4 rows) with the large workgroup; fp16 for the rest (upstream: fp16 for every type) | measured on Meteor Lake |
| Token generation, MMVQ | optional lane split: several rows per subgroup, a few lanes per row (`GGML_VK_MMVQ_LANES`); on by default only for IQ3_S MoE on Xe2 (8 lanes per row) | measured on Lunar Lake |

Upstream already has integer dot MMQ for Q2_K..Q6_K, Q4_0/Q4_1/Q5_x/Q8_0, IQ3_S, IQ4_XS and MXFP4.

## Measured results

![Meteor Lake: upstream vs this fork](docs/igpu/igpu-meteor-lake.png)

![Lunar Lake: upstream vs this fork](docs/igpu/igpu-lunar-lake.png)

The charts are drawn from the tables below by `docs/igpu/make_charts.py`; each chart compares numbers from one session.

Measuring on the Meteor Lake laptop: run-to-run noise is 5-10%, and the machine state can move the absolute numbers by
25-30%. Seen so far: the package power stuck near 40 W on AC until something switched the limit up, and thermal
throttling (HWiNFO) with the room heated, gone with the heating off (about 20 C lower). Compare settings in
alternating rounds within one session; treat absolute numbers from different sessions with care.
The power and thermal state moves the numbers a lot on Meteor Lake and now and then on Lunar Lake: with Dell
Optimizer "Ultra Performance", thermal throttling made Gemma-4 31B pp1024 at depth 12288 range 95-123 t/s within one
session on Lunar Lake. The scripts write the Windows power plan and the AC state into `summary.md`, but the Dell
Optimizer mode is not visible there (WMI and the registry show "Balanced" while Ultra Performance is on).

### Meteor Lake: upstream vs this fork

`bench-compare.ps1`, 2026-12-04 (evening): Core Ultra 5 135H, driver 32.0.101.9028, Dell Optimizer "Ultra
Performance", on AC. Upstream ee46715 vs this fork d961411 (rebased onto ee46715), `llama-bench` defaults,
3 alternating rounds (2 at depth 16384), median t/s:

| model | pp512 upstream | pp512 fork | tg128 upstream | tg128 fork |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 75.2 | 243.1 (3.23x) | 20.2 | 24.8 (1.23x) |
| Qwen3.6-35B-A3B UD-IQ3_S | 80.8 | 217.3 (2.69x) | 18.5 | 21.3 (1.15x) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 34.5 | 71.6 (2.08x) | 19.4 | 31.8 (1.64x) |
| Gemma-4 26B-A4B UD-IQ4_NL | 89.1 | 190.5 (2.14x) | 15.1 | 16.0 (1.06x) |
| gpt-oss-20b UD-Q4_K_XL | 301.4 | 323.9 (1.07x) | 20.2 | 22.4 (1.11x) |
| Qwen3.6 IQ3_S, depth 16384, `-fa 1 -ctk q8_0 -ctv q8_0` | 49.6 | 112.4 (2.27x) | 13.2 | 17.4 (1.32x) |

Two fork rounds were outliers (gpt-oss pp512 223, Qwen3-Coder pp512 61); the medians leave them out. Against the
run before (2026-12-02 evening, upstream 441d045 vs fork 10dc17a, same power setting): upstream
tg128 of the IQ models went up, IQ2_XXS 16.3 -> 20.2 and IQ3_S 15.7 -> 18.5 (upstream #32915, IQ grid tables in a
storage buffer). The fork stays within noise (tg128 24.9 / 20.0 / 32.4 / 16.4 / 22.7 then, 24.8 / 21.3 / 31.8 /
16.0 / 22.4 now; depth 16384 111.9 / 17.5 then, 112.4 / 17.4 now), so the fork's lead on IQ token generation
shrinks from 1.53x / 1.28x to 1.23x / 1.15x. Prefill, Q2_K and long context keep their ratios. Meteor Lake runs vary
5-20% with heat; the ratios hold better than the absolute numbers.

The fork's prefill numbers are higher than in the older tables below (Qwen3.6 UD-IQ3_S pp512 about 210 now, 123-145
then; at depth 16384 with a q8_0 cache 69 then, 110 now). It is not the rebase (the release before it, 4ea9498, also
gives pp512 205-215 now). In between the driver changed (32.0.101.8991 -> 9028) and the laptop's power setting may
have differed (Dell Optimizer "Ultra Performance" now; the Windows power mode that the script reads does not show
it). Which of the two it is was not separated. Upstream changed much less (pp512 74.6 then, 78 now). The older tables were not
re-measured.

### Lunar Lake: upstream vs this fork

`bench-compare.ps1`, 2026-12-04: Core Ultra 7 268V (Arc 140V), driver 32.0.101.9028, Dell Optimizer "Ultra
Performance", on AC. Upstream ee46715 vs this fork ef44c32 (rebased onto ee46715), `llama-bench` defaults,
3 alternating rounds (2 at depth 16384), median t/s:

| model | pp512 upstream | pp512 fork | tg128 upstream | tg128 fork |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 667.2 | 670.5 (1.00x) | 30.7 | 36.2 (1.18x) |
| Qwen3.6-35B-A3B UD-IQ3_S | 641.9 | 652.2 (1.02x) | 28.2 | 32.2 (1.14x) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 856.2 | 857.9 (1.00x) | 41.3 | 46.1 (1.12x) |
| Gemma-4 26B-A4B UD-IQ4_NL | 801.8 | 820.9 (1.02x) | 21.8 | 24.5 (1.12x) |
| gpt-oss-20b UD-Q4_K_XL | 974.9 | 983.3 (1.01x) | 31.3 | 32.8 (1.05x) |
| Qwen3.6 IQ3_S, depth 16384, `-fa 1 -ctk q8_0 -ctv q8_0` | 175.3 | 486.0 (2.77x) | 21.5 | 27.1 (1.26x) |

Against the run before (2026-12-02, upstream 441d045 vs fork 10dc17a): upstream tg128 of the IQ models went up,
IQ2_XXS 27.0 -> 30.7 and IQ3_S 25.6 -> 28.2 (upstream #32915 reads the IQ grid tables from a storage buffer instead of
a shared memory copy), and at depth 16384 19.2 -> 21.5. The fork's numbers stay within noise (tg128 36.4 / 33.3 /
46.6 / 24.6 / 33.1 then, 36.2 / 32.2 / 46.1 / 24.5 / 32.8 now; depth 16384 pp512 460.5 -> 486.0, tg128 27.4 -> 27.1),
so the fork's lead on IQ token generation shrinks from 1.35x / 1.30x to 1.18x / 1.14x.

On Lunar Lake prefill at short context runs on the same FP16 XMX matmuls as upstream; the fork's gains are token
generation and long context with a quantized KV cache. Note: the older Lunar Lake tables below that name
"UD-IQ3_S" were measured with a file that was actually UD-IQ3_XXS.

### Prefill, Meteor Lake

Intel Core Ultra (Meteor Lake), Arc iGPU, DDR5-5600 x2, Windows, `-ngl 99`.

| Model | Test | Upstream | This fork |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | pp4096, `-ub 4096` | 79.0 t/s | 144.8 t/s |
| Gemma-4 26B-A4B UD-IQ4_NL | pp512, `-ub 512` | 69.0 t/s | 90.9 t/s |
| Gemma-4 26B-A4B UD-IQ4_NL | pp2048, `-ub 2048` | 80.4 t/s | 101.4 t/s |

Core Ultra 5 135H, driver 32.0.101.8991, upstream 9fba51d vs this fork b9f1952, `-fa 0 -r 2`, 2 alternating runs (mean):

| Model | pp512 (`-ub 512`) upstream / fork | pp2048 (`-ub 2048`) upstream / fork |
|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 71.4 / 152.5 (+114%) | 95.0 / 197.3 (+108%) |
| Qwen3.6-35B-A3B UD-IQ3_S | 74.6 / 123.2 (+65%) | 102.5 / 183.9 (+79%) |
| Gemma-4 26B-A4B UD-IQ4_NL | 83.1 / 114.7 (+38%) | 101.6 / 128.3 (+26%) |
| gpt-oss-20b UD-Q4_K_XL (MXFP4 experts) | 298.9 / 298.2 | 234.8 / 237.9 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL (K-quant experts) | 35.1 / 35.1 | 49.8 / 49.4 |

All `test-backend-ops` checks pass on this GPU (new IQ MMQ types, `GATED_DELTA_NET`, MMVQ forced on).

MoE prefill, skipping the unused columns of a tile. The slow MoE prefill came from mostly empty MoE tiles, not from
the quant decode: dense Q4_K mat-mul ran at 2000-2600 GFLOPS, the MoE ones at 100-290; SIMD8 and other MoE tiles did
not help. The float / coopmat shader (`mul_mm.comp`) already skipped these columns upstream, the integer dot one
(`mul_mmq.comp`) did not. Later session; the machine was slower than above, so compare within the table only.
`-fa 0 -r 1`, 2 alternating runs (mean):

| Model | pp512 before / after | pp2048 before / after |
|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL (128 experts) | 31.6 / 67.3 (+113%) | 44.3 / 55.0 (+24%) |
| Qwen3.6-35B-A3B UD-IQ3_S (256 experts) | 80.0 / 145.5 (+82%) | 122.7 / 153.2 (+25%) |
| Gemma-4 26B-A4B UD-IQ4_NL (128 experts) | 87.2 / 138.5 (+59%) | 92.0 / 110.5 (+20%) |
| gpt-oss-20b UD-Q4_K_XL (32 experts) | 203.4 / 223.2 (+10%) | 170.9 / 184.0 (+8%) |

The Gemma-4 and gpt-oss rows are not alternating: "before" is from the day before (4 runs), "after" is 3 runs of
`-r 2` with 65e05a0, and the Windows power mode may have differed. Differences of 10% are within that noise; the
Gemma-4 gain is not. As expected, few experts (full tiles) gain little.

Skipping only the dot products gave about half of this (59.6 and 121.8 t/s at pp512). Forcing the smaller tile
(32 columns instead of 64) instead was faster for Q2_K (pp512 52.5) but slower for every other model tested
(Qwen3.6 IQ3_S / IQ2_XXS -20 to -34%, gpt-oss-20b -11%), and slower than column skipping with the 64-column tile.

Dense Q8_0, interleaved DP4a chains (`MMQ_IL`). The Q8_0 integer dot matmul ran at 1.05-1.2 TOPS, below Q4_K
(2.4-2.9). It spilled registers: the driver reports 2880 bytes of scratch memory for `matmul_q8_0_q8_1_1` and 0 for
the Q4_K / Q6_K ones (seen on Lunar Lake with `GGML_VK_DISABLE_COOPMAT=1`, which runs the same shader with the same
128 registers; `GGML_VK_PIPELINE_STATS=matmul`). Summing the rows of the register tile side by side instead of one row
after the other removes the spill (scratch 0, 2815 -> 1407 instructions) and made it 1.3-1.6x faster in
`test-backend-ops` on Meteor Lake (Lunar Lake DP4a path, 4096 x 512 x 14336: 22.9 -> 15.2 ms); Q4_K / Q5_K / Q6_K changed by -4 to +10% per op in the model (too small to show in pp512) and the MoE matmul (MUL_MAT_ID) lost up to
11% in `test-backend-ops`, so it is on for dense Q8_0 only. Core Ultra 5 135H, driver 32.0.101.9028, `-fa 0 -ub 512 -r 2`,
4 alternating rounds (median, all rounds in brackets):

| Model | pp512 default | pp512 with IL (dense only) |
|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL (Q8_0 dense layers) | 152.3 (149.7-158.4) | 182.2 (175.8-186.6), +19.7% |
| Qwen3.6-35B-A3B UD-IQ3_S | 175.9 | 167.0 (one round 129.5; per-op times unchanged) |
| gpt-oss-20b UD-Q4_K_XL | 251.9 | 242.7 (per-op times unchanged) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 69.9 | 69.8 |

In the model (perf logger, one 512-token graph) the Gemma-4 Q8_0 matmuls went from 1.11-1.19 to 1.56-1.78 TOPS and
the whole graph from 3,350 to 2,923 ms. Large GRF (256 registers) cannot be requested through Vulkan; `IGC_TotalGRFNum`
in the environment or in the registry changed neither the compiled shaders nor the times on the Windows driver. Where pp512 time goes on this GPU (default settings, matmuls 88-97% of it):
the MoE expert matmuls take 46% (Gemma-4), 53% (Qwen3.6), 68% (gpt-oss) and 89% (Qwen3-Coder) at 0.26-0.81 TOPS
(MXFP4 1.67); all of them run on int8 MMQ (with `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` they are 1.5-6x slower).

MoE expert matmuls, subgroup size 8 (December 2026). With `-ub 2048` the matmuls are 72-92% of the prefill GPU time
and the MoE ones (MUL_MAT_ID) 44-80% of it. Their integer dot pipelines for the K-quants and IQ1-IQ3 were pinned to
subgroup size 16 and spilled 4.5-5.7 KB of registers each (`GGML_VK_PIPELINE_STATS`); the ones pinned to 8 (IQ4_NL,
IQ4_XS, MXFP4, Q8_0) spilled 256-288 bytes and ran 3-6x faster. Moved to 8, the scratch is 384-864 bytes.
Subgroup 32 doubled the spill and halved pp; BK_STEP 2 helped Q2_K / Q3_K only, and an if instead of the early
break in the column loop did not change the spill. Core Ultra 5 135H, driver 32.0.101.9028:

| MUL_MAT_ID, 128 experts / 8 used / 512 tokens (m=768, k=2048) | subgroup 16 | subgroup 8 |
|---|---|---|
| q2_K | 0.23 TOPS (5728 B scratch) | 0.94 TOPS (864 B) |
| q3_K | 0.39 (4736 B) | 1.02 (384 B) |
| q4_K | 0.54 (4576 B) | 1.49 (416 B) |

| Model | pp512 before | pp512 subgroup 8 |
|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 71.6 (71.1-72.2) | 211.9 (195.8-212.5), 2.96x |
| Gemma-4 26B-A4B UD-IQ4_NL (IQ3_S experts) | 153.7 (151.0-170.7) | 206.2 (178.7-208.7), 1.34x |
| Qwen4-35B-A3B UD-IQ4_NL (Q4_K / Q5_K experts) | 140.7 (137.9-144.5) | 182.1 (170.0-183.0), 1.29x |
| Qwen3.6-35B-A3B UD-IQ3_S | 175.3 (170.6-176.2) | 203.1 (166.2-210.3), 1.16x |
| gpt-oss-20b UD-Q4_K_XL (MXFP4 experts, already 8) | 236.5 | 244.0 |

`-ub 512 -fa 0 -r 2`, 3 alternating rounds, median (all rounds in brackets). test-backend-ops MUL_MAT_ID 1319/1319
at subgroup 8.

### Prefill, Lunar Lake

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

The MoE prefill tile (`mul_mm.comp`, coopmat) was checked too: the default (large, 128 columns) is the fastest for
Qwen3.6 IQ3_S, Gemma-4 IQ4_NL and gpt-oss-20b; forcing 32 or 64 columns is 20-70% slower.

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

### Token generation, Lunar Lake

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

### Token generation, Meteor Lake

Same machine and builds, tg128, 2 alternating rounds of `-r 3`. The new per-type MMVQ default is not in this build;
"MMVQ forced" (`GGML_VK_FORCE_MMVQ=1`) shows the effect for the models whose MoE experts are all MMVQ-friendly types.

| Model | upstream | fork (fp16 mat-vec) | fork, MMVQ forced |
|---|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 18.9 | 18.8 | 30.1 (+60%) |
| Qwen3.6-35B-A3B UD-IQ2_XXS | 15.8 | 16.2 | 23.1 (+46%) |
| Qwen3.6-35B-A3B UD-IQ3_S | 15.7 | 15.7 | 20.4 (+30%) |
| Gemma-4 26B-A4B UD-IQ4_NL | 14.7 | 14.6 | 13.1 (-10%) |
| gpt-oss-20b UD-Q4_K_XL | 20.6 | 20.6 | 16.6 (-19%) |

Per-op timings show which types win: Q8_0, MXFP4 and IQ4_NL mat-vecs are slower with MMVQ on this GPU, so the
per-type default above keeps them on fp16. GPU time per token is at or above wall time, so submission is not the limit.

The per-type default, measured later on the same machine (build 67e7220, other session, so compare within the table only):
it matches the faster of the two other settings for every model.

| Model | fork default (per type) | `GGML_VK_XE1_MMVQ_LEGACY=1` (fp16) | `GGML_VK_FORCE_MMVQ=1` |
|---|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 26.3 (25.2-27.4) | 17.0 | 26.9 (26.6-27.3) |
| Qwen3.6-35B-A3B UD-IQ2_XXS | 21.0 (20.4-21.6) | 15.3 | 21.3 (21.0-21.7) |
| Qwen3.6-35B-A3B UD-IQ3_S | 19.0 (18.8-19.3) | 14.4 | 19.2 (18.6-19.7) |
| Gemma-4 26B-A4B UD-IQ4_NL | 14.1 | 14.3 | 12.7 |
| gpt-oss-20b UD-Q4_K_XL | 20.6 | 20.5 | 16.1 |

MXFP4 MoE (gpt-oss) was slower with MMVQ in the single-subgroup shape used above, but faster with the large
workgroup, which is now the default for MXFP4 `mul_mat_vec_id` on this GPU. gpt-oss-20b UD-Q4_K_XL, tg128,
5 alternating rounds after 3 warm-up runs, build e2ab895 with a test patch, driver 32.0.101.9028:

| MXFP4 MoE mat-vec | tg128 t/s mean (min-max) | us per call (perf logger) |
|---|---|---|
| fp16 path (old default) | 20.82 (19.36-21.40) | 415 |
| MMVQ, large workgroup, 4 rows (new default) | 22.27 (21.74-22.46) / 22.36 (22.16-22.48) | 374-385 |
| MMVQ, large workgroup, 1 row | 20.42 (20.15-20.64) | 431 |
| MMVQ, large workgroup, subgroup 16 | 17.85 (17.69-17.97) | 512 |
| MMVQ, large workgroup, subgroup 32 | 18.93 (18.37-19.14) | 482 |

Check on the committed build (80c94d5, no patch, 3 alternating rounds of `-r 3`): 22.15 t/s (21.81-22.46) vs 20.88
(20.69-21.16) with `GGML_VK_XE1_MMVQ_LEGACY=1` (which also puts the dense Q4_K mat-vecs back on fp16), faster in every round.

The 4-row line was measured twice (the default and an explicit `GGML_VK_MMVQ_ID_ROWS=mxfp4=4`), which shows the
noise of this run.

Dense Q8_0 (Gemma-4 attention, shared FFN and output layer, 60% of its token time) is also faster with MMVQ and the
large workgroup: every projection shape 15-20% faster per call (2112x2816 118 -> 98 us, 4096x2816 220 -> 179 us),
the output layer 3%. tg128, 7 alternating rounds after 3 warm-up runs (build 80c94d5 with a test patch):

| Q8_0 dense mat-vec | Gemma-4 26B-A4B UD-IQ4_NL | gpt-oss-20b UD-Q4_K_XL |
|---|---|---|
| fp16 path (old default) | 14.44 (13.14-15.18), last 5 rounds 14.92 | 22.06 (21.71-22.22) |
| MMVQ, large workgroup, 2 rows (new default) | 15.83 (14.80-16.23), last 5 rounds 16.02 | 22.12 (21.67-22.48) |
| MMVQ, large workgroup, 1 row | 14.43 (12.96-15.04) | 21.50 (21.30-21.80) |
| MMVQ, large workgroup, 4 rows | 15.93 (14.97-16.29) | 22.15 (21.55-22.45) |

The first two fp16 rounds of Gemma-4 were slow (13.1, 13.3), so the last 5 rounds are given as well (+7%). gpt-oss
gains nothing: its Q8_0 is mostly the output layer. Q8_0 MoE stays on fp16.

Check on the committed build (9db50c9, no patch; `test-backend-ops` MUL_MAT 2604/2604, MUL_MAT_ID 1197/1197),
5 alternating rounds: Gemma-4 15.71 (15.26-15.94) vs 14.81 (14.38-15.02) with `GGML_VK_XE1_MMVQ_LEGACY=1` (1.06x,
faster in every round; for this model LEGACY changes only the Q8_0 mat-vecs).

Dense Q6_K (Qwen3.6 UD-IQ3_S: 56% of the token time; UD-IQ2_XXS 13%, Qwen3-Coder 15%) also takes MMVQ with the
large workgroup now, with 4 rows. Dense Q4_K / Q5_K keep MMVQ with one subgroup: the large workgroup made them
slower (Qwen3.6 UD-IQ2_XXS Q5_K 13.7 -> 16.0 ms per token, tg128 -4%). `mtl-kquant.ps1`, build cde13ae with a test
patch, tg128 of 5 alternating rounds, mean (median):

| dense Q6_K mat-vec | Qwen3.6 UD-IQ3_S | Qwen3.6 UD-IQ2_XXS | Qwen3-Coder UD-Q2_K_XL |
|---|---|---|---|
| fp16 path (old default) | 19.85 (19.97) | 23.03 (23.77) | 31.60 (31.64) |
| MMVQ, one subgroup | 20.46 (20.48) | 24.34 (24.79) | 32.20 (32.23) |
| MMVQ, large workgroup, default rows | 19.55 (19.64) | 24.87 (24.89) | 31.84 (31.81) |
| MMVQ, large workgroup, 4 rows (new default) | 20.78 (20.94) | 24.83 (24.76) | 32.42 (32.52) |

The 4-row setting was best or tied on all three (+5%, +4%, +3% by median; the fp16 rounds of the IQ2_XXS model
include one at 19.2). Here the perf logger again disagreed with tg: it showed Q6_K slower with MMVQ on UD-IQ3_S
(29.1 -> 31.4 ms per token) while tg went up.

Gemma-4 IQ3_S gate_up (k=2816) and IQ4_NL down (k=704) were tried with the default shape, the large workgroup, lane
splits and subgroup 8/16/32; none beat fp16 in tg128 (Gemma-4 fp16 15.09, MMVQ 14.70-14.95), so they stay on fp16. Per-op times from the perf logger did not predict tg here (it runs one
op at a time): some shapes were faster per call and 20% slower in tg.

### Token generation with flash attention on Meteor Lake

At long context the decode attention read the KV cache at about 11 GB/s (Qwen3.6, depth 16384: 16.6 of 66 ms per
token), while the weight mat-vecs read 30-70 GB/s. 256 threads per workgroup instead of 128 (build 9e1b619 with a test
patch, 3 alternating rounds for `test-backend-ops perf`, 2 for llama-bench):

| | 128 threads | 256 threads |
|---|---|---|
| FA, 2 KV heads x 8, 1 token, KV 16384, q8_0 | 1307 us | 835 us |
| FA, same, f16 | 1466 us | 763 us |
| Qwen3.6-35B-A3B UD-IQ3_S tg64 at d16384, `-fa 1` q8_0/q8_0 | 15.17 | 16.60 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL tg64 at d4096, `-fa 1` | 14.80 | 20.04 |
| Gemma-4 26B-A4B UD-IQ4_NL tg64 at d4096, `-fa 1` | 12.18 | 12.55 |
| gpt-oss-20b UD-Q4_K_XL tg64 at d4096, `-fa 1` | 17.69 | 18.11 |

More KV splits, 64 columns per block, 512 threads, row split 1 or 8 and d split 4 or 16 were slower or no better.

### Flash attention per head size on Meteor Lake

At depth 16384 the flash attention of Gemma-4 (head size 512 in its 5 global layers) and gpt-oss (head size 64) was
far behind Lunar Lake: per call 5.3 ms (Lunar 1.25) and 2.2 ms (0.53) for one token, 856 ms (41) and 107 ms (9.2) for
512 prompt rows at KV 8192 (`att-prof.ps1`). FLASH_ATTN_EXT alone, model shapes (2 KV heads x 8 for head size 256 and
512, 8 KV heads x 8 with sinks for 64), `test-backend-ops perf` with a test patch that overrides the tile
(`mtl-fa-sweep.ps1`, `mtl-fa-sweep2.ps1`, build 8fdcbb9), fastest of 2 rounds, us per call:

| shape | old f16 | new f16 | old q8_0 | new q8_0 | new setting |
|---|---|---|---|---|---|
| hs 512, 1 token, KV 16384 | 7,176 | 4,745 | 5,473 | 3,903 | 512 threads, split_k 16 -> 8 |
| hs 512, 512 rows, KV 8192 | 517,389 | 334,506 | 1,134,159 | 508,798 | 256 threads; f16 also 4 rows |
| hs 256, 512 rows, KV 8192 | 194,761 | 121,420 | 124,831 | 124,831 | f16: 4 rows, d split 4 (q8_0 unchanged) |

The prefill shapes apply above 32 rows only: the GQA limit for one token is taken from the 32-row tile, and fewer
than 8 rows there would turn GQA off for the 8 query heads per KV head. Not changed:
- hs 256, one token: the current default (256 threads, split_k 16) was best or tied.
- hs 64 (gpt-oss), one token (now changed for a quantized K, see the next section): it runs without GQA on Meteor Lake (the 32-row tile has 4 rows, so 8 query heads do
  not fit). With GQA a workgroup covers only its first block of rows (`i = 0` in `init_indices`), so the GQA ratio
  must not exceed block_rows: with 4 rows the shader computed only 4 of the 8 heads (2 tests fail, and the time,
  f16 573 us, is not comparable). With 8 rows it was slower (f16 707 -> 929 us, q8_0 1376 -> 1345). split_k,
  columns and threads did not help either.
- hs 64, prefill: the default was fastest.
The q8_0 shader is a different shader (integer dot) and reacts differently: d split 4 made the hs 256 prefill 6x
slower there, 4 rows 2-7x slower.

Real models on the committed build (a6e6b61, no patch; `test-backend-ops` FLASH_ATTN_EXT 5693/5693), depth 8192,
`mtl-fa-check.ps1`, mean of 2 alternating rounds, t/s. "old tile" is `GGML_VK_XE1_FA_DEFAULT_TILE=1` (all prefill
tiles back, including the older q8_0 head size 256 one; the head size 512 token generation change stays):

| model | KV | pp512 old tile | pp512 new | tg32 old tile | tg32 new |
|---|---|---|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL | `-fa 1` f16 | 84.3 | 104.9 (+24%) | 11.79 | 11.99 |
| Gemma-4 26B-A4B UD-IQ4_NL | `-fa 1` q8_0 | 64.5 | 89.7 (+39%) | 12.76 | 12.60 |
| Qwen3.6-35B-A3B UD-IQ3_S | `-fa 1` f16 | 113.4 | 135.6 (+20%) | 18.37 | 17.83 |
| Qwen3.6-35B-A3B UD-IQ3_S | `-fa 1` q8_0 | 114.8 | 136.2 (+19%) | 18.25 | 18.49 |

`-fa 0` f16 at the same depth: Gemma-4 147.8 / 13.64, Qwen3.6 162.9 / 18.64. At depth 8192 the prefill without flash
attention is still faster on this GPU, and Gemma-4 token generation too.

### Flash attention token generation: row split and GQA fold (Meteor Lake)

`GGML_VK_PIPELINE_STATS` works with the Windows driver (VK_KHR_pipeline_executable_properties); it reports no SIMD
width or registers, but "Scratch Memory Size" shows register spills. Spilling shaders at the Gemma-4 / Qwen3.6 shapes:
head size 512 with 8 GQA rows for one token, 5.3 KB (f16) / 5.8 KB (q8_0) with row split 4; the q8_0 (integer dot)
prefill tiles, 4.4 KB (head size 256, 16 rows) and 3.4 KB (512, 8 rows). Lunar Lake runs the Intel kernels (`xe_fa`)
there, none of them spills.

Build 1f9f04f with a test patch (`igpu-probe-1126.ps1`, `igpu-probe-1127.ps1`), depth 16384, median of 3 (2 for the
last two tables) alternating rounds, t/s:

| tg32 at d16384 | old | new | |
|---|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL, `-fa 1` f16, head size 512 row split 4 -> 8 | 11.11 | 13.14 | +18% |
| same, q8_0 | 11.88 | 11.82 | no spill now, same speed |
| gpt-oss-20b UD-Q4_K_XL, `-fa 1` q8_0, GQA fold of 4 | 13.05 | 13.92 | +7% |
| same, f16 (not used) | 12.53 | 11.73 | -6% |

Rechecked on the committed build ef7d063 (`igpu-check-mtl.ps1`, 2026-12-01, Core Ultra 5 135H, driver 32.0.101.9028,
3 rounds, the new default always ran first): Gemma-4 `-fa 1` f16 12.24 vs 10.74 t/s with `GGML_VK_XE1_FA_DECODE_RS4=1`
(+14%, faster in every round), q8_0 11.83 vs 11.72; gpt-oss q8_0 14.42 vs 13.61 with `GGML_VK_XE1_FA_NO_GQA_FOLD=1`
(+6%, every round). `test-backend-ops -o FLASH_ATTN_EXT`: head size 512 148/148, head size 64 2057/2057.

Tried, not changed:
- Fewer rows for the q8_0 prefill tiles (no spills then): pp512 at d16384 Qwen3.6 99.6 -> 73.2 (8 rows) / 51.4 (4 rows),
  Gemma-4 61.2 -> 40.4 / 37.7. The spills cost less than the smaller tiles.
- The Xe core count (unknown to the backend on both iGPUs, which changes split_k guesses): 7 on Meteor Lake was 0-3%
  slower at depth 0 and 5% slower for tg at d16384; 8 on Lunar Lake within 1% everywhere.

Gemma-4 at d16384 with the new row split, pp512 / tg32: `-fa 0` f16 113.0 / 12.09, `-fa 1` f16 77.0 / 12.58,
`-fa 1` q8_0 65.5 / 11.72. Token generation is now on par with `-fa 0`, prefill is not, so `-fa 0` stays the advice.

### Flash attention vs `-fa 0` on Meteor Lake: per-call times and what was tried

`mtl-fa-probe.ps1` with a test patch (not committed), 73b37d9, Meteor Lake. `test-backend-ops perf`, model shapes
(2 KV heads x 8 for head size 256 / 512, 8 x 8 with sinks for 64), fastest of 2 rounds:

| head size | KV | 1 token f16/f16 | 1 token q8_0/q8_0 | 512 rows f16/f16 | 512 rows q8_0/q8_0 |
|---|---|---|---|---|---|
| 64 | 16384 | 693 us, 48 GB/s | 1,262 us, 14 GB/s | 278 ms, 0.49 TFLOPS | 350 ms, 0.39 TFLOPS |
| 256 | 16384 | 785 us, 43 GB/s | 766 us, 23 GB/s | 231 ms, 0.59 TFLOPS | 224 ms, 0.61 TFLOPS |
| 512 | 16384 | 1,637 us, 41 GB/s | 4,237 us, 8 GB/s | 698 ms, 0.39 TFLOPS | 994 ms, 0.28 TFLOPS |

The KQ product alone as one matmul (`MUL_MAT`, m = KV, n = 512, k = head size, 2 x 8 heads) runs at 1.5-1.6 TFLOPS
with f16 K, also with the row stride of the cache view. The flash attention shader reaches 0.3-0.6 TFLOPS in prefill;
that is why `-fa 0` is faster on this GPU, and closing the gap needs a new prefill kernel (not planned).

Tried, not changed:
- KQ from a q8_0 K cache through the integer dot product matmul (MMQ, DP4a): contiguous q8_0 K runs at 1.18-1.32
  TFLOPS, about 20% slower than the f16 matmul. The reduction is only one head long (256 / 512), too short for the
  integer path to pay off.
- Converting a q8_0 K/V cache to f16 before prefill flash attention (as other GPUs do; upstream keeps Intel Xe1 out,
  PR 25494). llama-bench d8192 pp512, 3 alternating rounds: Gemma-4 26B-A4B q8_0 94.1 -> 106.0 (f16 108.5,
  `-fa 0` 148.7), Qwen3.6-35B-A3B 142.4 -> 144.4 (f16 141.4, `-fa 0` 172.6). The isolated op was 0.94-1.13x.
  It only reaches the f16 cache, not `-fa 0`.
- The q8_0 decode at head size 512 reads 8 GB/s against 41 GB/s with f16 (K and V both slow). Gemma-4 tg32 at d8192
  costs 5% with a q8_0 cache (14.02 -> 13.29); not worked on.

### Token generation: host time and small ops (Lunar Lake)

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

### Ternary Q2_0 on Lunar Lake (Ternary Bonsai 2.5 27B)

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
model in the bandwidth table below (51-61%). gate/up/down (25 MB per call) reach 97-99 GB/s, the output layer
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

### Dense 27-31B models on Lunar Lake (Gemma-4 31B, Qwen3.8-27B)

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
| q8_0, `GGML_VK_XE_FA_NO_Q8_DECODE=1` (generic decode shader) | - | 2.97 |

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

#### Flash attention prefill: QK split (Lunar Lake)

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

### Long context prefill on Meteor Lake (flash attention)

Qwen3.6-35B-A3B UD-IQ3_S, pp512 at depth (`-d`), default `-ub 512`, 2 alternating runs (mean), build c271846 with a
test patch for the tile shape. Meteor Lake has no Intel flash attention kernels, so the generic scalar shader runs:

| Setting | d4096 | d16384 |
|---|---|---|
| `-fa 1`, q8_0/q8_0, old tile (8 rows, 128 threads) | 107.3 | 54.2 |
| `-fa 1`, q8_0/q8_0, new tile (16 rows, 256 threads) | 120.1 | 68.8 |
| `-fa 1`, f16 | 108.0 | 52.3 |
| `-fa 0`, f16 | 124.8 | 83.8 |

The new tile is slower for the f16 shader (`test-backend-ops perf`), so only the integer dot version uses it.
Without flash attention, with f16 K/V the KQ and KQV products are ordinary matmuls. In an earlier run of the release
build at the same depths, token generation (tg64) was also no slower with `-fa 0` and f16 K/V: 14.6/12.5 vs 12.6/12.2 t/s
for `-fa 1` q8_0. `-fa 0` with only K in q8_0 was slow for token generation (7.9/8.7 t/s).

### Token generation: memory bandwidth per layer and quant type

Bytes of weights read per call / GPU time per call, from `GGML_VK_PERF_LOGGER=1` tg64 profiles at depth 0
(`prof-tg.ps1`, 5 models). MoE rows count the experts used per token (8, gpt-oss 4). Meteor Lake: Core Ultra 5 135H,
driver 32.0.101.9028, build 9e1b619. Lunar Lake: Core Ultra 7 268V, driver 32.0.101.9028, build 963be5f. On Lunar
Lake every type runs MMVQ; on Meteor Lake the path is chosen per type (fp16 = dequantizing mat-vec).
Theoretical bandwidth: Meteor Lake DDR5-5600, 2 x 64 bit = 89.6 GB/s; Lunar Lake LPDDR5X-8533, 128 bit = 136.5 GB/s.
Rows marked "new" were measured after the profile run with the current defaults: Meteor Lake Q8_0 dense and MXFP4
MoE with MMVQ and the large workgroup (`mtl-q8.ps1`, build 80c94d5 + test patch), Lunar Lake IQ4_NL MoE down with
8 lanes x 4 rows (`lnl-iq4nl.ps1`).

| layer | type | m x k (model) | MB per call | Meteor GB/s (% of 89.6) | Lunar GB/s (% of 136.5) |
|---|---|---|---|---|---|
| output | q8_0 | 262144x2816 (Gemma-4) | 784 | 71 (79%) (MMVQ, new) | 104 (76%) |
| output | q8_0 | 201088x2880 (gpt-oss) | 615 | 71 (79%) (MMVQ, new) | 103 (75%) |
| output | q6_K | 248320x2048 (Qwen3.6 IQ3_S) | 417 | 68 (76%) (fp16) | 100 (73%) |
| output | q4_K | 248320x2048 (Qwen3.6 IQ2_XXS) | 286 | 73 (81%) | 91 (67%) |
| output | q6_K | 151936x2048 (Qwen3-Coder) | 255 | 68 (76%) (fp16) | 101 (74%) |
| projection | q8_0 | 8192x2816, 2816x8192 (Gemma-4) | 24.5 | 68-71 (76-79%) (MMVQ, new) | 97-99 (71-73%) |
| projection | q6_K | 8192x2048 (Qwen3.6 IQ3_S) | 13.8 | 61 (68%) (fp16) | 91 (67%) |
| projection | q8_0 | 4096x2816, 2816x4096 (Gemma-4) | 12.3 | 67-68 (75-76%) (MMVQ, new) | 94-96 (69-70%) |
| projection | q5_K | 8192x2048 (Qwen3.6 IQ2_XXS) | 11.5 | 66 (74%) | 83 (61%) |
| projection | q6_K | 2880x4096 (gpt-oss) | 9.7 | 58 (65%) (fp16) | 92 (67%) |
| projection | q5_0 | 4096x2880 (gpt-oss) | 8.1 | 54 (60%) (fp16) | 91 (67%) |
| projection | q6_K | 4096x2048, 2048x4096 (Qwen3.6, Qwen3-Coder) | 6.9 | 44-55 (49-61%) (fp16) | 75-89 (55-65%) |
| projection | q4_K | 2880x4096 (gpt-oss) | 6.6 | 64 (71%) | 85 (62%) |
| projection | q8_0 | 2112x2816, 2048x2816 (Gemma-4) | 6.1-6.3 | 65-67 (73-75%) (MMVQ, new) | 91-92 (67%) |
| projection | q5_K | 4096x2048, 2048x4096 (Qwen3.6 IQ2_XXS) | 5.8 | 45-54 (50-60%) | 77-84 (56-62%) |
| projection | q4_K | 4096x2048, 2048x4096 (Qwen3-Coder) | 4.7 | 63-65 (70-73%) | 75-83 (55-61%) |
| small | q8_0 / q5_0 | 512x2880 (gpt-oss) | 1.0-1.6 | 41-44 (46-49%) q5_0 fp16, 51 (57%) q8_0 MMVQ new | 54-66 (40-48%) |
| small | q6_K / q5_K / q4_K | 512x2048, 2048x512 | 0.6-0.9 | 30-40 (33-45%) | 38-49 (28-36%) |
| router | f32 | 128-256 x 2048-2816 | 1.0-2.1 | 51-61 (57-68%) | 73-78 (53-57%) |
| MoE gate+up / down | mxfp4 | 2880x2880 x4 (gpt-oss) | 17.6 | 49 (55%) (MMVQ, new) | 70 (51%) |
| MoE gate / up | iq3_s | 1408x2816 x8 (Gemma-4) | 13.6 | 37 (41%) (fp16) | 64 (47%) |
| MoE down | iq4_nl | 2816x704 x8 (Gemma-4) | 8.9 | 40 (45%) (fp16) | 68 (50%) (new) |
| MoE down | q4_K | 2048x768 x8 (Qwen3-Coder) | 7.1 | 60 (67%) | 82 (60%) |
| MoE down | q3_K | 2048x768 x8 (Qwen3-Coder) | 5.4 | 41 (46%) | 67 (49%) |
| MoE gate / up | q2_K | 768x2048 x8 (Qwen3-Coder) | 4.1 | 59 (66%) | 76 (56%) |
| MoE down | iq3_s | 2048x512 x8 (Qwen3.6 IQ3_S) | 3.6 | 33 (37%) | 58 (42%) |
| MoE gate / up | iq2_s | 512x2048 x8 (Qwen3.6 IQ3_S) | 2.7 | 35 (39%) | 55 (40%) |
| MoE down | iq2_s | 2048x512 x8 (Qwen3.6 IQ2_XXS) | 2.7 | 36 (40%) | 50 (37%) |
| MoE gate / up | iq2_xxs | 512x2048 x8 (Qwen3.6 IQ2_XXS) | 2.2 | 32 (36%) | 54 (40%) |

All mat-vecs together, per token, from the profile run (before the "new" rows above):

| model | Meteor GB/s (% of 89.6) | Lunar GB/s (% of 136.5) |
|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 49 (55%), 77% of GPU time | 70 (51%), 81% of GPU time |
| Qwen3.6-35B-A3B UD-IQ3_S | 49 (55%), 81% of GPU time | 74 (54%), 83% of GPU time |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 56 (62%), 80% of GPU time | 78 (57%), 84% of GPU time |
| Gemma-4 26B-A4B UD-IQ4_NL | 55 (61%), 87% of GPU time | 83 (61%), 88% of GPU time |
| gpt-oss-20b UD-Q4_K_XL | 51 (57%), 95% of GPU time | 79 (58%), 94% of GPU time |

- Share of the theoretical bandwidth: the largest reads (output layers, 255-784 MB) reach 76-81% on Meteor Lake and
  73-76% on Lunar Lake, which is about the practical ceiling of a mat-vec here. Projections of 6-25 MB reach 60-79% /
  61-73%, small MoE experts (2-4 MB) 36-46% / 37-49%. Whole tokens average 55-62% / 51-61% of the theoretical bandwidth.
- Size decides more than the type: the large output matrices reach about 70 GB/s on Meteor Lake and about 100 GB/s on
  Lunar Lake, matrices under 1 MB and small MoE experts drop to 30-40 / 40-55 GB/s.
- At similar sizes the IQ types (iq2_s, iq2_xxs, iq3_s) are slower than K-quants (q2_K, q4_K) on both machines.
- Lowest for their size: Meteor Lake mxfp4 (44 GB/s at 17.6 MB, 58% of gpt-oss token time; MMVQ with the large
  workgroup is now the default there, +7% tg) and iq3_s at k=2816 (fp16
  path, MMVQ was slower there); Lunar Lake iq4_nl MoE down (44 GB/s at 8.9 MB, 13% of Gemma-4 token time).

### What the profiles say (Lunar Lake, tg)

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

### Knobs for experiments (Vulkan, MMVQ)

- `GGML_VK_FORCE_MMVQ=1` / `GGML_VK_DISABLE_MMVQ=1`: always / never use the integer dot mat-vec path
- `GGML_VK_XE2_MMVQ_LEGACY=1`: upstream MMVQ selection and launch shapes on Xe2
- `GGML_VK_MMVQ_ROWS`, `GGML_VK_MMVQ_ID_ROWS`: rows per workgroup, e.g. `4` or `q3_K=4,iq3_s=16`
- `GGML_VK_MMVQ_WG`, `GGML_VK_MMVQ_ID_WG`: `subgroup` or `large`, same syntax
- `GGML_VK_MMVQ_LANES`, `GGML_VK_MMVQ_ID_LANES`: lanes per row in the single-subgroup MMVQ shader, e.g. `iq3_s=4`
  (default: the whole subgroup works on one row, except IQ3_S and IQ4_NL MoE on Xe2 which use 8; `iq3_s=16` turns that off).
  Needs subgroup shuffle; lanes x values per lane must be a multiple of 32, other values are ignored.
- `GGML_VK_MMVQ_SG`: subgroup size for the MMVQ pipelines (Intel), e.g. `16`
- `GGML_VK_MMVQ_DEBUG=1`: log once per shape whether a mat-vec took the MMVQ path and why
- `GGML_VK_XE1_MMVQ_LEGACY=1`: upstream MMVQ selection on Xe-LPG iGPUs with the Windows driver (fp16 for every type,
  also no large workgroup for MXFP4 MoE and dense Q8_0 / Q6_K)

### Knobs for experiments (Vulkan, MMQ / prefill, GPUs without matrix cores)

- `GGML_VK_WT_<NAME>="BLOCK,BM,BN,BK,WM,WN,WMITER,TM,TN,TK,WARP"`: matmul warptile, `NAME` one of `L M S`, `L_MMQ M_MMQ`,
  `L_INT M_INT`, `L_INT_K M_INT_K`, and for MoE `ID_L ID_M MMQID_L MMQID_M ID_INT_L ID_INT_M ID_INT_K_L ID_INT_K_M`.
  BM/BN must stay the same; invalid shapes are ignored with a warning. `GGML_VK_WT_PRINT=1` prints the tiles in use.
- `GGML_VK_MMQID_K_SG=<n>`: subgroup size of the MoE integer dot matmul for the K-quants and IQ1-IQ3 (default: 8 on
  Xe-LPG iGPUs, 16 elsewhere)
- `GGML_VK_MMQ_IL=0` / `=1`: interleaved DP4a chains in the dense Q8_0 integer dot matmul off / on (default: on for
  Xe-LPG iGPUs only)
- `GGML_VK_SUBGROUP_OVERRIDE="matmul=16,!iq3_s_q8_1=8"`: subgroup size by pipeline name substring; `!` also replaces a
  size the backend already pins. Check results with `test-backend-ops` under the same setting.
- `GGML_VK_XE_FA_NO_Q8_DECODE=1`: token generation with a q8_0 KV cache does not use the Intel flash attention decode kernels (old behavior)
- `GGML_VK_XE1_FA_DECODE_WG128=1`: Xe-LPG, token generation keeps 128 threads per workgroup in the generic flash attention shader (old behavior)
- `GGML_VK_XE1_FA_DEFAULT_TILE=1`: Xe-LPG, the generic flash attention shader keeps the default prefill tiles (head size 256 and 512, old behavior)
- `GGML_VK_XE1_FA_DECODE_RS4=1`: Xe-LPG, token generation with head size 512 keeps row split 4 (old behavior)
- `GGML_VK_XE1_FA_NO_GQA_FOLD=1`: Xe-LPG, a quantized K cache with more GQA heads than tile rows runs without GQA (old behavior)
- `GGML_VK_XE2_FA_PH2_OLD_SHAPE=1`: Xe2, the flash attention decode phase 2 keeps blocks of 256 cells and 16 output columns for head size >= 256 (old behavior)
- `GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1`: Xe2, the flash attention prefill kernel computes QK on rows / 16 subgroups for head size 256 / 512 (old behavior)
- `GGML_VK_XE_FA_NO_DEQUANT=1`: a quantized KV cache converted to f16 for prefill does not use the Intel flash attention kernels (old behavior)
- `GGML_VK_GDN_TB=N`: Gated DeltaNet (Intel variant) tokens per shared memory block for calls of up to 1024 tokens (Xe2 default 8, others 1)
- `GGML_VK_MMVQ_IQ_SHMEM=1`: IQ2/IQ3 MMVQ copy the (bit-packed) grid table into shared memory per workgroup instead of reading it from a storage buffer

PowerShell keeps environment variables for the whole session: remove them (`Remove-Item Env:NAME`) before
measuring a baseline.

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
- Meteor Lake, flash attention: off (`-fa 0`, f16 cache) is faster for Qwen3.6 and Gemma-4 at every depth measured;
  on for gpt-oss prefill. llama.cpp turns flash attention on by default, so pass `-fa 0` for the first two.
  `mtl-fa-depth.ps1`, build a6e6b61, one run each, t/s (fa0 f16 / fa1 f16 / fa1 q8_0):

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
  token generation f16 29.0 / q8_0 27.2 t/s (before: 167 and 23.2). Meteor Lake (no Intel flash attention kernels
  there): see above, `-fa 0` with an f16 cache is usually the faster choice. f16 is still slightly faster on Lunar Lake; with few
  attention layers (Qwen3.6: 10 of 40) the f16 cache is small, e.g. about 670 MB at 32k context.
- Ternary Bonsai 2.5 27B (Q2_0): use the `-mtp` file with `--spec-type draft-mtp --spec-draft-n-min 0
  --spec-draft-n-max 7 --spec-draft-p-min 0.6` and Prism's sampling, `--temp 1.0 --top-k 20 --top-p 0.95`, plus
  `--presence-penalty 1.0`. Lunar Lake 21.9 t/s against 11.7 without MTP (see "Ternary Q2_0 on Lunar Lake").
  The f16 cache is about 64 KB per token (16 attention layers), 2 GB at 32k context.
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

On GPUs with matrix cores (e.g. Lunar Lake / Xe2) upstream uses a different matmul path, so the new MMQ shaders are
not used there. Set `GGML_VK_DISABLE_COOPMAT=1` to exercise them anyway.

### MTP verification and KLD checks (Lunar Lake)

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

## Roadmap

- Qwen3.5/3.6: the new recurrent state is still written to the op output and then copied into the cache (`CPY`),
  about 0.6-0.8 ms per token on Lunar Lake. Writing it straight into the cache needs a change to the op.
- IQ2_S / IQ3_S expert mat-vecs: issue the next grid index load before the current grid lookup, to break the chain
  of dependent loads (the largest part of the decode cost in the probe above). Upper bound about 1.5% of tg on Lunar Lake
  (IQ2_S gate/up 50 us per call at 4 rows, about 44 us with no decode at all).
- Token generation: the small ops cost 2.5-4 us each (see "Token generation: host time and small ops"). Fusing the
  Gated DeltaNet gate ops (SCALE, SIGMOID, SOFTPLUS_MUL; about 150 calls per token in Qwen3.6) would save about
  0.5 ms per token (1-2%). Not started.
- After the rebase onto upstream 441d045 (2026-12-01): upstream #29791 applies the weight scales on Vulkan, so
  Gemma-4's MoE down experts run on the GPU again (the issue under "Lunar Lake: upstream vs this fork"). The fork's
  MMVQ lane split (default for IQ3_S / IQ4_NL MoE on Xe2, e.g. Gemma-4 26B-A4B down) now applies the scale as well.
  Upstream vs this fork after this rebase is not measured yet.
- After the rebase onto upstream ee46715 (2026-12-03): upstream #32915 keeps the IQ1/IQ2/IQ3 grid tables in one
  device buffer (`vk_iq_grids`). The fork's MMVQ grid buffer variants now bind the range of that buffer that holds
  their table, instead of five buffers of their own. Lunar Lake, `bench-compare.ps1`, 3 alternating rounds, fork
  before (09ffbd4) vs after (401e68f): Qwen3.6-35B-A3B UD-IQ3_S pp512 614 -> 653 (1.06x), pp512 at depth 16384
  456 -> 487 (1.07x), all tg128 and the other models within 3%.
- Cherry-picked from upstream on top of ee46715 (2026-12-05): Qwen4 support (#33626) and the MSVC build fix for
  `tests/test-jinja.cpp` (#33587). Both came back with the next rebase.
- After the rebase onto upstream 4066b9d (2026-12-06): upstream #31022 unpacks the K-quant and i-quant blocks of a
  row once and reuses them for every column of the MMVQ (hoisted `a_tile`). The fork's lane split passes its row
  step through it. IQ4_NL and the fork's IQ2 / IQ3 MMVQ types have their own `mmvq_dot_product` without an `a_tile`
  and stay on the per-column path (`MMVQ_INLINE_DOT`). `test-backend-ops` passes on Lunar Lake and Meteor Lake; a
  wrong row step in the hoisted loop fails the q4_K tests on Lunar Lake (Meteor Lake runs the K-quant MMVQ with one
  row per workgroup, where the row step is not used). `bench-compare.ps1`, fork before (530fdd3) vs after (c64773d),
  3 alternating rounds: Lunar Lake 0.99-1.02x for all models (Qwen3-Coder UD-Q2_K_XL tg128 45.4 -> 45.8), Meteor
  Lake 0.94-1.05x with the usual heat noise (Qwen3-Coder tg128 31.5 -> 31.7).
- Meteor Lake: IQ2_XS / IQ3_XXS MMVQ not measured (off by default there, `GGML_VK_FORCE_MMVQ=1`). IQ2_XXS is on:
  Qwen3.6-35B-A3B UD-IQ2_XXS tg128 18.55 (fp16 for IQ2_XXS) vs 19.70 t/s (MMVQ forced), 4 alternating rounds, f32e39e.
- Lunar Lake: the phase 2 shape of the flash attention decode costs Qwen3.6-35B-A3B about 0.8% at depth 12288
  (see "Dense 27-31B models"), probably too few workgroups with 2 KV heads. Choosing the shape by KV heads x head size
  needs a second phase 2 pipeline chosen at dispatch; not planned unless a model loses more.
- Meteor Lake: Q2_0 MMVQ not measured (fp16 path by default; `q2_0-probe.ps1` compares it with `GGML_VK_FORCE_MMVQ=1`).

### Not planned

- Gated DeltaNet prefill with more than 1024 tokens per call: 8 tokens per block is slower there (Lunar Lake), the
  cause is not known. Such calls keep 1 token per block. Only `-ub` above 1024 hits it, and `-ub 2048` is slower than
  `-ub 1024` even with 1 token per block, so there is little to gain.

- Repacking IQ2/IQ3 blocks at load time into an MMVQ-friendly layout (e.g. the 10-bit IQ2_S grid index in one word
  instead of split over `qs` and `qh`). The Vulkan backend has no repack buffer type, so it would touch tensor upload and
  read-back, size computation, the mmap path and every other shader that reads these blocks, and make rebases harder.
  It only removes the index assembly (about 8 us of 60 per IQ2_S gate/up call in the probe), inside the same
  1.5% upper bound as above.
- Int8 XMX (coopmat int8, 8x16x32 on Xe2) for MMQ prefill on Lunar Lake.
  - Tried: the int8 coopmat MMQ shader that upstream uses on RDNA3/RDNA4, enabled for Xe2 (Q4_0, Q4_1, Q5_0, Q5_1,
    Q8_0, IQ4_NL, IQ4_XS, MXFP4, Q4_K, Q5_K; types with a scale per 16 values cannot use K=32). Results were correct
    with the interleaved accumulator layout.
  - Measured (best large tile, 128x128): slower than the FP16 coopmat path in every case. `test-backend-ops perf`
    MUL_MAT 4096x512x14336 18-41% slower, MUL_MAT_ID 768x512x2048 21-42% slower; pp512 Gemma-4 26B-A4B UD-IQ4_NL
    796 -> 671 t/s, gpt-oss-20b UD-Q4_K_XL 959 -> 696 t/s.
  - Why: the shader takes the integer result out of the matrix every 32 values of K to apply the block scales, while
    the FP16 path keeps accumulating inside XMX; on Xe2 this costs more than the 2x int8 rate gains. The B side also
    needs an extra quantize pass to q8_1.
- Fusing the MoE gate and up mat-vecs (and the GLU) on Lunar Lake.
  - Tried: the same Qwen3.6-35B-A3B UD-IQ3_S GGUF with `ffn_gate_exps` and `ffn_up_exps` merged into
    `ffn_gate_up_exps` (rows joined per expert, no requantization), which llama.cpp already loads as one MUL_MAT_ID.
  - Measured (3 alternating rounds against the original file): pp512 +0.8%, tg128 +0.3%, tg128 at depth 4096 +0.7%,
    all within noise. The estimate from per-op times had been +2.5-3%.
  - Why: the per-op times come from the perf logger, which runs ops one after another. In normal runs gate and up do
    not depend on each other and are dispatched without a barrier, so they already overlap on the GPU. Moving the GLU
    into the shader would save at most its 1-2% of the time.

## Keeping up with upstream

```
git fetch upstream
git rebase upstream/master
```
