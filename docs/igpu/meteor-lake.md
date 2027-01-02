# Meteor Lake (Xe-LPG): measurements

[Back to README-igpu.md](../../README-igpu.md)

Core Ultra 5 135H, Arc Graphics (Xe-LPG, no matrix cores, DP4a). Prefill, token generation and flash attention, oldest experiments further down in each section.

## Prefill, Meteor Lake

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

MoE BK_STEP 2 for Q2_K / Q3_K (December 2026). The MoE integer dot shader loads one K block per shared memory step
(BK_STEP 1, upstream); now a spec constant (`MMQID_BK_STEP`), 2 for Q2_K and Q3_K on Xe-LPG (`GGML_VK_MMQID_BK=n`
sets all types). Scratch at subgroup 8: Q2_K 864 -> 384 bytes, Q3_K 384 -> 0. `mtl-mmqid-bk.ps1`, `-fa 0 -r 2`,
`-ub` = p, 3 alternating rounds, t/s:

| Model | test | BK 1 (before) | default (Q2_K / Q3_K at 2) | BK 2 for all types |
|---|---|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | pp512 | 272.7 [273.6, 260.8, 272.7] | 293.9 [293.9, 298.8, 274.4] (+7.8%) | 287.5 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | pp2048 | 209.6 [209.6, 215.5, 177.8] | 216.4 [217.7, 216.4, 212.6] (+3.2%) | 217.4 |
| Qwen3.6-35B-A3B UD-IQ3_S | pp512 | 265.8 | 261.5 (not affected) | 203.3 (-24%) |
| Qwen3.6-35B-A3B UD-IQ3_S | pp2048 | 287.1 | 291.4 (not affected) | 246.6 (-14%) |

BK 2 for the IQ types is slower, so only Q2_K / Q3_K. test-backend-ops MUL_MAT_ID 397/397 on Meteor Lake with the
default, BK 2 and BK 4; on lavapipe (integer dot test hack) 293/293 with BK 1 / 2 / 4, and a broken A offset failed
22 of 34 Q2_K / Q3_K tests with BK 2.

MoE Q2_K register matmul (`mul_mmq_reg_id.comp`, December 2026, on by default on Xe-LPG, `GGML_VK_MMQID_REG=0`
turns it off). The dense Q8_0 register kernel for MUL_MAT_ID: count_experts builds the row map with tiles of 16 rows
(token, slot) of one expert, a subgroup of 16 lanes takes one tile, each lane holds the Q8_1 activations of one row
and one output row of the expert, and the activations go over the subgroup with constant-index broadcasts. The
weights are read in place (Q2_K: 84-byte blocks as uints, 21 loads per 256 values), not converted: at 512 tokens
almost every expert is used, so a conversion would rewrite all expert weights per matmul (Qwen3-Coder: about 600 MB
of int8 per layer). Scales and mins per 16 values stay integer, the per-16 sums of the activations for the mins are
computed by the lane that owns the row and broadcast. Qwen3-Coder-30B-A3B UD-Q2_K_XL (gate/up are q2_K; down is
q3_K and stays on MMQ), -fa 0, `mtl-moe-reg*.ps1`:

| setting | q2_K TOPS `-ub 512` | q2_K TOPS `-ub 2048` | MUL_MAT_ID ms `-ub 512` | pp512 | pp2048 |
|---|---|---|---|---|---|
| MMQ | 1.65-1.71 | 2.05-2.12 | 8,795 / 9,038 | 281.9 | 213.8 |
| 1 row per lane, 4 subgroups per workgroup | **3.46-3.52** | **4.18-4.22** | 5,875 / 5,902 | **354.6** (+26%) | **238.0** (+11%) |
| 1 row, 1 subgroup | 2.29-3.00 | 2.05-2.09 | | 319.0 | 200.0 |
| 2 rows per lane | 0.30-0.39 | 0.30-0.39 | | 108-113 | 85-101 |
| 1 row, one block per iteration, not unrolled | 2.51-2.76 | 2.44-3.81 | | 301-317 | 216-233 |

(pp median of 3 alternating rounds, `-ub` = p; TOPS from the perf logger, 2 rounds; the "1 row, 1 subgroup" and "2
rows" rows from the first round on 7e0c68a2c, the rest on 6c9a165d5.) The unrolled kernel spills 896 B at 1 row and 6 KB at 2 rows (4730 and
7141 instructions); the not unrolled one has no spill (879 instructions) and is still slower, so the spill is not
what limits it. test-backend-ops perf, 128 experts / 8 used, q2_K 768 x 2048: 1.21 -> 2.93 TOPS at 512 tokens,
1.82 -> 3.31 at 2048. test-backend-ops MUL_MAT_ID q2_K 17/17 with every setting on Meteor Lake (with 3 local cases:
128 experts, broadcast b with M = 200, 300 tokens on 4 experts); on lavapipe (integer dot test hack, subgroup 16)
17/17, and mins off by 10% failed 13 of 17.

Tried for the MoE register matmul, not changed (Qwen3-Coder, `mtl-moe-q3k.ps1`, `mtl-moe-shmem.ps1`, perf logger 2
rounds, pp median of 3):

- Q3_K (down) on the register kernel: 110-byte blocks are only 2-byte aligned, read as 4 bytes from two uints;
  value = qs bits | hmask bit << 2, dot - 4 * sum(a). 2.8 KB spill (about 3990 instructions), with hmask held per
  256 values or reloaded per 32. q3_K 1.33-1.34 TOPS at `-ub 512` (MMQ 1.59-1.60), 1.81-1.82 at 2048 (MMQ
  2.14-2.22); 1 subgroup per workgroup 0.58-0.83. pp512 347.0-350.0 vs 360.3, pp2048 243.5-245.5 vs 250.1.
- Weights through shared memory: per 256 values the workgroup loads its 64 rows' blocks with consecutive threads on
  consecutive words, then each lane reads its row from there (Q3_K with the 2-byte shift done in shared memory).
  Spill 896 -> 1088 B (Q2_K), 2784 -> 5088 B (Q3_K). q2_K 3.39-3.69 -> 1.78-2.19 TOPS at `-ub 512`, 4.26-4.33 ->
  2.12-2.53 at 2048; pp512 355.6 -> 312.4, pp2048 253.6 -> 223.2. Each lane's own row stays in the cache, so the
  scattered 4-byte loads are not the limit here (unlike the 2-byte loads of dense Q8_0); the barriers, the shared
  memory reads and the registers cost more.

With the not unrolled variant (no spill, slower) this points at the arithmetic: at 1 row per lane each broadcast
activation feeds one DP4a, and the scales and mins per 16 values add work per token.

Less work per token (`mtl-moe-fold.ps1`, now the default): tiles of 8 rows instead of 16 (an expert gets about 32
rows at 512 tokens, its last tile was half empty on average and its rows computed twice), the unused rows of a tile
skipped (`if (J < ne1)`, uniform per tile), and the Q2_K scales (0..15) multiplied into the packed 2-bit values (max
45 per byte, no carry): one DP4a sum per 32 values instead of two halves times their scales. 4731 -> 2513
instructions, 896 B -> no spill. q2_K at `-ub 512` (perf logger, round 2; round 1 of the old kernel ran cold at
2.56): 3.55 -> 3.99 TOPS, 2,729 -> 2,429 ms; at 2048 4.01-4.11 -> 4.00-4.47; test-backend-ops perf 2.92 -> 3.16
TOPS at 512 tokens, 3.38 -> 3.41 at 2048. t/s within noise (pp512 350.7 vs 345.5, pp2048 233.7 vs 242.3). Skipping
alone added instructions (5148) and was slower; with 16-row tiles skip + fold had 352 B spill and 3.17-3.61 TOPS.
2 rows per lane still spill (3 KB with 8-row tiles, 4.4 KB with 16) and drop to 0.4-1.2 TOPS. MUL_MAT_ID q2_K 17/17
on Meteor Lake; lavapipe 17/17, the second half scaled by the first half's scale fails 13.

Q3_K (down) on the register kernel, now the default (`mtl-moe-q3k-t8.ps1`). The MoE MMQ for Q3_K has no spill
already (BK_STEP 2, subgroup 8), so there was nothing to trim there. The register kernel from the first Q3_K try
(2-byte aligned 110-byte blocks read from two uints, value = qs bits | hmask bit << 2, dot - 4 * sum(a)) with 8-row
tiles and skipped rows: 3986 -> 2614 instructions, spill 2.8 KB -> 224 B. The scales cannot be folded (values -4..3
times scales -32..31 do not fit in int8). q3_K in Qwen3-Coder (perf logger, 2 rounds), MMQ -> register kernel with
4 subgroups per workgroup: `-ub 512` 1.43-1.52 -> 1.62-1.84 TOPS (2,568 / 2,731 -> 2,127 / 2,415 ms), `-ub 2048`
1.86-1.91 -> 1.99-2.00 (2,045 / 2,102 -> 1,956 / 1,968 ms). test-backend-ops perf, 128 experts / 8 used:
2048 x 768 1.24 -> 1.40 at 512 tokens, 1.89 -> 1.80 at 2048; 768 x 2048 1.26 -> 1.64 at 512. 2 subgroups 1.55-1.70,
1 subgroup 1.00-1.34. t/s within noise (pp512 339.3 vs 335.6, pp2048 227.5 vs 235.0). MUL_MAT_ID q3_K 23/23 on Meteor
Lake (3 local cases added); lavapipe 23/23, a wrong hmask bit or a broken 2-byte aligned load fails 15.

MoE IQ2_S / IQ3_S on the register kernel, tried and not kept (`mtl-moe-iq-reg.ps1`, 6ee96facd + patch, early pool
4096 MB, `-fa 1`, perf logger). Read in place like Q2_K / Q3_K (82- and 110-byte blocks); per 32 values 4 (IQ2_S, 8
values each) or 8 (IQ3_S, 4 each) grid lookups, signs applied as int8 (-g = ~g + 1 per byte), IQ2_S with the two
16-value halves summed separately; grid copied into shared memory at the start (iq2s 8 KB, iq3s 2 KB) or read from
the grid buffer. 1855 / 1783 instructions, no spill. MMQ -> register (shared grid):

| op | `-ub 512` | `-ub 2048` |
|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S, iq2_s m=512 k=2048 (gate/up) | 0.76 -> 0.80 TOPS | 1.30 -> 1.27 |
| Qwen3.6-35B-A3B UD-IQ3_S, iq3_s m=2048 k=512 (down) | 0.85 -> 0.69 | 1.37 -> 1.13 |
| Gemma-4 26B-A4B UD-IQ4_NL, iq3_s m=1408 k=2816 (gate/up) | 1.59 -> 0.94 | 2.08 -> 0.97 |

t/s (median of 3 alternating rounds): Qwen3.6 UD-IQ3_S -5% / -11% (pp512 / pp2048 `-ub 2048`), Gemma-4 -23% / -17%,
Qwen3.6 UD-IQ2_XXS (iq2_s down only) +5% / -6%; reading the grid from the buffer was slower still. Each lane decodes
its row for a tile of only 8 tokens, while MMQ decodes into shared memory once and reuses it for up to 64 tokens; for
Q2_K the decode is a few shifts, for the IQ types the grid lookups and signs cost more than the DP4a they feed.
lavapipe MUL_MAT_ID iq2_s 8/8, iq3_s 27/27, deliberate errors failed 5 / 17. To get the IQ types faster, the decode
has to be shared by more tokens (wider tiles, or weights converted to int8 first like the dense path).

MoE IQ2_S / IQ3_S converted to int8 first, kept for 1536 tokens and more (`mtl-moe-iq-w8*.ps1`, early pool 4096 MB,
`-fa 1`). `cvt_iq_w8.comp` writes the grid values with their signs as int8 in the 16-row layout of the dense register
matmul, and per 32 values one uint (dd as f16 and the two 4-bit scales, the kernel rebuilds dd * (2s + 1) exactly):
1.125 bytes per weight. `mul_mmq_reg_id_w8` then runs the MoE register kernel on it (8-row tiles, 417 instructions,
no spill). Every matmul converts again, as many experts at a time as fit in `GGML_VK_MMQID_W8_MB` (256: Qwen3.6 2
steps, Gemma-4 iq3_s 3); tiles of the other experts return at once. Per op (perf logger, the conversion is w8 minus
w8 without it):

| op | MMQ | w8 matmul only | conversion |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S iq2_s m=512 k=2048, pp512 | 8.4 ms | 2.6 ms (3.2 TOPS) | 7.8 ms |
| same, pp2048 `-ub 2048` | 20.3 ms | 7.6 ms (4.0-4.5 TOPS) | 7.4 ms |
| Gemma-4 26B-A4B UD-IQ4_NL iq3_s m=1408 k=2816, pp512 | 22.5 ms | 7.8 ms (3.6-4.2 TOPS) | 15.0 ms |
| same, pp2048 `-ub 2048` | 61.0 ms | 32.6 ms (4.0-4.3 TOPS) | 12.0 ms |

The conversion runs at 51-66 GB/s, as fast as the other bandwidth-bound kernels on this GPU, and costs the same for
any number of tokens. The first version (two f32 scales, 16-bit reads, grid from the buffer) took 10-19 ms at about
42 GB/s. t/s, 5 alternating rounds, w8 forced from 0 tokens (`-ub` = p):

| model | pp512 | pp1024 | pp2048 |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 311.9 -> 267.3 (-14%) | 379.7 -> 370.1 (-2.5%) | 402.8 -> 439.9 (+9.2%) |
| Gemma-4 26B-A4B UD-IQ4_NL | 341.4 -> 316.7 (-7.2%) | 349.6 -> 361.2 (+3.3%) | 330.4 -> 359.9 (+8.9%) |
| Qwen3.6-35B-A3B UD-IQ2_XXS (iq2_s down only) | 346.7 -> 328.4 (-5.3%) | 409.1 -> 398.2 (-2.7%) | 424.0 -> 423.2 (0%) |

In steps of 256 MB was as fast as all experts at once (1024 MB: Qwen3.6 pp2048 +5.2%, Gemma-4 +6.2%), so the default
cap stays 256 MB. Break-even is near 1024 tokens, so `GGML_VK_MMQID_W8_MIN_TOKENS` defaulted to 1536 (now 48 rows, see MXFP4 below): with the default
`-ub 512` nothing changes, the gain needs `-ub 2048` (see README-igpu.md, MoE models). Perplexity Qwen3.6 UD-IQ3_S
4 x 512: 6.8816 MMQ, 6.8455 w8. lavapipe: MUL_MAT_ID iq2_s 8/8, iq3_s 27/27 with 1, 2, 4 experts per step and all at
once (test build with the cap in KB); a wrong shift of a 2-byte aligned block, one scale for both halves, and no
expert offset in steps fail.

MoE MXFP4 (gpt-oss) on the same path (`mtl-mxfp4-w8.ps1`, gpt-oss-20b UD-Q4_K_XL: 32 experts, 4 used, m=2880
k=2880). E2M1 doubled is 0, 1, 2, 3, 4, 6, 8, 12 with a sign, so `cvt_mxfp4_w8.comp` writes it as int8 (exact) and
e8m0 / 2 as an f32 scale per 32 values (f16 does not cover the e8m0 range); `mul_mmq_reg_id_w8f` is the W8 kernel
with that scale (417 instructions, no spill; converter 855 instructions, 2240 bytes shared, no spill). The 17-byte
blocks are 1-byte aligned: each row's 8 blocks per step are read as aligned words into shared memory and shifted.
t/s, 5 alternating rounds, int8 forced (`-ub` = p, `-fa 1`, early pool):

| gpt-oss-20b UD-Q4_K_XL | rows per expert | MMQ | int8 |
|---|---|---|---|
| pp128 | 16 | 202.1 | 147.9 (-27%) |
| pp256 | 32 | 271.2 | 240.9 (-11%) |
| pp512 | 64 | 311.4 | 328.8 (+5.6%) |
| pp1024 | 128 | 376.4 | 430.6 (+14%) |
| pp2048 | 256 | 365.5 | 442.3 (+21%) |

The conversion costs per weight and the matmul saves per row of an expert, so the threshold is now the mean rows per
expert, tokens * used / experts (`GGML_VK_MMQID_W8_MIN_ROWS`, default 48), not tokens: gpt-oss breaks even between 32
and 64 rows, IQ2_S / IQ3_S near 32-64 (Qwen3.6 1024 tokens = 32 rows, Gemma-4 1024 tokens = 64). Qwen3.6 keeps 1536
tokens; Gemma-4 26B-A4B UD-IQ4_NL now converts from 768 tokens: pp1024 `-ub 1024` 398.2 -> 430.0 (+8.0%). The perf
logger's MUL_MAT_ID times did not match wall time here (pp512: int8 slower per op, faster in t/s). lavapipe:
MUL_MAT_ID mxfp4 / iq2_s / iq3_s 134/134 (local gpt-oss shapes k=2880 with 8 experts), 1, 2 and all experts per step;
a wrong table entry fails 51 cases, no byte shift fails the k=2880 cases; the table compared offline with
kvalues_mxfp4 for all 65536 4-code words and the scale for every exponent: 0 errors.

MoE IQ4_NL on the same path, tried and not kept (`mtl-moe-iq4nl-w8.ps1`, Gemma-4 26B-A4B UD-IQ4_NL, iq4_nl down m=2816
k=704, both sides with iq3_s on w8). The table values fit int8 and d is the scale, so only a converter was added
(32-value blocks, 413 instructions). Per op (perf logger): pp512 10.4 -> 14.2 ms, pp2048 30.7 -> 30.8 ms (MMQ 2.1
TOPS); t/s -3.4% / -2.1% / +0.6% at pp512 / pp1024 / pp2048. With k=704 a tile has only 22 steps of 32 values, so the
register kernel does little work per tile, while MMQ is already at 2.1 TOPS here. MoE IQ2_XXS (Qwen3.6 UD-IQ2_XXS
gate/up, MMQ 2.4 TOPS at pp2048) is not tried: the estimate is the same time as MMQ.

KLD check of the register matmuls against the CPU (`mtl-kld-reg.ps1`): base logits from the CPU (`-ngl 0
--no-op-offload`, `-ub 512`), README-igpu.md and docs/igpu joined, `-c 512 --chunks 20`, `-fa 1`, early pool 4096 MB.
Vulkan MMQ = `GGML_VK_MMQ_REG=0 GGML_VK_MMQID_REG=0`, Vulkan reg = default (dense Q8_0 / Q4_K / Q5_K / Q6_K and MoE
Q2_K / Q3_K on the register matmul). Mean KLD / same top:

| model | CPU `-ub 256` (noise floor) | Vulkan MMQ | Vulkan reg |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 0.01105 / 94.45% | 0.01217 / 94.16% | 0.01194 / 94.49% |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.00615 / 96.02% | 0.00561 / 95.92% | 0.00578 / 96.06% |
| gpt-oss-20b UD-Q4_K_XL | 0.00000 / 100% | 0.00363 / 96.94% | 0.00399 / 97.06% |

The register matmuls are as close to the CPU as MMQ (KLD within 1-2 standard errors, same top within 0.3 points),
so the perplexity moves seen before (Q6_K: 6.5809 MMQ, 6.6038 register on 4 x 512) are float order. Gemma-4 26B-A4B
UD-IQ4_NL is left out (PPL about 590 on this text, CPU `-ub 256` vs `-ub 512` already KLD 0.31): on raw text a
Gemma 4 it model is not a usable check, see [mtp-kld.md](mtp-kld.md).

Release check with `-ub 2048` (`mtl-kld-w8.ps1`, af75c79c4, 20 chunks, `-b 2048 -ub 2048` so every MoE matmul sees
2048 tokens and the MoE IQ2_S / IQ3_S int8 path runs). Mean KLD / same top against the CPU:

| model | CPU `-ub 256` (noise floor) | default (w8 on) | w8 off | MMQ (all register matmuls off) |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 0.01237 / 94.18% | 0.01261 / 94.10% | 0.01281 / 93.78% | 0.01334 / 93.82% |
| Qwen3.6-35B-A3B UD-IQ2_XXS | 0.01138 / 94.88% | 0.01397 / 94.37% | 0.01382 / 94.31% | 0.01317 / 94.55% |

The int8 path is as close to the CPU as MMQ (differences within 1-2 standard errors), no nan.

Release check after the flash attention and MXFP4 work (`mtl-kld-release.ps1`, 626268b4b, base from the CPU with an
f16 cache, 20 chunks; `-ub 8` / `-ub 16` / `-ub 1` runs 4 chunks). Fork off: `GGML_VK_MMQID_W8=0 GGML_VK_MMQ_REG=0
GGML_VK_MMQID_REG=0 GGML_VK_LPG_FA=0`; for `-ub 1` the MXFP4 mat-vec with byte loads (`GGML_VK_MXFP4_MMVQ_WORD=0`).
Mean KLD / same top:

| model | CPU `-ub 256` | CPU q8_0 cache | `-ub 2048` fork / off | q8_0 cache `-ub 512` fork / off | `-ub 8` fork / off | q8_0 `-ub 16` fork | `-ub 1` fork / byte loads |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b UD-Q4_K_XL | 0 / 100% | | 0.00712 / 95.9% - 0.00694 / 96.0% | | | | 0.00621 / 96.2% - 0.00571 / 96.3% |
| Qwen3.6-35B-A3B UD-IQ3_S | 0.01114 / 94.2% | 0.01123 / 93.6% | 0.01313 / 93.4% - 0.01332 / 93.3% | 0.01272 / 93.6% - 0.01273 / 93.7% | 0.01113 / 96.1% - 0.01109 / 95.0% | 0.01038 / 95.9% | |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.00676 / 95.1% | 0.00850 / 95.1% | 0.00726 / 95.2% - 0.00704 / 95.4% | 0.00749 / 95.4% - 0.00750 / 95.2% | 0.00544 / 96.2% - 0.00542 / 96.9% | 0.00523 / 97.1% | |

Every fork run is within about one standard error of its run without the fork's paths, no nan. With a q8_0 cache the
Vulkan runs are no further from the f16 CPU base than the CPU's own q8_0 run. Gemma 4 it is left out (mtp-kld.md).

After the rebase onto 6f5774124 (`mtl-kld-rebase.ps1`, 4afebe3c1, driver 32.0.101.9150, the same runs). Mean KLD:

| model | CPU `-ub 256` / q8_0 | `-ub 2048` fork / off | q8_0 `-ub 512` fork / off | `-ub 8` fork / off | q8_0 `-ub 16` | `-ub 1` fork / byte loads |
|---|---|---|---|---|---|---|
| gpt-oss-20b UD-Q4_K_XL | 0 / - | 0.00571 / 0.00639 | | | | 0.00780 / 0.00904 |
| Qwen3.6-35B-A3B UD-IQ3_S | 0.01139 / 0.01139 | 0.01295 / 0.01205 | 0.01257 / 0.01219 | 0.01084 / 0.01111 | 0.01194 | |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.00717 / 0.00815 | 0.00710 / 0.00661 | 0.00714 / 0.00716 | 0.00657 / 0.00633 | 0.00692 | |

Within 1-2 standard errors of the runs without the fork's paths, no nan. The gpt-oss rows with the head size 64
kernel are in the section on it.

Release check at 84904db88 (`kld-release.ps1`, driver 32.0.101.9150; since igpu-b13899-075a068 the MoE epilogue in
the MMQ and register / int8 stores and dense Q5_0 on the register matmul). Base from the CPU (f16 cache, `-ub 512`),
20 chunks; fork off: `GGML_VK_MMQID_W8=0 GGML_VK_MMQ_REG=0 GGML_VK_MMQID_REG=0 GGML_VK_LPG_FA=0
GGML_VK_MOE_FUSE_MMVQ=1 GGML_VK_NO_MOE_W_FUSE=1`. test-backend-ops MUL_MAT 3964/3964, MUL_MAT_ID 1753/1753,
MUL_MAT_ID_FUSION 46/46, ADD_ID 73/73, FLASH_ATTN_EXT 6467/6467. Mean KLD:

| model | CPU `-ub 256` / q8_0 | `-ub 512` fork / off | `-ub 2048` fork / off | q8_0 `-ub 512` fork |
|---|---|---|---|---|
| gpt-oss-20b UD-Q4_K_XL | 0 / - | 0.00667 / 0.00613 | same / same | |
| Qwen3.6-35B-A3B UD-IQ3_S | 0.01061 / 0.01007 | 0.01221 / 0.01182 | 0.01210 / 0.01182 | 0.01197 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.00679 / 0.00759 | 0.00654 / 0.00631 | same / same | 0.00678 |
| Qwen4-35B-A3B UD-IQ4_NL | 0.02417 / - (*) | 0.02432 / same | 0.02459 / 0.02359 | 0.02411 |

Within 1-2 standard errors of the runs without the fork's paths (gpt-oss +-0.0006), no nan. (*) The CPU run with a
q8_0 cache could not load Qwen4 ("insufficient system resources" from Windows); the Vulkan runs did. Qwen4's
selection of rows (QSA) makes even the CPU at `-ub 256` 0.024 from the CPU at `-ub 512`.

DP4a ceiling in a Vulkan shader (`dp4a-peak.ps1` with a test patch, not committed): a shader that runs independent
DP4a accumulator chains in registers, dispatched with the op count of MUL_MAT 4096 x 512 x 14336. 4-32 chains per
invocation and workgroups of 64-256: 9.2-10.1 TOPS (best 10.0 with subgroup 16 required); with subgroup 32 it spills
4.4 KB and drops to 0.8. The Q8_0 MMQ ran 1.41 TOPS on the same shape. Inferzero reports 13 TOPS for DP4a in OpenCL
on Meteor Lake.

Register GEMM in the inferzero style (`w8gemm`, a standalone Vulkan benchmark, not committed): one lane per output
row with the weights loaded straight into registers, activations spread over the subgroup with constant-index
`subgroupBroadcast`, no shared memory and no barriers; int8 x int8 with a scale per 32 (like Q8_0 x Q8_1), f32 out.
Correct against a CPU reference for every tile. Best tiles, subgroup 16, 32 sums per lane, no spill:

| shape (M x N x K) | 2 rows x 16 tokens per lane | 1 row x 32 tokens per lane | Q8_0 MMQ today |
|---|---|---|---|
| 14336 x 512 x 4096 | 6.49 TOPS (16-byte loads) | 6.30 | 1.41 (dp4a-peak run) |
| 2816 x 2048 x 2816 | 7.09 (4 subgroups per workgroup) | 6.89 | about 1.9 at `-ub 2048` in Gemma-4 |

Constant broadcasts do not spill; 64 sums per lane spill 2.2-2.7 KB and drop to 0.9-4.9 TOPS, subgroup 32 spills
3-8.5 KB (0.4-0.9 TOPS), subgroup 8 reaches 4.9. So the shape of the shader, not Vulkan, holds the MMQ at 1.4-2.4.

Register tile of the dense integer dot matmul (tried, not changed). Meteor Lake runs the 64 x 64 tile with 128
threads and 32 sums per thread: `M_INT` (q8_0, q4_0, q5_0, iq4_nl, mxfp4) 4 A rows x 8 B columns per thread,
`M_INT_K` (K-quants, iq1-iq3) 2 x 16. `mtl-mmq-tile.ps1` swept 10 other tiles with `GGML_VK_WT_M_INT` /
`GGML_VK_WT_M_INT_K` (95cd6c6a4, pp512, `-ub 512 -fa 0`). test-backend-ops MUL_MAT passed for all of them.

| tile (threads, sums per thread) | q8_0 TOPS (Gemma-4) | spill | Gemma-4 t/s | Qwen3.6 t/s | Qwen3-Coder t/s |
|---|---|---|---|---|---|
| default (128, 32) | 1.97-2.38 | 0 | 250.6 | 242.7 | 282.4 |
| `M_INT` 4 x 4 (256, 16) | 2.30-2.68 | 1120 B | 245.3 | 266.0 | 281.4 |
| `M_INT` 2 x 16 (128, 32) | 2.06-2.55 | 0 | 244.5 | 275.3 | 277.1 |
| `M_INT` WARP 16 (128, 32) | 2.00-2.41 | 0 | 263.1 | 276.5 | 285.0 |
| `M_INT` 8 x 8 / 4 x 16 (64, 64) | 1.03-1.40 | 256-1536 B | 194.2 / 202.6 | 273.9 / 274.7 | 280.1 / 284.8 |
| `M_INT_K` 4 x 16 (64, 64) | - | 288-384 B | 269.6 | 201.8 | 249.5 |

TOPS from one perf logger run per tile; t/s median of 2 alternating rounds (`-r 2`). Run-to-run noise was about 7%:
Gemma-4 moved between 254 and 270 t/s with `M_INT_K` tiles that its q8_0 matmuls do not use. The 4 x 4 tile was the
fastest q8_0 tile in 7 of 8 shapes in the perf logger (dense q8_0 686 ms vs 783 ms per graph), but the t/s does not
show it. The K-quant tiles were not faster than the default for q4_K / q5_K / q6_K. Only the 64-thread tiles are
clearly worse (-17 to -22%). At `-ub 512` the dense q8_0 / q6_K matmuls run 2.0-2.4 TOPS and q4_K 2.8-3.8; at
`-ub 2048` (pp-ops2) the same types ran 1.35-1.5 and 2.6-2.8.

Tile order of the dense integer dot matmul. `mtl-mmq-tile2.ps1` ran the same 2048 tokens at `-ub 512` and
`-ub 2048` (perf logger, 2 alternating rounds): dense q8_0 (Gemma-4) 2.22 / 2.27 vs 1.86 / 1.88 TOPS (-17% at
`-ub 2048`), q6_K -7%, q4_K and q5_K the same. The shader walks all tiles of A (the weights) for one tile of B, then
the next tile of B: with 32 tiles of B per call the weights (8 MB for a Gemma-4 q8_0 matrix) come from memory again
for each. `MMQ_SWZ` (spec constant 13, `GGML_VK_MMQ_SWZ=g`) renumbers the workgroups so that each tile of A does g
tiles of B one after another; only for dense MUL_MAT without split-k. Default 8 on Xe-LPG. `mtl-mmq-swz.ps1`, -fa 0:

| g | Gemma-4 pp2048 (`-ub 2048`) | Gemma-4 pp512 | Qwen3-Coder-30B-A3B pp2048 (`-ub 2048`) |
|---|---|---|---|
| 1 (as before) | 219.5 [221.5, 216.2, 219.5] | 267.1 [267.1, 253.5, 269.9] | 208.6 [208.6, 211.4, 208.6] |
| 4 | 233.8 [233.8, 222.4, 243.4] | 255.4 [264.6, 255.4, 253.9] | 193.1 [208.3, 193.1, 172.5] |
| 8 | **243.1** [243.1, 219.5, 244.6] | 266.0 [270.0, 253.5, 266.0] | 211.5 [211.5, 204.8, 211.6] |
| 16 | 237.9 [237.9, 225.6, 240.0] | 257.5 [257.5, 269.3, 250.4] | 193.9 [189.1, 198.9, 193.9] |

t/s, median of 3 alternating rounds (`-r 2`, all rounds in brackets). The perf logger runs were noisy (the first
round was slower for every g), but in the second round dense q8_0 at `-ub 2048` went from 1.07 TOPS at g = 1 to
1.55-1.62 at g = 4-16; at `-ub 512` (8 tiles of B per call) g made no difference. Qwen3-Coder is mostly MoE, which
this does not touch. test-backend-ops MUL_MAT 826/826 on Meteor Lake with g = 8 and g = 3; on lavapipe (coopmat off,
integer dot test hack) 539/539 with g = 1, 3, 8, and a broken column index failed 11 tests with g = 3.

Dense Q8_0 register matmul (`mul_mmq_reg_q8_0.comp`, on by default on Xe-LPG). The `w8gemm` kernel above in the
backend: one lane per output row, 2 rows per lane, 16 tokens per subgroup (subgroup 16), the Q8_1 activations
(x4 layout) spread with constant-index `subgroupBroadcast`, no shared memory. Gemma-4 26B-A4B UD-IQ4_NL keeps its
dense layers in Q8_0. Three rounds (`mtl-mmq-reg*.ps1`, -fa 0, perf logger TOPS of all dense q8_0 matmuls):

- Reading the Q8_0 blocks directly (34 bytes, so 2-byte loads): 2.0-2.5 TOPS, the same as MMQ (pp512 261.6 vs
  260.3, pp2048 247.1 vs 235.7); 4 subgroups per workgroup 1.2-1.4. 919-1002 instructions, no spill.
- Weights first converted to int8 rows + f32 scales, the kernel reads 16 bytes at once: 4.3-4.5 TOPS at `-ub 512`
  including the conversion (MMQ 2.2), pp512 241.9 -> 329.2, pp2048 226.6 -> 295.3. 862-885 instructions, no spill.
  So the loads, not the instruction count, held the first version back.
- The conversion (`cvt_q8_0_w8.comp`) then had the same problem; it now copies the raw bytes of 256 blocks with
  16-byte loads to shared memory and unpacks from there. With `GGML_VK_MMQ_REG_NOCVT` (probe, not committed: skips
  the conversion, timing only) the conversion is 220-260 us per call for a 2048 x 2816 matrix (12.6 MB read and
  written, about 50 GB/s): 15-18% of the q8_0 time at `-ub 512`, about 8% at 1024, 0-5% at 2048; about 4% of the
  graph at `-ub 512`. Keeping a converted copy of the weights (twice the Q8_0 memory) would save at most that, not done.

Final round (`mtl-mmq-reg3.ps1`, 6b0c68ad7 + the change), Gemma-4 q8_0 TOPS per graph (2 rounds):

| `-ub` | MMQ | 1 subgroup per workgroup | 4 subgroups | no conversion (1 subgroup at 512, 4 above) |
|---|---|---|---|---|
| 512 | 2.13-2.14 | 4.44-4.64 | 3.79-3.85 | 5.20-5.68 |
| 1024 | 2.26-2.28 | 5.34-5.42 | 5.13 | 5.57 |
| 2048 | 2.21-2.30 | 4.21-4.70 | 5.44-5.68 | 5.38-5.77 |

t/s, median of 3 alternating rounds (`-r 2`, `-ub` = p):

| setting | pp512 | pp1024 | pp2048 | tg128 |
|---|---|---|---|---|
| MMQ (`GGML_VK_MMQ_REG=0`) | 265.3 [268.9, 265.3, 253.6] | 267.6 [267.6, 270.7, 259.6] | 236.7 [236.7, 238.3, 228.6] | 16.3 |
| 1 subgroup | 331.7 [334.3, 321.8, 331.7] | **349.0** [350.4, 349.0, 324.6] | 287.2 [281.1, 290.9, 287.2] | 16.3 |
| 4 subgroups | 307.9 [313.9, 307.9, 297.5] | 335.3 [307.9, 337.6, 335.3] | **297.3** [304.3, 294.3, 297.3] | 16.0 |
| 4 subgroups from 1024 tokens | 306.7 [337.1, 299.2, 306.7] | 339.5 [345.3, 332.0, 339.5] | 295.8 [303.1, 295.8, 292.0] | 16.2 |

At pp512 the last row runs the same kernel as "1 subgroup" (306.7 vs 331.7): that is the noise. test-backend-ops
perf on other Q8_0 shapes (M x K, N = 512 / 1024 / 1536 / 2048), 1 vs 4 subgroups, TOPS: 1 is faster at 512 for
all; at 1536 4 wins for 14336 x 4096 (5.61 vs 4.04) and 4096 x 14336 (4.99 vs 3.31), 1 for 1024 x 8192, 2048 x 2816
and 2816 x 4096; MMQ 1.9-2.5 for all. So 4 subgroups from 1536 tokens (`GGML_VK_MMQ_REG_WG4`): pp512 and pp1024 get
the 1-subgroup rows, pp2048 the 4-subgroup row. Used for dense Q8_0 MUL_MAT with at least 16 tokens, no batch dims,
contiguous rows, an even block count and a 16-byte aligned offset; everything else stays on MMQ. Token generation
does not use it. test-backend-ops on Meteor Lake: MUL_MAT q8_0 109/109 and MUL_MAT_ID 1319/1319 with all settings.
On lavapipe (integer dot test hack, `LP_NATIVE_VECTOR_WIDTH=512` for subgroup 16) 107/107, and with extra edge cases
(N 17 / 45 / 1040, odd block counts, row views) 112/112; scales off by 10% in the conversion failed 18 of
112 (the cases that take this path), a wrong broadcast index in the kernel failed 14 of 107.

Weight layout and rows per lane (`mtl-mmq-reg-il.ps1`). The conversion first wrote one row after the other, so the 16
lanes of a load read 16 places K bytes apart. Now it writes groups of 16 rows (`[M/16][K/32][2][16]` uvec4, scales
`[M/16][K/32][16]`): one load of a subgroup reads 256 contiguous bytes. It costs nothing, the conversion runs anyway.
Gemma-4 q8_0 TOPS (perf logger, 2 rounds): `-ub 512` 4.11 / 4.56 -> 4.35 / 4.78, `-ub 2048` 5.38 / 5.56 -> 6.37 /
6.64, graph at 2048 13.27 -> 12.71-12.88 s. t/s within noise (pp512 325.0 -> 330.8, pp2048 300.5 -> 300.1).
test-backend-ops perf without the conversion: up to 7.3-7.9 TOPS (was 4.6-7.4), above `w8gemm`; with it 5.8-6.3 at
1536 / 2048 tokens (was 4.0-5.1). 2 rows per lane stays: 1 row is slower everywhere (Gemma 3.7-5.0 TOPS, 192 B
spill), 4 rows spill 1.9-2.4 KB and drop to 1-4 TOPS. The grouped layout has a 64 B spill at 2 rows, the row layout
none. Also new: no register matmul above 256 MB of converted weights (a Q8_0 output layer when all logits are
computed, e.g. Gemma 262144 x 2816 = 740 MB, stays on MMQ). test-backend-ops MUL_MAT q8_0 109/109 on Meteor Lake;
lavapipe 112/112 with the edge cases, and 94/112 with a wrong row in the conversion.

Conversion writes and kernel index (`mtl-mmq-reg-tile.ps1`). With the 16-row groups, a row's next block lands 512
bytes further, so the conversion (one block per thread along the rows) wrote 16-byte pieces far apart. Now a
workgroup converts 16 rows x 16 blocks: the rows' 544 bytes go to shared memory (16-byte loads when the blocks per
row are a multiple of 8, else 4-byte loads; an odd number of blocks per row keeps the old conversion), and
consecutive threads write consecutive 16 bytes. The kernel clamps to the last group of 16 rows instead of each row
to M - 1, so the index is base + kb * 32 + h * 16 (the padding rows are read and not stored): the 64 B spill is
gone, same instruction count. Gemma-4 dense q8_0 at `-ub 512` (perf logger, 2 rounds): 2,700 / 2,706 ms -> 2,493 /
2,435 ms (4.93-4.94 -> 5.35-5.48 TOPS); without the conversion 1,942-1,967 ms, so the conversion went from about
745 to about 510 ms per run. `-ub 2048` round 2 ran hot (graph 16 s for all settings); round 1: 2,250 -> 2,014 ms
(5.92 -> 6.62 TOPS). test-backend-ops perf with the conversion: tiled conversion +1-15% on all 24 shapes, both
changes -4 to +24%; kernel alone (index change) within noise. t/s within noise (pp512 343.3 -> 346.5, pp2048 321.8 -> 312.3). MUL_MAT q8_0 112/112 on
Meteor Lake; lavapipe 115/115 (cases with 10 and 6 blocks per row added), broken loads in the tiled conversion fail
10, wrong scales in the old one fail 3 (the odd block counts), a wrong kernel index fails 21.

Dense Q4_K on the same register matmul (`mtl-mmq-reg-q4k.ps1`, now the default with Q8_0). `cvt_q4_k_w8.comp`
converts exactly, the mins stay: values 0..15 as int8 in the 16-row groups, and per 32 values the scale d * sc and
the min dmin * m as f32 (Q4_K's scales and mins are per 32 values, like the Q8_1 blocks). A workgroup converts 16
rows x one 256-value block (144 bytes, 16-byte aligned) through shared memory, consecutive threads write consecutive
16 bytes. The kernel (MINS variant) subtracts min * ds.y (d * sum of the Q8_1 block, already there): one broadcast
and one FMA more per 32 values. 899-900 instructions, no spill. Qwen3-Coder-30B-A3B (dense attention projections
in q4_K), perf logger, 2 rounds: `-ub 512` 3.05-3.19 -> 4.62-5.17 TOPS (2,025 / 1,940 -> 1,340 / 1,195 ms), without
the conversion 5.89-5.90; `-ub 2048` 3.00-3.25 -> 6.41-6.47 (2,064 / 1,903 -> 965 / 955 ms), the conversion within
noise. test-backend-ops perf, 6 shapes x 512-2048 tokens: MMQ 3.1-3.7 TOPS, register matmul 4.7-7.1. pp512 372.2 ->
400.1 (+7.5%), pp2048 241.9 -> 250.6 (+3.6%) (median of 3 alternating rounds, `-ub` = p). 1 subgroup per workgroup
is slower at 2048 tokens (4.56-4.60 TOPS), 4 subgroups at 512 about the same: the 1536-token switch stays. MUL_MAT
q4_K 125/125 on Meteor Lake; lavapipe 127/127, wrong mins of sub-blocks 4-7 fail 10, a min term off by 10% fails 11.

Dense Q5_K on the same kernel (`mtl-q5k-reg.ps1`): `cvt_q5_k_w8.comp` is the Q4_K converter plus the fifth bit from
qh (values 0..31 as int8; 176-byte blocks through shared memory); the MINS kernel is reused unchanged. Qwen3-Coder-30B-A3B
(15 dense q5_K matmuls), perf logger pp1024 `-ub 1024`: q5_K m=4096 k=2048 37.8 -> 11.0 ms, m=2048 k=4096 30.7 -> 9.0,
m=512 k=2048 10.5 -> 2.2 (3.4-4.8x); 79 -> 22 ms of about 3,400 per graph, so t/s moves about 2%, below the noise
(median of 3 alternating rounds, old / new: pp512 403.2 / 404.6, pp2048 `-ub 2048` 254.8 / 254.4 with `-fa 0`;
the other three models change within the noise). gpt-oss (hidden size 2880, not a multiple of 256) stays on MMQ.
lavapipe MUL_MAT q5_K all pass, a wrong shift of the fifth bit fails 11. `GGML_VK_MMQ_REG_Q5K=0` keeps Q5_K on MMQ.

Dense Q6_K on the register kernel (`mtl-moe-iq-ops.ps1` found dense q6_K at 35-37% of the prefill of Qwen3.6-35B-A3B
UD-IQ3_S, 2.1-2.4 TOPS on MMQ). `cvt_q6_k_w8.comp` converts exactly: values -32..31 as int8 in the 16-row groups
(the 210-byte blocks are 2-byte aligned, so they go through shared memory as 16-bit values; -32 per byte as
((q | 0x80808080) - 0x20202020) ^ 0x80808080), d per 32 values as f32 and the int8 scales of the two 16-value
halves as an int16 pair. Two ways to apply a scale per 16 values were measured (`mtl-q6k-reg.ps1`, 09fd7f99b +
patch, early pool 4096 MB, `-fa 1`; per op from the perf logger, last graph, Qwen3.6 UD-IQ3_S):

| q6_K matmul | MMQ | two integer sums per 32 values, t0 * sc0 + t1 * sc1 (16-bit scales) | each half's integer sum scaled in float |
|---|---|---|---|
| m=8192 n=512 k=2048 | 481 ms (1.43 TOPS) | 225 (3.06) | **173 (3.97)** |
| m=2048 n=512 k=4096 | 256 (1.34) | 123 (2.78) | **92 (3.72)** |
| m=8192 n=2048 k=2048 | 1,454 (1.89) | 697 (3.95) | **447 (6.15)** |
| m=4096 n=2048 k=2048 | 545 (1.89) | 252 (4.10) | **169 (6.10)** |
| all ops, pp512 / pp2048 | 2,873 / 7,558 ms | 2,167 / 6,120 | **2,035 / 5,028** |

The integer version holds two sets of sums for the whole 32 values; the float one is faster and is the one kept.
t/s (median of 3 alternating rounds, MMQ / integer / float): Qwen3.6 UD-IQ3_S pp512 285.8 / 331.6 / 340.7, pp2048
`-ub 2048` 326.7 / 416.9 / 432.9; Qwen3.6 UD-IQ2_XXS (fewer q6_K) pp512 353.0 / 362.0 / 351.5, pp2048 430.4 /
463.3 / 448.6; Qwen3-Coder +-1%. Perplexity (README-igpu.md, 4 x 512) 6.5809 / 6.6119 / 6.6038: the integer and
float versions differ from each other as much as from MMQ, so this is float order. On lavapipe the error against
the CPU is the same for all three (about 2.4e-5 over the q6_K cases with n >= 16, from the Q8_1 activations);
MUL_MAT q6_K 63/63, the halves' scales swapped fail 11, a bias of 31 instead of 32 fails 11. q8_0 / q4_K / q5_K
still 107/107, 127/127, 85/85. `GGML_VK_MMQ_REG_Q6K=0` keeps Q6_K on MMQ. The laptop was on the charger at 20%
battery; the MMQ times are lower than in `mtl-moe-iq-ops.ps1` (1.2-1.9 vs 2.1-2.4 TOPS), the comparison alternates
settings, so it holds.

### Router weights in the MUL_MAT_ID store (cc2647e2a): no change on Meteor Lake

The Lunar Lake fusion of the router-weight MUL into the MoE matmul store (lunar-lake.md) only applies to the f16/f32
activation path of `mul_mm.comp`. Meteor Lake runs MMQ or the register matmul (q8_1 activations) for these matmuls,
so it does not fire. `mtl-moe-w-check.ps1`, cc2647e2a, on / off (`GGML_VK_NO_MOE_W_FUSE=1`): test-backend-ops
MUL_MAT_ID 1753/1753 and MUL_MAT_ID_FUSION 30/30 both; no MUL_MAT_ID_MUL line in any graph of Gemma-4 26B-A4B,
Qwen3.6-35B-A3B UD-IQ3_S, Qwen3-Coder-30B-A3B or gpt-oss-20b at pp512 and pp2048 (`-ub` = p); GPU ms per graph
0.973-1.012x (noise, perf logger medians, `-r 5`, 2 alternating rounds); KLD on against off 0, same top 100%, all four.


### MoE epilogue in the MMQ store

The same epilogue (router weights, Gemma-4's per-expert scale, gpt-oss's ADD_ID biases; `mul_mm_id_epi.glsl`) in the
MUL_MAT_ID store of `mul_mmq.comp`. The register / int8 MoE kernels (`mul_mmq_reg_id.comp`: Q2_K / Q3_K, and IQ2_S /
IQ3_S / MXFP4 from 48 rows per expert) had none in this run: there the fused ops ran one after another, which is the
work of the unfused graph (since 190ae20d8 they have it, below). `mtl-moe-mmq.ps1`, c9f737ac1, perf logger medians of 20 timed graphs (`-r 10`, 2 alternating
rounds), GPU ms per graph off (`GGML_VK_NO_MOE_W_FUSE=1`) -> on:

| model | pp512 | pp2048 | per call off -> on |
|---|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL | 1,410.3 -> 1,330.8 (0.944x) | | MUL 1,341 -> 167 us; iq4_nl down 11,272 -> 10,180 us (scale pass gone) |
| Qwen3.6-35B-A3B UD-IQ3_S | 1,516.3 -> 1,497.3 (0.988x) | 4,632.2 -> 4,559.1 (0.984x) | pp512 MUL 836 -> 369 us, iq3_s down 6,966 -> 7,242 us; pp2048 the iq3_s down runs int8 (+ the MUL, 3,719 us) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 1,055.3 -> 1,026.6 (0.973x) | | MUL 976 -> none; q3_K down (register kernel) 7,265 -> 7,947 us with the MUL in it |
| gpt-oss-20b UD-Q4_K_XL | 1,425.5 -> 1,413.9 (0.992x) | 4,250.1 -> 4,356.6 (1.025x) | int8 kernels from pp512 (64 rows per expert): the ADD_ID and MUL move into the fused lines |

The store itself costs 0.1-0.3 ms per MMQ call. gpt-oss at pp2048 is within the noise (single graphs 4.17-4.78 s in
both settings). test-backend-ops MUL_MAT_ID 1753/1753, MUL_MAT_ID_FUSION 46/46, ADD_ID 73/73 on and off (the Q2_K and
the 512-token MXFP4 cases run the register / int8 kernels). KLD of the prefill against the Vulkan run without it
-0.000000 on all four, same top 100%. lavapipe (integer dot test hack, no coopmat): MUL_MAT_ID_FUSION 36/36 fused and
with the epilogue forced off; without the epilogue in the MMQ store the 12 MMQ cases fail (0/12).

The register / int8 kernel (`mul_mmq_reg_id.comp`: Q2_K / Q3_K register, IQ2_S / IQ3_S W8, MXFP4 W8F) with the same
epilogue in its store; for W8 every step of experts gets it. `mtl-moe-reg.ps1`, 190ae20d8, same method:

| model | pp512 | pp2048 | per call off -> on |
|---|---|---|---|
| gpt-oss-20b UD-Q4_K_XL | 1,428.4 -> 1,352.1 (0.947x) | 4,235.7 -> 3,974.0 (0.938x) | ADD_ID (640 / 2,830 us x 69) and MUL (683 / 2,888 us x 24) gone; W8F gate / up 14,182 / 39,128 us, down 17,024 / 41,599 us (unfused lines: 15,373 / 40,051 us, all three) |
| Qwen3.6-35B-A3B UD-IQ3_S | | 4,649.9 -> 4,439.1 (0.955x) | MUL 3,656 -> 1,540 us (shared expert left); iq3_s down (W8) 20,136 -> 20,011 us |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 1,060.6 -> 992.5 (0.936x) | 4,331.1 -> 4,150.2 (0.958x) | MUL 929 / 4,108 us gone; q3_K down (register) 7,728 -> 7,157 us at pp512 |

The store costs nothing measurable. test-backend-ops MUL_MAT_ID 1753/1753, MUL_MAT_ID_FUSION 46/46, ADD_ID 73/73 on and
off; with the weight and bias index broken on purpose (probe build) 10/46, every fused q2_K (register), iq3_s,
iq4_nl and mxfp4 (W8 / W8F) case fails. KLD against the Vulkan run without it -0.000000 on all three, same top 100%.
lavapipe (vector width 512, `GGML_VK_MMQID_REG=1`, `GGML_VK_MMQID_W8_MIN_ROWS=1`): 20/20 on the register, W8 and W8F
kernels, 0/20 with the broken index.

`GGML_VK_GDN_COPY_V=512` (contiguous v copy of the Gated DeltaNet, Xe2 default), Qwen3.6 pp1024 (`-ub 1024`), same
run: GPU ms per graph 2,505.2 -> 2,484.3 (0.992x), but GATED_DELTA_NET 7,691 -> 7,923 us per call. No gain; stays off
on Meteor Lake.
### Dense Q5_0 on the register matmul (gpt-oss)

gpt-oss-20b UD-Q4_K_XL keeps its attention projections in Q5_0 (m = 4096 / 512, k = 2880); MMQ ran them at 1.75-2.9
TOPS. `cvt_q5_0_w8.comp` converts them to the Q8_0 layout of the register matmul (int8 values -16..15, the f16 scale
per 32 as f32; exact, the bit operations compared offline against the reference unpacking for every quant byte with
both fifth bits in every position and 200,000 random blocks), then the Q8_0 kernel runs. It needs an even number of
blocks per row (4-byte aligned rows; 2880 is 90 blocks). `GGML_VK_MMQ_REG_Q5_0=0` keeps MMQ. `mtl-q5reg.ps1`,
c8eb0c397, perf logger medians of 20 timed graphs (`-r 10`, 2 alternating rounds), MMQ -> register:

| | pp512 | pp2048 |
|---|---|---|
| GPU ms per graph | 1,387.9 -> 1,313.6 (0.946x) | 4,000.7 -> 3,735.3 (0.934x) |
| Q5_0 matmuls, ms per graph | 127.0 -> 62.8 | 456.9 -> 194.9 |

KLD of the prefill against CPU logits (`-ngl 0 --no-op-offload`, 10 chunks): MMQ 0.005490 +/- 0.000785 (same top
96.90%), register 0.005700 +/- 0.000835 (96.31%), within the errors. test-backend-ops MUL_MAT q5_0 66/66 on both
paths (new cases with gpt-oss's shapes, 90 blocks per row, and 3 blocks per row, which stays on MMQ). lavapipe
(integer dot test hack, vector width 512, `GGML_VK_MMQ_REG=1`): 66/66, 8 cases on the register path; with the fifth
bit of the upper 16 values taken from the lower ones those 8 fail.

## Token generation, Meteor Lake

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

IQ4_NL MoE with word loads, tried and not kept (`mtl-iq4nl-mmvq.ps1`, Gemma-4 26B-A4B UD-IQ4_NL, down m=2816 k=704,
00b38e118 with a probe). Like MXFP4: one 18-byte block per lane read as 5 aligned words, the table in shared memory
(v2) or in 4 constant words picked per value (v3, 9292 instructions, no spill). The perf logger showed the down at
311 us (29 GB/s) on fp16, 339 on MMVQ as it is, 254 (v2) and 191-202 (v3, 46-47 GB/s), but tg128 (5 alternating
rounds) did not follow: fp16 16.03, MMVQ 15.66, v2 16.05, v3 15.65 / 2 rows 16.19 / 4 rows 16.43 (+2.5%, inside the
noise). IQ4_NL stays on fp16.

MXFP4 MoE mat-vec with word loads (`mtl-mxfp4-mmvq.ps1`, gpt-oss-20b UD-Q4_K_XL, m=2880 k=2880, 4 of 32 experts).
The shader before read 8 values per lane: 4 single-byte loads from the 17-byte block, the scale byte, and a
shared-memory table per value; it ran at 48 GB/s. Now a lane takes a whole 32-value block, reads it as 5 aligned
words and shifts them (like the prefill conversion). Three decodes of the codes were measured: the shared table per
value (w1), integer arithmetic (w2: magnitude m + (m & 3) for m >= 4, + 2 more for 7; the sign as two dot products,
v ^ 0xFF and +1, so no carry crosses bytes), and a shared table of 2 values per byte (w3). tg graph per call (perf
logger, GB/s of weights) and tg128, 5 alternating rounds, early pool:

| shader | rows | us per call | GB/s | tg128 t/s |
|---|---|---|---|---|
| byte loads (before) | 4 | 368-372 | 47-48 | 21.80 |
| w1 word loads, table per value | 4 | 319-323 | 55 | 23.97 (+10%) |
| w2 word loads, arithmetic | 4 | 300-305 | 58-59 | 26.41 (+21%) |
| w3 word loads, table per byte | 4 | 329-355 | 50-53 | 23.17 (+6%) |
| w2 | 8 | 274-280 | 63-64 | 25.50 |
| w3 | 8 | 329-334 | 53-54 | 23.18 |
| w2 | 2 | 300-302 | 58-59 | 25.44 |

w2 with 4 rows is kept: best tg in every round (25.9-26.8). 8 rows was faster per call in the perf logger but not in
tg (it runs one op at a time). The loads were half of the gain, the table the other half; the shared table of pairs
was slower than the table per value. lavapipe: MUL_MAT_ID mxfp4 99/99 (forced on); a wrong shift and a wrong decode
constant fail 48 cases; the decode compared offline with kvalues_mxfp4 for every code and int8 activation: 0 errors.

### MMVQ for Q2_0, IQ3_XXS and IQ2_XS

The three types had no measurement on Meteor Lake and stayed on the fp16 mat-vec. `mtl-mmvq-probe.ps1` and
`mtl-mmvq-check.ps1` (probe build c7d31b01b, `GGML_VK_PROBE_XE1_MMVQ=<types>` turned MMVQ on per type; driver
32.0.101.9150), perf logger medians over 96 token graphs, tg128 5 rounds of `-r 5` alternating, KLD at `-ub 1`
against CPU logits (6 chunks), fp16 -> MMVQ:

| model | GPU ms per token | mat-vec of the type, us per call | tg128 t/s | mean KLD |
|---|---|---|---|---|
| Ternary Bonsai 2.5 27B Q2_0 (dense) | 167.8 -> 138.4 (0.824x) | m=17408 k=5120 512.7 -> 398.4, output 7,012 -> 5,561 | 6.03 -> 7.31 (1.212x) | 0.000069 -> 0.000132 |
| Qwen3.6-35B-A3B UD-IQ3_XXS (MoE down) | 51.3 -> 58.2 (1.135x) | 103.0 -> 112.1 (first run 103.1 -> 91.3) | 19.84 -> 20.65 (1.041x; first run 1.014x) | 0.0101 -> 0.0119 |

Q2_0 now takes MMVQ for dense matmuls (its MoE is not measured). IQ3_XXS stays on fp16: the two runs disagree on the
per-call time, tg128 is within the noise and the KLD is higher (about 2 standard errors). The UD-IQ2_XXS / UD-IQ3_XXS
quants of Qwen3.6 hold no IQ2_XS tensor (UD-IQ2_XXS: gate / up IQ2_XXS, down IQ2_S / IQ3_S), and the IQ2_XS file
tried did not load (`error loading model vocabulary`), so IQ2_XS is still not measured. test-backend-ops with the
switch on for all three: MUL_MAT 173/173, MUL_MAT_ID 106/106.

## Rebase onto d6d4bb970: runtime shader compile (Meteor Lake)

`rebase1-check.ps1`, 2026-12-27, driver 32.0.101.9150: igpu b1bb8a5f0 (on upstream d6d4bb970, #33639, shaders compiled
at runtime with shaderc) against c696550b9 (before, glslc of Vulkan SDK 1.4.363), alternating, median t/s.
`test-backend-ops` with the new build: MUL_MAT iq\* 540/540, MUL_MAT_ID iq\* 189/189, mxfp4 82/82 and 101/101, q8_0
111/111, GATED_DELTA_NET 98/98.

| Model | pp512 | tg128 | pp512 @ d16384 | tg32 @ d16384 | load |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 0.99x | 0.98x | | | 9.9 -> 12.6 s |
| Qwen3.6-35B-A3B UD-IQ3_S | 1.00x | 1.01x | 0.99x | 1.03x | 11.9 -> 14.4 s |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.99x | 0.97x | | | 8.8 -> 11.6 s |
| Gemma-4 26B-A4B UD-IQ4_NL | 1.00x | 1.02x | 1.05x | 1.06x | 11.9 -> 15.6 s |
| gpt-oss-20b UD-Q4_K_XL | 1.00x | 1.02x | 0.99x | 0.96x | 9.9 -> 11.6 s |

Depth 16384 with `-fa 1` and a q8_0 cache, 2 rounds. Qwen3.6 IQ3_S at depth 16384 was 0.93x in that run; 4 more rounds
(`mtl-rt-qwen.ps1`) gave 0.993x (old 193.9-205.2, new 196.6-203.4 t/s), and the perf logger shows no slower op (new
0.93-1.00x per op). Load is the wall time of a whole `llama-bench -p 0 -n 16` process, 3 rounds: +1.7-3.7 s (1.18-1.32x)
every time, because the shaders are compiled again in every process (shaderc's cache is in memory only); on Lunar
Lake it is +0.6-0.8 s.

## Rebase onto upstream b13725 (Meteor Lake)

`rebase2-check.ps1`, 2026-12-27, driver 32.0.101.9150: the fork on upstream b13725 (3bc92c891, f1ff618b5) against
b1bb8a5f0 (on d6d4bb970), alternating, median t/s, 3 rounds (2 at depth 16384). `test-backend-ops` with the new build:
MUL_MAT iq\* 590/590, MUL_MAT_ID iq\* 234/234, mxfp4 89/89 and 134/134, q8_0 163/163, q2_K/q4_K/q6_K 365/365, MUL_MAT_ID
q2_K/q3_K 67/67, GATED_DELTA_NET 98/98, FLASH_ATTN_EXT hs 64/256 2391/2391, MUL_MAT_EPILOGUE 249/249, MUL_MAT_ID_FUSION
14/14, MOE_DOWN_SUM 79/79.

| Model | pp512 | tg128 | pp2048 `-ub 2048` | pp512 @ d16384 | tg32 @ d16384 | load |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ2_XXS | 1.03x | 1.02x | 1.07x | | | 7.3 -> 8.3 s |
| Qwen3.6-35B-A3B UD-IQ3_S | 1.08x | 1.06x | 1.03x | 1.04x | 1.00x | 12.5 -> 13.3 s |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 1.03x | 0.99x | | | | 9.8 -> 10.5 s |
| Gemma-4 26B-A4B UD-IQ4_NL | 0.98x | 1.08x | | 0.98x | 1.02x | 13.1 -> 12.8 s |
| gpt-oss-20b UD-Q4_K_XL | 0.96x | 1.04x | | 1.02x | 0.92x | 6.8 -> 7.3 s |

The two slower gpt-oss rows were noise: 4 more alternating rounds (`next-ops.ps1`) gave tg32 @ d16384 1.015x (old
16.7-19.0, new 17.6-18.9) and pp512 1.001x (old 343.4-364.7, new 353.2-363.8). Upstream's IQ1/IQ2 integer dot MMQ
(#34096) replaces the fork's IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S shaders; with the MoE matmul at subgroup size 8 it is as
fast (IQ2_XXS rows above). The fork's IQ3_XXS MMQ now uses upstream's helpers.

A first build of the port lost tg on MoE models (Qwen3-Coder 31.8 -> 8.8, gpt-oss 26.0 -> 19.7 t/s): upstream's fused
MoE down projection (MOE_DOWN_SUM, #33745) has no MMVQ path and took the down projection away from it. On Intel the
fusion is now skipped where MMVQ would run the down projection (`GGML_VK_MOE_FUSE_MMVQ=1` keeps it).

KLD against CPU logits (`mtl-kld-next.ps1`, f1ff618b5; "fork off" also sets
`GGML_VK_MOE_FUSE_MMVQ=1`). Mean KLD, fork / fork off:

| Model | `-ub 2048` (20 chunks) | q8_0 cache `-ub 512` | `-ub 8` / `-ub 1` (4 chunks) | CPU `-ub 256` |
|---|---|---|---|---|
| gpt-oss-20b UD-Q4_K_XL | 0.0058 / 0.0065 | lpg 0.0077 / 0.0094 | `-ub 1` 0.0065, byte loads 0.0071 | 0.0000 |
| Qwen3.6-35B-A3B UD-IQ3_S | 0.0127 / 0.0129 | 0.0127 / 0.0125 | 0.0111 / 0.0120 | 0.0110 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.0068 / 0.0067 | 0.0072 / 0.0070 | 0.0069 / 0.0067 | 0.0070 |

lpg on / off for gpt-oss at `-ub 4`: q8_0 cache 0.0054 / 0.0080, split 64 0.0054 / 0.0064. No nan; every fork run is
within 1-2 standard errors of its fork-off run.

## MTP with Gemma-4 on Meteor Lake: the verify step, and a grouped MoE mat-vec (tried, not kept)

`mtl-mtp-bench.ps1` (llama-server, a ~10k-token prompt, 1000 tokens, `--temp 0`, q8_0 cache, n-min 0, p-min 0.6),
driver 32.0.101.9150, median of 2 rounds:

| model | no MTP | n-max 3 | n-max 5 | n-max 7 | accepted per step (n-max 3 / 5 / 7) |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S (built-in head) | 15.6 | 22.8 (1.46x) | 23.6 (1.51x) | 24.2 (1.55x) | 2.51 / 2.95 / 3.24 |
| Gemma-4 26B-A4B UD-IQ4_NL + MTP head Q8_0 | 12.8 | 14.9 (1.17x) | 15.0 (1.18x) | 13.4 (1.05x) | 2.82 / 3.55 / 3.72 |

A second session gave Qwen3.6 1.40-1.44x and Gemma-4 1.15-1.16x. Gemma-4 accepts as many tokens per step as Qwen3.6
but gains little. `mtl-gemma-mtp-prof.ps1` splits a step (n-max 3, perf logger in llama-server): 2.8 draft graphs of
10.6 ms and one verify graph of 4 tokens, 156 ms, against 75-81 ms for a token without MTP; wall time per step ~193
ms, so CPU and barriers are a few ms. The verify of the main model, llama-bench at depth 10240, perf logger:

| op | 1 token | 4 tokens | ratio |
|---|---|---|---|
| MoE mat-vec (MUL_MAT_ID) | 17.8 ms | 81.7 ms | 4.59x |
| dense mat-vec | 43.0 ms | 45.0 ms | 1.05x |
| FLASH_ATTN_EXT | 14.2 ms | 30.6 ms | 2.15x |
| graph | 82 ms | 166 ms | 2.0x |

(Qwen3.6: 1.70x for the graph, MoE 3.96x, FA 1.21x.) Gemma-4's MoE runs the fp16 mat-vec here (IQ3_S gate/up at
k=2816 and IQ4_NL down), one dispatch per token, each reading its 8 experts. The sliding window layers (2 query heads
per KV head) take 219 -> 609 us per call from 1 to 4 tokens.

Experts shared by consecutive tokens (`mtl-moe-overlap.ps1`, a probe tool that decodes real text in batches of 8 and
counts the distinct experts per MoE layer; texts: two generated outputs and the C++ prompt): distinct / (tokens x
experts per token) at 4 tokens Gemma-4 0.61-0.62 (128 experts, 8 used; random choice would give 0.91), Qwen3.6
0.65-0.68, Qwen3-Coder 0.62-0.63, gpt-oss 0.57-0.61; at 8 tokens 0.39-0.55.

Tried: one dispatch over all (slot, token) pairs, the first pair of an expert computing every token that uses it with
up to 8 columns (NUM_COLS 2 / 4 / 8), the other pairs returning at once; column offsets from a table in the shared
mat-vec header, so the weights of a shared expert are read once. lavapipe MUL_MAT_ID 1645/1645 (130 new cases with
2-8 tokens, shared / all-shared / few shared experts, -1 slots); a wrong column offset fails 322. Meteor Lake, Gemma-4
pp4 at depth 10240, MUL_MAT_ID per call, old -> grouped:

| version | IQ3_S gate/up | IQ4_NL down |
|---|---|---|
| old (one dispatch per token) | 1,359-1,418 us | 1,014-1,058 us |
| grouped, every column computed | 1,627 | 1,272 |
| grouped, columns past the count skipped | 1,430 | 1,071 |
| grouped, column table in registers | 1,410 | 1,023 |

MTP t/s with the second version 0.98-1.03x, llama-bench pp2-pp8 within noise. Reading 40% fewer weights does not
make it faster: per call the old path costs ~42-44 us per (token, expert) pair at 1 and 4 tokens, the grouped one ~74
us per expert with 1.65 tokens on average. The dense mat-vec, by contrast, takes 4 columns for +15% (Q8_0 92 -> 106
us), so the cost of the MoE mat-vec is neither the weight reads nor the columns; why it scales with the pairs is open
(access pattern across experts, workgroup balance). `GGML_VK_FORCE_MMVQ=1` does not change the MoE times here
(1,418 / 1,411 us). Not kept.

## MTP with Qwen4 and Qwen3.6 on Meteor Lake: cost of the verify batch

3e4f376a3, driver 32.0.101.9150, `-fa 1`, q8_0 cache, one sequence. Qwen4-35B-A3B UD-IQ4_NL (IQ4_XS / Q4_K / Q5_K
experts) with `-lm none -lzm on`, mtp-Qwen3.6-35B-A3B-UD-IQ3_S (IQ2_S / IQ4_XS gate/up, Q6_K down).

Qwen4 without MTP (perf logger, first graph with the shader compile left out): pp512 1,720 ms per graph (MoE matmul
43%, dense 29%, GATED_DELTA_NET 7%), pp2048 5,888 ms (MoE 31%, dense 25%); decode 73.4 / 75.3 / 86.7 ms per token at
depth 0 / 8k / 16k, the sparse attention ops 1-2%. tg128 `-lzm on` 14.92, off 13.31 t/s. The IQ4_XS / Q4_K MoE
gate/up runs on MMQ at about 2.3-2.5 TOPS.

A batch of N tokens at depth 2048 (`mtl-mtp-verify.ps1`, llama-bench `-r 5`, median), ms and ratio to one token:

| N | Qwen4 | Qwen3.6 (mtp file) |
|---|---|---|
| 1 | 70.5 | 56.1 |
| 2 | 90.5 (1.28x) | 67.7 (1.21x) |
| 4 | 124.0 (1.76x) | 83.2 (1.48x) |
| 8 | 152.3 (2.16x) | 121.4 (2.16x) |

From 1 to 8 tokens nearly all the growth is the MoE mat-vec, with about 7x more distinct experts read: Qwen4 IQ4_XS
gate/up 5.2 -> 35.2 ms, Q4_K gate/up 2.8 -> 16.9, Q4_K down 1.9 -> 12.8, Q5_K down 1.8 -> 10.5; Qwen3.6 IQ2_S
6.2 -> 33.7, IQ4_XS 4.7 -> 33.5. Dense matmuls and GATED_DELTA_NET grow little.

MTP (`llama-speculative-simple --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-p-min 0.6`, greedy, 256
tokens, depth about 2k), decode t/s:

| model | no drafting | n-max 1 | n-max 2 | n-max 3 |
|---|---|---|---|---|
| Qwen4 (raw prompt, 1 round) | 14.9 | 16.09 (1.08x, accept 93%) | - | 15.42 (1.03x, 82%) |
| Qwen3.6 (`mtl-mtp-chat.ps1`, chat prompt, 2 rounds) | 17.82 | 20.96 (1.18x, 94%) | 20.03 (1.12x, 88%) | 18.66 (1.05x, 90%) |

Qwen3.6 ends after one token on the raw prompt, hence the chat prompt. Qwen3.6 n-max 1: 257 tokens in 147 steps,
about 84 ms per step against 67.7 ms for a 2-token batch, so a draft costs about 16 ms (the MTP layer with its MoE
and the output head); without it the steps would give about 25.8 t/s. `mtl-mtp-bench.ps1` (llama-server, ~10k
prompt, 1000 tokens) gave Qwen3.6 1.46x at n-max 3; that run is deeper (a slower token without MTP) and longer, so
the two do not contradict, and the recommended settings stay.

Where the draft goes (`mtl-mtp-draft.ps1`: wall time of 2 rounds without the logger, then one run with the perf
logger, its graphs split by op count into the main model's and the MTP head's), ms per step at n-max 1:

| part | Qwen3.6 | Qwen4 |
|---|---|---|
| verify, main model (GPU) | 62.3 | 84.4 |
| MTP draft graph (GPU) | 8.1 | 8.5 |
| of it the output head (q6_K 248320 x 2048) | 5.8 | 6.1 |
| MTP update graph, the accepted tokens through the MTP layer (GPU) | 2.3 | 2.6 |
| rest: CPU and waits | 10.6 | 10.7 |
| wall time per step | 83.3 | 106.3 |
| one token without drafting (wall) | 54.5 | 72.6 |

The verify row averages the 2-token graphs and the 15-20% of steps without a draft (1 token); the 2-token graph costs
1.16x (Qwen3.6) / 1.21x (Qwen4) of the 1-token graph. The output head reads its 417 MB at about 70 GB/s, near the
bandwidth. Sampling takes 48 ms for 257 tokens, so the rest is not the sampler; a step runs three `llama_decode`
calls (verify, MTP update, draft) against one per token without drafting.

Host side of a step (`mtl-mtp-host.ps1`, branch igpu-mtp-probe cca81dffb with wall-clock timers, counters reset
after the prompt, Qwen3.6 n-max 1, 85.9 ms per step in this run):

| phase | ms | what it is |
|---|---|---|
| target decode call | 10.2 | graph build 2.1 (rebuilt in 30% of the steps) and recording 8.0; the GPU starts at the first submit |
| MTP update (`common_speculative_process`) | 61.6 | mostly the wait for the verify on the GPU |
| sampling | 1.1 | |
| draft decode call | 4.8 | the MTP graph is rebuilt and recorded; the GPU is idle |
| draft sampling | 8.1 | mostly the wait for the draft graph on the GPU |

The GPU is idle for about 13 ms of a step, most of it while the draft graph is built and recorded. The MTP context
builds its graph at every decode (294 builds in 294 decodes): the update graph (2 tokens, no output) and the draft
graph (1 token, output) alternate, and the two graph results of a context share one scheduler, so switching means
a new split and allocation. The target graph is rebuilt when steps without a draft (1 token) alternate with 2-token
steps. Qwen4 shows the same: draft decode call 7.2 ms, MTP update 88.5 ms. A graph and scheduler per batch shape
would save an estimated 3-5 ms per step (4-6%); upstream PR 31156 (draft, graph arenas per topology with their own
schedulers) does this, but it builds on newer upstream code and does not apply to this base, so it waits for the
next rebase.

A reduced draft LM head (upstream PR 31031, `--spec-draft-vocab`, on top of igpu in the test branch
igpu-draft-vocab; `mtl-mtp-vocab.ps1`): the draft multiplies only the rows of a token list and scatters them into
full-vocabulary logits. Lists of 32768 and 49152 ids from a 252k-token corpus (10 answers of the model, the docs and
some code): about 9.2k ids came by frequency, the rest were the lowest unused ids. MTP n-max 1, 2 rounds, t/s
against the full head:

| model, list | Japanese | English | code |
|---|---|---|---|
| Qwen3.6 v32768 | 0.881x (accepted 102 -> 69) | 1.017x | 1.040x |
| Qwen3.6 v49152 | 0.903x | 1.021x | 1.020x |
| Qwen4 v32768 | 0.982x | 0.971x | 1.017x |
| Qwen4 v49152 | 0.962x | 0.962x | 0.953x |

Only 55-62% of the Japanese answer tokens were in the lists. Qwen3.6 English saves 2.5 ms per step (82.8 -> 80.3) of
the 5.8 ms head; the scatter to the full vocabulary and the sampling over it stay. Qwen4 loses more in acceptance
(English 106 -> 94) than it saves. The greedy text changes at near-ties ("used" -> "accessed"): the drafts change
which steps verify 1 or 2 tokens, and the two paths round differently; the text stays fluent where 45% of the
Japanese tokens are outside the list, so the target keeps its full head. Qwen4 also changes its text between two
runs with the full head. Not adopted; worth another look if the PR lands upstream.

## Token generation with flash attention on Meteor Lake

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

## Prefill flash attention for head size 128 (`flash_attn_lpg.comp`)

Qwen3-Coder-30B-A3B (48 full attention layers, 32 Q heads, 4 KV heads, head size 128) was slower at pp2048 than at
pp512 (`mtl-coder-attn.ps1`): FLASH_ATTN_EXT took 40% of pp2048 -ub 2048 at 1.44 TFLOPS as counted (about 0.72 real
with the causal half skipped), while MUL_MAT_ID per token got faster with the larger batch. The q8_0 cache was 30%
slower still; `-fa 0` was faster at -ub 512 (341 vs 319 t/s) and slower at -ub 2048 (331 vs 368).

First prototype (`mtl-fa-lpg.ps1`): K / V of 64 keys staged in shared memory, S with lane = query, row max and P
through shared memory, P.V with the output dims split over the subgroups. Every variant was slower than the current
kernel and got twice as fast with every doubling of threads per workgroup (pp2048 -ub 2048: 31.2 s at 64 threads,
14.6 s at 128, 7.3 s at 256, 3.2 s at 512, current 2.07 s); f16 products did not help (w64h 4.6 s). With 32-57 KB of
shared memory per workgroup only one workgroup fits on an Xe-core, so the threads per workgroup were the occupancy.
An Xe-LPG head size 256 kernel on Linux (upstream issue 34152) found the same: 512 threads per workgroup gave the most,
f16 math nothing.

The kept kernel (`mtl-fa-lpg2.ps1`, `mtl-fa-lpg3.ps1`) keeps K / V out of shared memory: lane l reads 16 bytes of key
l % 8 (dims chunk l / 8), one load for 8 keys x 16 dims, and `subgroupBroadcast` with a constant lane hands the values
to the lanes (lane = query, 16 queries per workgroup: G heads of one KV head x 16 / G tokens). 8 subgroups: S for 8
keys each, the 8 row maxima and sums combined through shared memory, P (64 keys x 16 queries) in shared memory, P.V
with 16 output dims per subgroup. Shared memory about 9 KB, 128 threads; the key range comes from a scan of the mask.
Scratch 512 bytes; a form with q kept packed spilled 896 bytes and was 8% slower, one with 4 dims per lane spilled
160 bytes and was 19% slower, so the spill is not what limits it. 256 threads per workgroup was the same speed.

| Qwen3-Coder-30B-A3B UD-Q2_K_XL, `-fa 1`, f16 cache | before | `flash_attn_lpg` |
|---|---|---|
| FLASH_ATTN_EXT, pp512 -ub 512 (perf logger) | 145 ms (1.43 TFLOPS) | 70 ms (2.96) |
| FLASH_ATTN_EXT, pp2048 -ub 2048 | 2,059 ms (1.60) | 898 ms (3.67) |
| t/s pp512 -ub 512 | 448.2 | 496.8 |
| t/s pp2048 -ub 512 | 329.5 | 437.8 |
| t/s pp2048 -ub 2048 | 357.6 | 468.7 |
| t/s pp512 at depth 16384 | 24.1 | 90.7 |

KLD against CPU logits (README-igpu.md and docs/igpu, 20 x 512): CPU -ub 256 0.00637 (95.75% same top), Vulkan
before 0.00683 / 0.00654 (-ub 512 / 2048), with the kernel 0.00655 / 0.00641. lavapipe: FLASH_ATTN_EXT head size
128, f16 K/V, with mask 139/139 (59 on the new kernel); a wrong broadcast lane in q.k or P.V fails all 59.

Head size 256 (`mtl-fa-lpg256.ps1`, `mtl-kld-lpg256.ps1`): the same kernel built with HSZ=256. 16 subgroups (256
threads; S 4 keys and P.V 16 output dims per subgroup, the lanes load 4 keys x 4 chunks of K or V) spilled 416
bytes; 8 subgroups (S 8 keys, P.V 32 dims, o 32 per lane) spilled 2,976 bytes and was the same speed or slower, so
16 is kept. FLASH_ATTN_EXT at pp2048 -ub 2048 (perf logger): Qwen3.6-35B-A3B 420 -> 184 ms (1.64 -> 3.74 TFLOPS as
counted), Gemma-4 26B-A4B head size 256 (sliding window) layers 1,342 -> 488 ms; its 5 global layers (head size 512,
not covered) stay at 726 ms. t/s, `-fa 1` f16 cache, early pool, 2 rounds (the third did not finish):

| t/s, before -> kernel (`-fa 0`) | pp512 | pp2048 -ub 2048 | pp512 at depth 16384 |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 327-338 -> 308-336 (319-331) | 424-448 -> 447-475 (425-434) | 120 -> 213-225 (165-167) |
| Gemma-4 26B-A4B UD-IQ4_NL | 328 -> 363-367 (333-338) | 334-362 -> 405-418 (360) | 94-97 -> 98 (176-185) |

KLD against CPU logits, Qwen3.6, 20 x 512: CPU -ub 256 0.01251, before 0.01390 / 0.01336 (-ub 512 / 2048), with the
kernel 0.01413 / 0.01393, within one standard error (0.0004-0.0007). lavapipe: head size 256 76/76 (33 on the new
kernel), a wrong broadcast lane in P.V fails 33; head size 128 still 139/139.

q8_0 cache (`mtl-fa-lpg-q8.ps1`): when K and V are both q8_0 and the call has 64 tokens or more, the cache of the
layer is converted into an f16 copy (head-major, upstream's `use_dequant_kv`, in the reused `prealloc_x`: one layer,
about 32 MB at depth 16384 for Qwen3-Coder or Qwen3.6) and the new kernel reads that. Upstream had this off on Xe1
because the generic shader regressed with it; it is now on when the new kernel takes the call. 16-63 tokens stay on
the generic shader. FLASH_ATTN_EXT including the copy, pp2048 -ub 2048: Qwen3-Coder f16 917 ms, q8_0 before 2,907,
now 909; Qwen3.6 158 / 510 / 147. t/s (3 rounds, `-fa 1`, early pool):

| t/s, f16 / q8_0 before / q8_0 now | pp512 | pp2048 -ub 2048 | pp512 at depth 16384 |
|---|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 462.1 / 404.2 / 450.0 | 485.3 / 327.3 / 477.2 | 89.9 / 28.4 / 93.1 |
| Qwen3.6-35B-A3B UD-IQ3_S | 342.3 / 314.3 / 346.3 | 471.5 / 436.7 / 451.5 | 226.0 / 136.1 / 224.6 |
| Gemma-4 26B-A4B UD-IQ4_NL | 345.7 / 287.8 / 325.2 | 398.3 / 334.8 / 373.6 | 99.3 / 71.8 / 73.4 |

Gemma-4 stays behind f16 with q8_0: its global layers (head size 512) still run the generic shader, which is slower
on a q8_0 cache. KLD against CPU logits with an f16 cache (20 x 512): Qwen3-Coder q8_0 before 0.00604, now 0.00596
(CPU with a q8_0 cache 0.00723); Qwen3.6 0.01214 / 0.01186 at -ub 512, 0.01185 / 0.01179 at -ub 2048 (CPU q8_0
0.01133). lavapipe: q8_0 head size 128 / 256 36/36 with local cases in the cache layout (the stock cases are not
dense, so they do not take the copy); a wrong broadcast lane fails the 2 cases that take it.

Head size 512 (`mtl-fa-lpg512.ps1`, Gemma-4 26B-A4B global layers: 16 Q / 2 KV heads): 32 subgroups (512 threads) keep
P.V at 16 dims per subgroup. Blocks of 64 keys (S 2 keys per subgroup) spilled 416 bytes, blocks of 128 keys (S 4
keys, half the barriers per key) 320 bytes, 16 subgroups (o 32 per lane) 3,520 bytes. FLASH_ATTN_EXT of the 5 global
layers at pp2048 -ub 2048 (perf logger): generic 679 ms (1.01 TFLOPS as counted), 64-key blocks 178, 128-key blocks
186, 16 subgroups 249; with a q8_0 cache 1,186 -> 174. The 128-key blocks are kept (fastest in t/s, least spill).
t/s, 3 alternating rounds, `-fa 1`, early pool (head size 256 layers on the new kernel in every column):

| Gemma-4 26B-A4B UD-IQ4_NL | 512 generic | 64-key | 128-key | 16 subgroups | `-fa 0` | q8_0 generic / 128-key |
|---|---|---|---|---|---|---|
| pp512 | 379.1 | 377.0 | 385.5 | 334.3 | 344.1 | 315.6 / 368.4 |
| pp2048 -ub 2048 | 422.3 | 478.4 | 481.5 | 468.3 | 371.6 | 378.3 / 463.0 |
| pp512 at depth 16384 | 103.2 | 228.9 | 231.3 | 203.9 | 178.8 | 80.3 / 219.2 |

No KLD (Gemma 4 it is not a check on raw text, see mtp-kld.md); lavapipe: head size 512 f16 54/54, q8_0 12/12, a
wrong broadcast lane in q.k fails the 29 f16 and 1 q8_0 cases on the new kernel. With this, flash attention on
Meteor Lake is faster than `-fa 0` for every model measured.

Few tokens (`mtl-fa-small.ps1`: MTP drafts, small ubatches). `flash_attn_lpg` has no split over the keys, so with few
tokens it runs few workgroups. FLASH_ATTN_EXT per call (test-backend-ops perf with the attention shapes of the models,
median of 3 alternating rounds), the current path vs `flash_attn_lpg` from 1 token, as current / lpg; the crossover is
the same at KV 4096 and 16384:

| shape (hs, KV heads x query heads) | cache | 1 token | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| Qwen3-Coder 128, 4 x 8, KV 16384 | f16 | 0.22x | 0.40x | 0.77x | 1.54x | 1.06x | 1.20x |
| | q8_0 | 0.25x | 0.41x | 0.72x | 1.21x | 2.43x | 3.41x |
| Qwen3.6 256, 2 x 8, KV 16384 | f16 | 0.21x | 0.37x | 0.75x | 1.44x | 0.99x | 1.02x |
| | q8_0 | 0.17x | 0.21x | 0.40x | 0.77x | 1.47x | 2.37x |
| Gemma-4 sliding 256, 8 x 2, KV 4096 | f16 | 0.49x | 0.45x | 0.82x | 2.62x | 1.01x | 0.98x |
| | q8_0 | 0.20x | 0.34x | 0.34x | 0.46x | 0.81x | 1.39x |
| Gemma-4 global 512, 2 x 8, KV 16384 | f16 | 0.41x | 0.66x | 1.25x | 2.46x | 1.09x | 1.08x |
| | q8_0 | 0.70x | 1.15x | 2.22x | 4.46x | 5.85x | 6.41x |

(x = current time / lpg time; above 1 lpg is faster.) The current f16 path is slow at 8 tokens (slower than at 16),
and the q8_0 path without the f16 copy is slow from 16 tokens up to the old copy threshold of 64 (hs 512 at 32 tokens
86.7 ms against 13.5). New defaults: an f16 cache from 8 tokens (head size 512 from 4) instead of 16; a q8_0 cache
from 8 (128), 16 or 32 (256, by query heads per KV head) and 2 (512) instead of 64 (`GGML_VK_LPG_FA_MIN_N`,
`GGML_VK_LPG_FA_Q8_MIN_N`). llama-bench `-fa 1`, f16 cache, ppN with `-ub` N, 3 rounds, lpg from 1 token vs current:
pp2 -19 to -61%, pp4 -4 to -49%, pp8 +5.6 to +11% (Qwen3-Coder depth 16384 19.04 -> 20.87, Qwen3.6 39.20 -> 42.04).
MTP drafts of 2-4 tokens keep the current path. lavapipe: 60 few-token cases (hs 128/256/512, f16 and q8_0, 1-8
tokens, dense K/V) pass; a wrong broadcast lane fails the cases at or above the new thresholds.

Flash attention in an MTP verify step and in token generation at depth 16384 (`mtl-fa-mtp-q8tg.ps1`, 0bd0c0116, perf
logger, one graph of N tokens, f16 cache, `-fa 1`). The current path reads the keys once per token, so its time grows
with N almost linearly, while the other ops grow much less:

| model | N = 1 (tg) | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B, FA ms / all ms | 9.3 / 63 (15%) | 15.1 / 82 (18%) | 24.4 / 96 (25%) | 29.6 / 111 (27%) | 38.9 / 130 (30%) | 63.0 / 187 (34%) |
| Ternary Bonsai 2.5 27B Q2_0 | 31.9 / 229 (14%) | 52.2 / 211 (25%) | | 99.8 / 267 (37%) | | 192.1 / 379 (51%) |

A kernel that reads the keys once for all N tokens and splits them over workgroups (split-K) would keep N = 4 close
to the tg cost: about 60 of 267 ms per Bonsai verify step and 18 of 111 ms for Qwen3.6 at 16k (see roadmap.md).

Token generation with a q8_0 cache at depth 16384, tg128, 3 alternating rounds: Qwen3.6-35B-A3B f16 17.66 / q8_0
17.79 t/s (+0.8%), Gemma-4 26B-A4B 13.13 / 11.43 (-12.9%). One tg graph: Qwen3.6's head size 256 layers 946 / 866 us
per call, Gemma-4's head size 256 sliding layers 212 / 192 us, but its head size 512 global layers 1,969 / 3,964 us
(68 MB f16 at 35 GB/s, 36 MB q8_0 at 9 GB/s): flash attention per token 15.2 / 24.6 ms. The q8_0 decode path is slow
only for head size 512.

Split over the keys and 6 query heads per KV head (`mtl-fa-splitk.ps1`, 726b8f5d9 with a probe). `flash_attn_lpg`
gave few workgroups with few tokens (no split: 0.2-0.4x of the current path at 1 token). Now it splits the keys over
workgroups when the queries give fewer than `GGML_VK_LPG_FA_SPLIT_WG` (128); each split writes its unnormalized
output, max and sum, and upstream's `flash_attn_split_k_reduce` combines them. It also takes query-head ratios that
do not divide 16: Ternary Bonsai and Qwen3.8 27B have 24 query / 4 KV heads, so 6 per KV head (12 of 16 lanes busy);
they went to the generic shader before (prefill at depth 16384 about 420 GFLOPS against 1,960 for Qwen3.6).
FLASH_ATTN_EXT per call at KV 16384, f16 (test-backend-ops perf, 2 alternating rounds), the release / with the split
aiming at 128 workgroups, us:

| shape (hs, KV heads x query heads) | 1 token | 2 | 4 | 8 | 16 | 512 |
|---|---|---|---|---|---|---|
| Qwen3-Coder 128, 4 x 8 | 749 / 555 | 1,347 / 591 | 2,553 / 821 | 3,361 / 1,588 | 3,582 / 3,078 | 101,529 / 104,506 |
| Qwen3.6 256, 2 x 8 | 895 / 497 | 1,650 / 489 | 3,516 / 847 | 4,955 / 1,365 | 5,135 / 2,446 | 77,802 / 74,421 |
| Gemma-4 sliding 256, 8 x 2 | 1,848 / 1,925 | 3,991 / 1,905 | 3,593 / 1,941 | 5,795 / 2,039 | 5,864 / 3,005 | 122,895 / 128,301 |
| Gemma-4 global 512, 2 x 8 | 1,951 / 968 | 3,087 / 998 | 4,786 / 1,372 | 4,977 / 2,602 | 5,516 / 4,635 | 166,079 / 160,053 |
| Bonsai / Qwen3.8 256, 4 x 6 | 1,695 / 955 | 3,324 / 982 | 6,380 / 1,409 | 14,328 / 2,416 | 23,544 / 4,956 | 447,967 / 186,276 |

Aiming at 32, 64 or 128 workgroups is within 10%; 128 is a little ahead at 3-32 tokens. With 2 query heads per KV
head one token keeps 2 of 16 lanes busy (0.96x), so that shape starts at 2 tokens. A q8_0 cache still goes through
the f16 copy of the whole layer, which costs more than it saves at 1-2 tokens except for head size 512 (4,098 ->
3,470 us at 1 token); from 3 tokens it wins for head size 128 and for 256 with 6 or 8 query heads (1.2-1.4x), with 2
query heads only from 32. New defaults: f16 from 1 token (2 with 2 query heads), q8_0 from 1 (512), 3 (128, 256 with
6 or more) or 32. llama-bench `-fa 1` at depth 16384, f16 cache, release / new:

| model | tg | pp2 | pp4 | pp8 | pp512 |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 17.10 / 17.49 | 26.47 / 27.94 | 38.01 / 42.11 | 42.76 / 59.41 | |
| Ternary Bonsai 2.5 27B Q2_0 | 5.22 / 5.47 | | 15.58 / 20.14 | | 25.37 / 33.52 |

lavapipe, final code: 72 local cases (hs 128/256/512, 2 / 3 / 6 / 8 query heads per KV head, f16 and q8_0, 1-70
tokens) and the stock FLASH_ATTN_EXT cases of head size 128 / 256 / 512 (f16 153 / 94 / 64, q8_0 25 / 36 / 22) pass,
with the default split and with splits of 64 keys. A wrong sum in the split output fails 55 local cases with the
split on and none without (a constant added to the max cancels in the reduce, so it is no test); a wrong broadcast
lane fails the 57 at or above the new thresholds. A split whose keys are all masked (sliding window) ran the block
loop zero times, and lavapipe crashed on that loop with its barriers; such a workgroup now runs one masked block.

KLD after the split (`mtl-kld-splitk.ps1` on 63d64cd7d, base from the CPU with an f16 cache, -c 512, 10 chunks;
`-ub 4` / `-ub 1` 4 chunks, 2 for Bonsai). Fork / `GGML_VK_LPG_FA=0` (the generic flash attention) / the fork with
splits of 64 keys forced (`GGML_VK_LPG_FA_SPLIT_MIN=64`: at -c 512 the default 1024 never splits), mean KLD:

| model | `-ub 512` fork / off | `-ub 4` fork / off / split | `-ub 1` fork / off / split |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 0.01280 / 0.01351 | 0.01113 / 0.01121 / 0.01129 | 0.01113 / 0.01064 / 0.01129 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.00685 / 0.00696 | 0.00544 / 0.00533 / 0.00506 | 0.00544 / 0.00555 / 0.00506 |
| Ternary Bonsai 2.5 27B Q2_0 | 0.000161 / 0.000148 | 0.000112 / 0.000116 / 0.000112 | 0.000069 / 0.000070 / 0.000069 |

(The `-ub 512` column ran on 726b8f5d9 with the probe patch, which already had 6 query heads per KV head; CPU `-ub
256` noise floor 0.01092 / 0.00703 / 0.) All within one or two standard errors (Qwen3.6 about 0.0012, Qwen3-Coder
0.0003, Bonsai 0.00001), no nan. `flash_attn_lpg` computes each query on its own, so the fork gives the same logits
for `-ub 1` and `-ub 4` on the Qwen models.

q8_0 cache read directly (`mtl-fa-q8d.ps1`, 53b250506 with a probe). `flash_attn_lpg_q8` reads each 8-dim chunk of K
and V as the block scale and 4 16-bit words and converts them, instead of the f16 copy of the whole layer before the
kernel. FLASH_ATTN_EXT per call at KV 16384 (test-backend-ops perf, 2 alternating rounds), q8_0 through the copy (or
the generic path below its threshold) / direct, us; f16 for reference:

| shape (hs, KV heads x query heads) | 1 token | 2 | 4 | 8 | 16 | 32 | 512 | f16 at 1 / 512 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-Coder 128, 4 x 8 | 1,090 / 822 | 1,850 / 855 | 2,668 / 1,366 | 3,312 / 2,290 | 4,854 / 4,182 | 8,247 / 8,328 | 123,310 / 156,624 | 578 / 120,256 |
| Qwen3.6 256, 2 x 8 | 1,068 / 718 | 1,449 / 729 | 2,478 / 1,151 | 2,929 / 1,816 | 4,404 / 3,553 | 7,036 / 7,345 | 84,598 / 119,256 | 489 / 89,343 |
| Gemma-4 sliding 256, 8 x 2 | 1,670 / 1,700 | 3,147 / 2,375 | 3,163 / 2,341 | 4,762 / 2,478 | 9,127 / 3,969 | 12,570 / 8,878 | 136,322 / 163,383 | 1,932 / 132,213 |
| Gemma-4 global 512, 2 x 8 | 4,185 / 1,178 | 4,254 / 1,229 | 3,826 / 2,003 | 4,927 / 3,554 | 7,268 / 6,538 | 12,964 / 14,904 | 167,731 / 221,503 | 1,059 / 167,965 |
| Bonsai / Qwen3.8 256, 4 x 6 | 1,529 / 1,249 | 2,117 / 1,304 | 3,939 / 1,903 | 5,202 / 3,433 | 7,340 / 7,099 | 12,312 / 14,195 | 197,701 / 286,450 | 957 / 201,300 |

Direct wins up to 16 tokens; from 32 (with 2 query heads per KV head after 32) the copy is ahead, and at 512 by
1.2-1.45x: each chunk takes 5 16-bit loads and 8 conversions, so the kernel turns compute-bound. Direct is still
slower than f16 at 1 token (0.70x hs 128 to 0.90x hs 512), not faster as half the bytes would suggest. New default:
direct below 32 tokens (64 with 2 query heads per KV head), the copy from there (`GGML_VK_LPG_FA_Q8_COPY_N`).
llama-bench `-fa 1` at depth 16384 (2 rounds of `-r 2`), f16 / q8_0 copy / q8_0 direct:

| model | tg | pp4 | pp512 |
|---|---|---|---|
| Gemma-4 26B-A4B UD-IQ4_NL | 12.03 / 10.77 / 12.74 | 26.02 / 26.30 / 26.09 | 213.05 / 209.57 / 191.68 |
| Qwen3.6-35B-A3B UD-IQ3_S | 16.90 / 17.36 / 17.18 | 43.06 / 38.13 / 33.81 | 223.83 / 209.84 / 179.54 |

Gemma-4 tg with q8_0 is now faster than f16 (+5.9%). Qwen3.6 pp4 direct had one run at 22.6 with a 28.6 deviation
(the other round 45.0 against 40.3 for the copy), so that cell is noise; pp512 direct is the probe with direct at 512
tokens, which the default does not use. lavapipe: the local q8_0 cases (1-70 tokens) and the stock q8_0 cases of head
size 128 / 256 / 512 pass with the default and with splits of 64 keys; swapping two words of K or reading the next
block's scale for V fails every case that reads directly (35 with direct forced; 31 with the defaults, which leave
1 token with 2 query heads per KV head to the generic path and 33 and 70 tokens to the copy).

KLD of the direct read (`mtl-kld-q8d.ps1`, a4f94741b, driver 32.0.101.9028): base from the CPU (`-ngl 0
--no-op-offload`, f16 cache, 10 chunks), `-c 512 -fa 1`, every Vulkan run with a q8_0 cache (4 chunks, Bonsai 2),
mean KLD direct / through the copy / `GGML_VK_LPG_FA=0`:

| model | `-ub 1` | `-ub 4` | `-ub 16` | CPU `-ub 256` (f16) |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 0.00893 / 0.01024 / 0.00953 | 0.00893 / 0.01024 / 0.00883 | 0.00910 / 0.00913 / 0.00889 | 0.01012 |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 0.00561 / 0.00560 / 0.00573 | 0.00561 / 0.00560 / 0.00565 | 0.00569 / 0.00531 / 0.00580 | 0.00625 |
| Ternary-Bonsai-2.5-27B Q2_0 | 0.000082 / 0.000084 / 0.000086 | 0.000158 / 0.000165 / 0.000178 | 0.000151 / 0.000140 / 0.000153 | 0.0 |

All within noise; splits of 64 keys (`GGML_VK_LPG_FA_SPLIT_MIN=64`) at `-ub 1` / `-ub 4`: 0.00913 (Qwen3.6), 0.00598
(Qwen3-Coder), 0.000085 / 0.000141 (Bonsai). Same top token 96-100% everywhere.

## Prefill flash attention for head size 64 with sinks (gpt-oss)

gpt-oss (head size 64, 8 query heads per KV head, attention sinks, a sliding window of 128 in half the layers) ran
upstream's generic shader: `flash_attn_lpg.comp` had only head size 128 / 256 / 512 and no sinks. It now has head size
64 (8 subgroups like 128; `flash_attn_lpg64`, and `flash_attn_lpg64_q8` reading a q8_0 cache directly below 32 tokens)
and the sinks: without a split the kernel adds exp(sink) to the row sum (rescaling the output when the sink is the
larger), with a split upstream's split-K reduce does it (its sinks flag was 0 for the lpg path). The sliding window
layers read only the keys inside the window, as before for the other head sizes. lavapipe: FLASH_ATTN_EXT head size
64 / 128 / 256 / 512 with and without sinks, f16 and q8_0, 226 / 294 / 131 / 84, the same with splits of 64 keys; a
wrong sink sum fails the 64 sinks cases only, the reduce without the sinks flag fails the 64 split cases.

`mtl-fa-gptoss.ps1`, 4afebe3c1 + the change, driver 32.0.101.9150, gpt-oss-20b UD-Q4_K_XL, early pool 4096 MB, `-fa
1`, 3 alternating rounds, median t/s, `GGML_VK_LPG_FA=0` (generic) / on (gpt-oss has only head size 64, so the knob
turns off exactly the new path). test-backend-ops FLASH_ATTN_EXT 6135/6135, with splits of 64 keys 2066/2066.

| test | f16 generic | f16 lpg | q8_0 generic | q8_0 lpg |
|---|---|---|---|---|
| pp512 | 351.2 | 363.4 (1.03x) | 332.6 | 354.4 (1.07x) |
| tg128 | 25.8 | 24.6 (0.95x) | 23.9 | 25.0 (1.05x) |
| pp512 @ d16384 | 103.5 | 197.5 (1.91x) | 113.6 | 196.5 (1.73x) |
| pp4 @ d16384 | 26.4 | 32.7 (1.24x) | 29.8 | 33.8 (1.13x) |
| tg32 @ d16384 | 13.2 | 18.3 (1.39x) | 17.8 | 19.9 (1.11x) |

tg128 at depth 0 is noise (f16 runs 23.3-26.4 / 21.8-26.2). `-fa 0` at depth 16384: pp512 78.5, tg32 15.5. Perf
logger, q8_0 cache, depth 16384, FLASH_ATTN_EXT per call in the 12 global layers (sliding layers): pp512 248,329 ->
107,902 us (4,561 -> 1,345), pp4 3,694 -> 2,026 us (132 -> 81), 1 token 1,499 -> 1,077 us (80 -> 74).

KLD against the CPU (`mtl-kld-rebase.ps1`, 20 chunks at `-ub 512`, 4 at `-ub 4`), mean KLD lpg on / off: f16
0.00570 / 0.00571, q8_0 0.00666 / 0.00882, q8_0 `-ub 4` 0.00734 / 0.00815, `-ub 4` with splits of 64 keys 0.00391 /
0.00350 (CPU `-ub 256` 0.0, CPU q8_0 0.00770 on Lunar Lake). Same top 95.2-96.5% everywhere.

## Flash attention per head size on Meteor Lake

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

## Flash attention token generation: row split and GQA fold (Meteor Lake)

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

## Flash attention vs `-fa 0` on Meteor Lake: per-call times and what was tried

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

Attention breakdown (`mtl-attn.ps1`, 21094e517 with a perf logger probe that adds the SOFT_MAX shape; f16 cache,
one run each, last graph; SOFT_MAX GB/s counts 8 bytes per element). FLASH_ATTN_EXT vs the f16 matmuls of `-fa 0`
(KQ + KQV):

| model | test | graph ms `-fa 0` / `-fa 1` | flash attention ms, TFLOPS | `-fa 0` matmuls ms, TFLOPS | SOFT_MAX ms (share), GB/s |
|---|---|---|---|---|---|
| Qwen3.6 (hs 256) | pp512 | 1906.8 / 2062.3 | 34.9, 1.23 | 27.9, 1.54 | 7.0 (0.4%), 53.6 |
| | pp512 d8192 | 2503.3 / 3132.9 | 1252.4, 0.58 | 489.6, 1.49 | 95.9 (3.8%), 59.9 |
| | pp2048 `-ub 2048` | 6950.0 / 6597.2 | 434.6, 1.58 | 440.8, 1.56 | 225.3 (3.2%), 24.6 |
| Gemma-4 (hs 256 + 512) | pp512 | 1866.3 / 1833.4 | 109.7, 1.37 | 97.4, 1.54 | 16.2 (0.9%), 63.2 |
| | pp512 d8192 | 2582.0 / 4663.9 | 2693.0, 0.39 | 666.4, 1.58 | 94.1 (3.6%), 57.2 |
| | pp2048 `-ub 2048` | 8377.5 / 8135.6 | 1977.7, 1.22 | 1456.1, 1.65 | 580.2 (6.9%), 27.9 |
| gpt-oss (hs 64) | pp512 | 1715.9 / 1554.9 | 93.8, 1.10 | 99.7, 1.03 | 52.2 (3.0%), 61.7 |
| | pp512 d8192 | 3341.3 / 2603.5 | 1083.1, 0.88 | 1408.9, 0.67 | 460.7 (13.8%), 64.7 |
| | pp2048 `-ub 2048` | 8301.0 / 6226.7 | 762.7, 2.16 | 1339.2, 1.23 | 2073.3 (25.0%), 24.9 |

The perf logger counts the flash attention FLOPs for the whole KV length. At depth 0 the causal mask hides about half
of each batch and the shader skips those blocks (mask opt), so the real rate there is about half the printed one:
Qwen3.6 pp512 1.23 -> about 0.62, pp2048 1.58 -> about 0.79; at depth 8192 about 97% is visible (0.58 -> 0.56). So the
shader runs about 0.55-0.8 TFLOPS at every depth, and `-fa 0` (1.5 TFLOPS, computes the masked half too) only loses
at depth 0 because it does twice the work there. Not memory traffic: the head size 256 tile with 4 rows was faster
than 8 rows at KV 8192 (195 -> 121 ms per call, see the Xe-LPG prefill tiles), although 4 rows read K and V twice
as often.

Subgroup reductions and f16 accumulation in the flash attention prefill (tried, not changed). On Intel the shader
reduces row max, row sum and the output through shared memory with barriers. `fa-sg-probe` (not committed) let
Xe-LPG prefill use subgroup reductions (subgroup 32 or 16, one row group per subgroup) or f16 accumulation.
test-backend-ops FLASH_ATTN_EXT 32/32 for all settings on Meteor Lake. `mtl-fa-sg.ps1`, pp512 at depth 8192,
`-ub 512`, f16 cache:

| setting | instructions / scratch (Qwen3.6) | FLASH_ATTN ms per graph Qwen3.6 / Gemma-4 | t/s Qwen3.6 / Gemma-4 |
|---|---|---|---|
| `-fa 0` | - | - | 209.5 / 198.5 |
| default | 5940 / 0 | 1236, 1222 / 2159, 2078 | 165.3 / 132.1 |
| subgroup 32 | 12968 / 11744 | 7424, 7509 / 8306, 8452 | 55.1 / 51.2 |
| subgroup 16 | 8970 / 4512 | 2639, 2566 / 6676, 6946 | 111.7 / 58.8 |
| f16 accumulation | 5659 / 0 | 1206, 1204 / 1989, 1986 | 162.3 / 137.5 |

t/s median of 3 alternating rounds (`-r 1`). The subgroup shuffles spill 4.5-11.7 KB of registers and are 2-6x
slower; f16 accumulation saves 2-8% of the flash attention time, within the noise in t/s, and would need an accuracy
check. Neither closes the gap to `-fa 0` at depth; that would take a new prefill kernel.
Pipeline stats: no spill in the flash attention (4422-5969 instructions) or soft_max (8381) pipelines.

SOFT_MAX (tried, not changed). In the models it ran 53-65 GB/s (8 bytes per element) for rows of 512, 768, 1536,
2304, 2560 and 8704 floats, but 9-34 GB/s for rows of 1024 (gpt-oss), 2048, 3072 and 4096 (`mtl-softmax-stride.ps1`).
Starting each row at another column block (`softmax-rot-probe`, test-backend-ops SOFT_MAX 241/241) changed nothing
except gpt-oss at 2048 (28 -> 33-40 GB/s). In test-backend-ops with the same shapes (`softmax-perf-cases`), SOFT_MAX ran
61-67 GB/s (src + mask + dst) for most of them, in-place or not, also 2048 x 2048 x 16 (about 8 ms per call vs 22 ms
in the model); 4096 x 4096 x 16 ran 54 (64 in-place) and 1024 x 1024 x 64 ran 38 GB/s (about 7 ms vs 46-60 ms in
the model). So the shader is not the cause. Found later: the compute buffer is allocated after the weights, and
such buffers are slow for this kernel; see "Buffers allocated after the weights" below.

-fa 0 vs -fa 1 again (`mtl-fa-check.ps1`, 21094e517, `-r 1`, median of 3 alternating rounds): see the table in
README-igpu.md "Recommended settings". With short context `-fa 1` is the same or faster for all three models; at
depth 8192 `-fa 0` stays ahead for Qwen3.6 (pp512 211.3 vs 164.3) and Gemma-4 (205.2 vs 131.5).

## Buffers allocated after the weights (SOFT_MAX 4x slower) on Meteor Lake

In the models SOFT_MAX of the KQ matrix (`-fa 0`) took 0.64-0.93 us per row (rows of 1024 and 2048 floats, 12-26
GB/s), in a small test-backend-ops graph of the same shape 0.15-0.26 us (43-65 GB/s). The time grows with the
number of rows, not with their length. Checked one at a time, each with a probe (timestamps around the node,
`GGML_VK_PROBE_TS`), none of these was the cause:

- the perf logger (the timestamps give the same times), host memory, graph optimize / fusion
- the mask (f32 like the models or f16), in place, sinks (gpt-oss), a causal 0 / -inf mask, wide logits (scale up
  to 32 in the small graph; scale 0.0001 in the models)
- clocks or power: every layer is equally slow, the KQ matmul just before runs as fast as in the small graph, 16
  spinning CPU processes or `-t 1` change nothing
- caches / TLB state left by the ops before: SOFT_MAX run twice in a row is slow both times; 2-3 GB read before the
  KQ matmul in the small graph costs 0-20%
- the dispatch: pipeline, workgroups, descriptor ranges and push constants are the same as in the small graph
- the buffer of the model: SOFT_MAX on a copy of KQ and the mask in a buffer allocated at the first softmax is just
  as slow; the copy itself (132 MB) takes 5.1 ms in both, so plain bandwidth is the same

Reproduced in the small graph by allocating other buffers first (zero-filled, never read), 1024 x 1024 x 32 / 1024 x
1024 x 64 with sinks, us per row:

| allocated before KQ | 0 | 12 GB | 13-14 GB | 15 GB | 16 GB | 20 GB | 16 GB after KQ |
|---|---|---|---|---|---|---|---|
| us per row | 0.15 / 0.20 | 0.17 / 0.21 | 0.15-0.68 | 0.67 / 0.91 | 0.68 / 0.93 | 0.69 / 0.94 | 0.16 / 0.20 |

The threshold moved between runs (14 GB fast in one run, slow in the next), heap usage stayed far below the budget
(16.5 of 27.3 GB), free RAM was 12-22 GB, and the GPU address is not it either (the models' KQ sits 11.2 GB into the
range and is slow). The models allocate 11-12 GB of weights (and read the model file) before the compute buffer.
Likely the driver or OS backs early allocations with large pages and later ones with small pages once contiguous
memory runs low (not checked directly). In the models, SOFT_MAX on a copy in a buffer allocated at device init
(`softmax-reserve-probe`, `mtl-softmax-reserve.ps1`) ran 0.149-0.262 us per row, the same as in the small graph.

Change: `GGML_VK_EARLY_POOL_MB=<n>` allocates n MB at device init; once a backend buffer with weights exists, device
buffers (compute buffer, KV cache, prealloc) are placed in it (first fit, freed ranges merged); what does not fit is
allocated as before. `mtl-early-pool.ps1`, 79c29acc2 + patch, pool 3072 MB, `-r 1`, median of 3 alternating
rounds, t/s off / pool:

| model | pp512 `-fa 0` | pp512 `-fa 1` | tg128 `-fa 0` / `-fa 1` | pp2048 `-ub 2048 -fa 0` | pp2048 `-ub 2048 -fa 1` |
|---|---|---|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 401.2 / 423.0 | 415.3 / 434.3 | 30.5 / 31.2, 31.1 / 30.7 | 255.6 / **323.3** (+26%) | 365.5 / 367.8 |
| gpt-oss-20b UD-Q4_K_XL | 318.5 / 319.7 | 327.3 / 332.8 | 21.3 / 21.9, 22.2 / 21.9 | 239.8 / **293.0** (+22%) | 356.1 / 352.3 |
| Qwen3.6-35B-A3B UD-IQ3_S | 272.8 / 275.3 | 264.8 / 277.0 | 20.9 / 20.7, 20.4 / 20.6 | 279.6 / **316.2** (+13%) | 307.4 / 313.8 |
| Gemma-4 26B-A4B UD-IQ4_NL | 322.0 / 340.9 | 358.9 / 360.3 | 16.2 / 16.2, 16.6 / 16.0 | 306.7 / **342.9** (+12%) | 300.1 / **338.5** (+13%) |

Perplexity on README-igpu.md (4 x 512, `-fa 0`) is identical with and without the pool for all four models. Per op,
Qwen3-Coder pp1024 `-ub 1024 -fa 0` (perf logger, last graph): SOFT_MAX 1062 -> 247 ms, the other ops within
+-5-15% (noise of single perf logger runs), sum of the ops 3404 -> 2592 ms (-24%). Off by default because the pool
takes its RAM for the whole run.

Pool size (`mtl-pool-size.ps1`, llama-perplexity on README-igpu.md and docs/igpu joined, one chunk, `-b 2048 -ub
2048`, pool 6144 MB, one run each). A first try with 8192 MB got no pool at all: one allocation may not be that large
(`Requested buffer size exceeds device buffer size limit`), so the pool is now allocated in blocks below
min(maxMemoryAllocationSize, maxBufferSize), and a buffer is placed inside one block. Compute + KV as llama.cpp
prints them, the pool's peak, and the time of the chunk off / pool (perplexity identical in all 16 cases):

| model | `-c` | `-fa` | compute + KV MB | pool peak MB | did not fit | s off / pool |
|---|---|---|---|---|---|---|
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 4096 | 0 | 3403 + 384 | 3813 | 0 | 30.9 / 19.6 (-37%) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 4096 | 1 | 1539 + 384 | 1947 | 0 | 28.6 / 25.3 (-12%) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 16384 | 0 | 1547 + 1536 | 4868 | 5 | 407.0 / 389.0 (-4%) |
| Qwen3-Coder-30B-A3B UD-Q2_K_XL | 16384 | 1 | 1587 + 1536 | 3147 | 0 | 366.6 / 349.2 (-5%) |
| gpt-oss-20b UD-Q4_K_XL | 4096 | 0 | 3420 + 150 | 3609 | 0 | 22.1 / 17.8 (-19%) |
| gpt-oss-20b UD-Q4_K_XL | 4096 | 1 | 1956 + 150 | 2146 | 0 | 15.0 / 14.9 (-1%) |
| gpt-oss-20b UD-Q4_K_XL | 16384 | 0 | 2911 + 438 | 4937 | 0 | 318.8 / 356.6 (+12%) |
| gpt-oss-20b UD-Q4_K_XL | 16384 | 1 | 2004 + 438 | 2482 | 0 | 92.0 / 89.9 (-2%) |
| Qwen3.6-35B-A3B UD-IQ3_S | 4096 | 0 | 2668 + 80 | 2831 | 0 | 17.4 / 17.0 (-3%) |
| Qwen3.6-35B-A3B UD-IQ3_S | 4096 | 1 | 2244 + 80 | 2396 | 0 | 17.1 / 16.3 (-4%) |
| Qwen3.6-35B-A3B UD-IQ3_S | 16384 | 0 | 2472 + 320 | 2887 | 0 | 97.2 / 81.5 (-16%) |
| Qwen3.6-35B-A3B UD-IQ3_S | 16384 | 1 | 2292 + 320 | 2684 | 0 | 108.4 / 105.2 (-3%) |
| Gemma-4 26B-A4B UD-IQ4_NL | 4096 | 0 | 2896 + 720 | 3673 | 0 | 18.8 / 18.8 (0%) |
| Gemma-4 26B-A4B UD-IQ4_NL | 4096 | 1 | 2472 + 680 | 3195 | 0 | 19.3 / 18.7 (-3%) |
| Gemma-4 26B-A4B UD-IQ4_NL | 16384 | 0 | 2816 + 1080 | 3960 | 0 | 106.7 / 87.4 (-18%) |
| Gemma-4 26B-A4B UD-IQ4_NL | 16384 | 1 | 2520 + 920 | 3483 | 0 | 121.3 / 116.0 (-4%) |

The peak is the printed compute + KV plus 30-200 MB (prealloc), more where the compute buffer grows during the run
(gpt-oss 16384 `-fa 0`: 2911 -> 4460 MB; Qwen3-Coder 16384 `-fa 0`: 5 buffers did not fit in 6 GB after it grew).
The 3072 MB recommended first is too small for most of these. gpt-oss 16384 `-fa 0` was slower once; one run each,
noise 5-10%.

## Long context prefill on Meteor Lake (flash attention)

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

## Qwen4 prompts: n_kv-wide mask instead of row lists (Meteor Lake)

See lunar-lake.md for the cause. `mtl-qwen4-deep.ps1` (dd5be39c6): at depth 32768 the pp512 graph takes 3,797 ms, the
attention over the row lists 2,072 ms of it (54.6%), at depth 0 81 ms; decode at 32768 92.5 ms per token, attention,
top-k and indexer 9.2 ms. An f16 cache does not help (`mtl-qwen4-kv.ps1`: pp512 0.945x, attention 2,018 -> 2,108 ms),
nor `GGML_VK_GDN_COPY_V=512` (pp1024 / pp2048 0.971x / 0.977x; the Meteor Lake default stays off). llama-server log of
an agent session (`server-log-check.ps1`, 14 requests at 30-45k tokens): only the first request processed its whole
prompt, the others 41-1,628 new tokens (95-99% from the cache), prompt processing 24% of the time.

Prompts with the n_kv-wide mask, decode with the lists (`qwen4-qsa-mask.ps1`, 6c64bdd46, 2 rounds, -b 2048 -ub 512):

| test | lists (before) | prompts with the mask | mask for all |
|---|---|---|---|
| pp512 d0 | 304.8 | 295.2 (0.969x) | 313.2 |
| pp512 d8192 | 155.8 | 223.0 (1.432x) | 225.8 |
| pp512 d32768 | 114.9 | 138.9 (1.208x) | 136.2 |
| tg64 d0 | 15.08 | 14.46 | 15.41 |
| tg64 d8192 | 14.37 | 11.86 | 13.54 |
| tg64 d32768 | 13.50 | 13.36 | 13.45 |

tg64 at depth 8192 with the change: 10.30 and 13.42 in the two rounds (the lists 13.94 / 14.80); decode runs the same
graph as before, so the first round is taken as noise. pp512 at depth 0 0.969x: 311.1 and 279.3 in the two rounds.

## Qwen4 row lists on the Xe-LPG flash attention kernel

Where the row-list attention spent its time (`qwen4-fa-probe.ps1`, branch igpu-qsa-fa-probe with
`GGML_VK_PROBE_FA_LOG=1`): the lists went to the generic scalar kernel (Br 8, Bc 32, q8_0 read in place, the K/V copy
is off on Xe-LPG), whose time follows the live cells (test-backend-ops at the Qwen4 prompt shape, 64 lists of 8
tokens, 2048 kept cells per token, q8_0: 66.5 / 238.6 / 538.0 ms per call for 2304 / 8448 / 18432 live cells); the
mask took `flash_attn_lpg`, which computed every block in range (245 ms at 33280 cells and 512 tokens).

`flash_attn_lpg.comp` now reads the cache cell of each key from the list (KV_ROWS variants, head size 128 / 256, f16
or q8_0 in place) and skips the blocks of 64 keys whose mask is -inf for every query of the workgroup (the mask is
scanned once at the start; the mask path gets the skip too). lavapipe (width 512, `GGML_VK_LPG_FA=1`,
`GGML_VK_FA_NO_KV_COPY=1`): row-list tests 186/186, 68 shapes on the new kernel (20 q8_0); a wrong cell or a wrong
skip bit: 117/186. `mtl-lpg-rows.ps1` (d2452a87f), us per call, new kernel / generic:

| case | q8_0 | f16 |
|---|---|---|
| list 18432, 2304 live | 23,853 / 63,688 (2.67x) | 12,959 / 70,354 (5.43x) |
| list 18432, 8448 live | 73,215 / 235,874 (3.22x) | 51,104 / 247,355 (4.84x) |
| list 18432, 18432 live | 157,129 / 509,892 (3.25x) | 115,439 / 537,604 (4.66x) |
| list 2304, 2304 live | 18,816 / 66,019 (3.51x) | 11,928 / 64,688 (5.42x) |
| mask, 33280 cells, 512 tokens (random mask) | 238,617 / 222,509 (0.93x) | 185,659 / 181,210 (0.98x) |

A random mask leaves no block empty, so the skip only costs its scan there; the QSA mask of the model has empty
blocks: pp512 at depth 32768 with the mask 150 t/s against 126 on the build without the skip. With the model (same
run, 2 rounds), pp512 d8192 / d32768: lists 195 / 168, mask 222 / 150, lists on the generic kernel 144 / 116.

Where to switch (`mtl-qsa-rows-min.ps1`, 41ced0cbc, 2 rounds rotating, -b 2048 -ub 512, t/s; the runs were noisy,
r16k equals the mask below 16384 cells and still read 222 against 213):

| test | mask | `LLAMA_QSA_PROMPT_ROWS=16384` | `=1` (lists) | mask, decode lists on the generic kernel |
|---|---|---|---|---|
| pp512 d8192 | 213.2 | 222.4 | 225.5 | 198.0 |
| pp512 d16384 | 172.9 | 162.6 | 171.7 | 170.0 |
| pp512 d32768 | 145.7 | 177.0 | 167.7 | 142.8 |
| tg64 d0 | 14.61 | 14.90 | 15.14 | 14.22 |
| tg64 d32768 | 11.80 | 11.94 | 12.35 | 12.38 |

Equal at 16384, the lists 1.15-1.2x at 32768, so `LLAMA_QSA_PROMPT_ROWS=16384` on Meteor Lake. Decode on the new
kernel: 11.8-12.4 against 12.4 (the rounds ranged 11.1-12.7), kept. On Lunar Lake the lists take the Xe decode kernel
with f16 or the generic one with q8_0 and do not win (`qwen4-f16-lists.ps1`: f16 lists 1.01-1.02x of q8_0 with the
mask at depth 8192 / 32768; see lunar-lake.md).
