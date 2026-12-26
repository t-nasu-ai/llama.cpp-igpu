# Roadmap

[Back to README-igpu.md](../../README-igpu.md)

- Qwen3.5/3.6: the new recurrent state is still written to the op output and then copied into the cache (`CPY`),
  about 0.6-0.8 ms per token on Lunar Lake. Writing it straight into the cache needs a change to the op.
- IQ2_S / IQ3_S expert mat-vecs: issue the next grid index load before the current grid lookup, to break the chain
  of dependent loads (the largest part of the decode cost in the grid probe in [lunar-lake.md](lunar-lake.md)). Upper bound about 1.5% of tg on Lunar Lake
  (IQ2_S gate/up 50 us per call at 4 rows, about 44 us with no decode at all).
- Lunar Lake MoE prefill: the weight decode is 6-7 tenths of MUL_MAT_ID at pp512 (up to +40-52% pp512 without it);
  tiles, grid layouts and wider loads did not help (see "MoE prefill matmul: the weight decode" in
  [lunar-lake.md](lunar-lake.md)). Left: load the next K block into registers before the multiply (at most about
  +19% pp512 for Qwen3.6), or split the Gated DeltaNet calls so that `-ub 2048` pays off. Paused.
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
- After the rebase onto upstream 6f5774124 (2026-12-21, just before the runtime shader compile #33639): upstream
  #31764 (IQ4_NL MMQ) and #30641 (Xe2 decode kernels reading q8_0 / q4_0) replace the fork's versions; the fork's
  IQ1 / IQ2 / IQ3 MMQ lines sit in upstream's MMQ pipeline code, its GQA fold for Xe-LPG in upstream's `gqa_group`,
  its mask skip in upstream's phase 2. The MUL_MAT_ID mat-vec path rejects an ids view at an unaligned offset (an
  assert in upstream's code at this base, lifted later by #34679). `test-backend-ops` passes on lavapipe (subsets),
  Lunar Lake and Meteor Lake (MUL_MAT 2958, MUL_MAT_ID 1510, FLASH_ATTN_EXT 6135, GATED_DELTA_NET 98). llama-bench
  old vs new: Lunar Lake within 3% except a q8_0 cache at 2-16 tokens at depth 16384 (0.94-0.98x, upstream's decode
  kernel; see lunar-lake.md); Meteor Lake (135H, driver 9150) pp512 / tg128 1.00-1.05x.
- Meteor Lake, MTP with Gemma-4: the 4-token verify costs 2x a token, the MoE mat-vec 4.6x. A grouped MoE mat-vec
  that reads each shared expert once (4 tokens use 57-68% of 4 x 8 experts) was not faster; the cause is open (see
  meteor-lake.md). Left: flash attention for 2-8 tokens with 2 query heads per KV head (Gemma-4 sliding layers).
- Meteor Lake: IQ2_XS / IQ3_XXS MMVQ not measured (off by default there, `GGML_VK_FORCE_MMVQ=1`). IQ2_XXS is on:
  Qwen3.6-35B-A3B UD-IQ2_XXS tg128 18.55 (fp16 for IQ2_XXS) vs 19.70 t/s (MMVQ forced), 4 alternating rounds, f32e39e.
- Lunar Lake: the phase 2 shape of the flash attention decode costs Qwen3.6-35B-A3B about 0.8% at depth 12288
  (see "Dense 27-31B models"), probably too few workgroups with 2 KV heads. Choosing the shape by KV heads x head size
  needs a second phase 2 pipeline chosen at dispatch; not planned unless a model loses more.
- Meteor Lake: Q2_0 MMVQ not measured (fp16 path by default; `q2_0-probe.ps1` compares it with `GGML_VK_FORCE_MMVQ=1`).
- Meteor Lake, flash attention: the direct q8_0 read is slower than the f16 copy from 32 tokens (0.69-0.83x at 512),
  since each 8-dim chunk takes 5 16-bit loads and 8 conversions; a q8_0 x int8 Q path (dot products on the quantized
  values) could make it the prefill path too. The split over the keys and the direct read for few tokens are done
  (meteor-lake.md).

## Not planned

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
