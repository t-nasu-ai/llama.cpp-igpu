# Knobs for experiments

[Back to README-igpu.md](../../README-igpu.md)

Environment variables read by the Vulkan backend of this fork. They are for A/B runs; the defaults are the measured best for each GPU.

## Knobs for experiments (Vulkan, MMVQ)

- `GGML_VK_FORCE_MMVQ=1` / `GGML_VK_DISABLE_MMVQ=1`: always / never use the integer dot mat-vec path
- `GGML_VK_XE2_MMVQ_LEGACY=1`: upstream MMVQ selection and launch shapes on Xe2
- `GGML_VK_MMVQ_ROWS`, `GGML_VK_MMVQ_ID_ROWS`: rows per workgroup, e.g. `4` or `q3_K=4,iq3_s=16`
- `GGML_VK_MMVQ_WG`, `GGML_VK_MMVQ_ID_WG`: `subgroup` or `large`, same syntax
- `GGML_VK_MMVQ_LANES`, `GGML_VK_MMVQ_ID_LANES`: lanes per row in the single-subgroup MMVQ shader, e.g. `iq3_s=4`
  (default: the whole subgroup works on one row, except IQ3_S and IQ4_NL MoE on Xe2 which use 8; `iq3_s=16` turns that off).
- `GGML_VK_NO_MOE_W_FUSE=1`: MoE prefill in `mul_mm.comp` (Xe2 f16 XMX path) `mul_mmq.comp` and `mul_mmq_reg_id.comp` (Xe-LPG MMQ, register / int8): run the MUL with the router weights (and a
  per-expert scale) and the ADD_ID with the experts' biases as separate ops instead of in the MUL_MAT_ID store
- `GGML_VK_MOE_FUSE_MMVQ=1`: on Intel, use upstream's fused MoE down projection + expert sum (MOE_DOWN_SUM, #33745)
  also where the regular path takes MMVQ (default: such a down projection stays on MMVQ).
  Needs subgroup shuffle; lanes x values per lane must be a multiple of 32, other values are ignored.
- `GGML_VK_MMVQ_SG`: subgroup size for the MMVQ pipelines (Intel), e.g. `16`
- `GGML_VK_MMVQ_DEBUG=1`: log once per shape whether a mat-vec took the MMVQ path and why
- `GGML_VK_MXFP4_MMVQ_WORD=0`: MXFP4 MoE mat-vec with single-byte loads and the shared table, the shader before (default:
  word loads and table-free decode on Xe-LPG iGPUs with the Windows driver and on Xe2); `=1` the word loads on any GPU
- `GGML_VK_XE1_MMVQ_LEGACY=1`: upstream MMVQ selection on Xe-LPG iGPUs with the Windows driver (fp16 for every type,
  also no large workgroup for MXFP4 MoE and dense Q8_0 / Q6_K)

## Knobs for experiments (Vulkan, MMQ / prefill, GPUs without matrix cores)

- `GGML_VK_WT_<NAME>="BLOCK,BM,BN,BK,WM,WN,WMITER,TM,TN,TK,WARP"`: matmul warptile, `NAME` one of `L M S`, `L_MMQ M_MMQ`,
  `L_INT M_INT`, `L_INT_K M_INT_K`, and for MoE `ID_L ID_M MMQID_L MMQID_M ID_INT_L ID_INT_M ID_INT_K_L ID_INT_K_M`.
  BM/BN must stay the same; invalid shapes are ignored with a warning. `GGML_VK_WT_PRINT=1` prints the tiles in use.
- `GGML_VK_MMQID_K_SG=<n>`: subgroup size of the MoE integer dot matmul for the K-quants and IQ1-IQ3 (default: 8 on
  Xe-LPG iGPUs, 16 elsewhere)
- `GGML_VK_MMQID_BK=<n>`: K blocks per shared memory load (BK_STEP) of the MoE integer dot matmul, for all types
  (default: 2 for Q2_K / Q3_K on Xe-LPG iGPUs, 1 otherwise)
- `GGML_VK_MMQID_REG=0` / `=1`: MoE Q2_K / Q3_K prefill with the register matmul (weights read in place) off / on (default:
  on for Xe-LPG iGPUs only; needs integer dot and subgroup size 16)
- `GGML_VK_LPG_FA=0` / `=1`: prefill flash attention kernel for head size 128, 256 and 512 with f16 K/V or a q8_0 cache
  through an f16 copy (`flash_attn_lpg.comp`)
  off / on (default: on on Xe-LPG)
- `GGML_VK_LPG_FA_ROWS=0`: K/V row lists (Qwen4 QSA) stay on the generic flash attention kernel instead of
  `flash_attn_lpg` (Meteor Lake; 2.7-5.4x slower per call)
- `GGML_VK_FA_NO_KV_COPY=1`: flash attention reads K/V in place on any device, no f16 or compacted copy (to test the
  in-place kernels, e.g. the q8_0 row lists on lavapipe with `GGML_VK_LPG_FA=1`)
- `GGML_VK_LPG_FA_MIN_N=<n>`: tokens from which `flash_attn_lpg` runs with an f16 cache (default: 1, with 2 query heads
  per KV head: 2)
- `GGML_VK_LPG_FA_Q8_COPY_N=<n>`: a q8_0 cache is read directly by `flash_attn_lpg_q8` below n tokens and goes
  through the f16 copy of the layer from n (default: 32, with 2 query heads per KV head: 64); replaces
  `GGML_VK_LPG_FA_Q8_MIN_N`
- `GGML_VK_LPG_FA_SPLIT_WG=<n>`: `flash_attn_lpg` splits the keys over workgroups until about n workgroups run (default:
  128; 0: no split); `GGML_VK_LPG_FA_SPLIT_MIN=<n>`: keys per split at least (default: 1024)
- `GGML_VK_MMQID_W8=0`: MoE IQ2_S / IQ3_S / MXFP4 prefill converted to int8 for the register matmul off (default: on where
  `GGML_VK_MMQID_REG` is on)
- `GGML_VK_MMQID_W8_MB=<n>`: MB of converted weights per step; as many experts as fit are converted at a time
  (default: 256)
- `GGML_VK_MMQID_W8_MIN_ROWS=<n>`: mean rows per expert (tokens * experts used / experts) from which MoE IQ2_S / IQ3_S /
  MXFP4 use the int8 conversion, MMQ below (default: 48; replaces `GGML_VK_MMQID_W8_MIN_TOKENS`)
- `GGML_VK_MMQ_IL=0` / `=1`: interleaved DP4a chains in the dense Q8_0 integer dot matmul off / on (default: on for
  Xe-LPG iGPUs only)
- `GGML_VK_MMQ_SWZ=<g>`: tile order of the dense integer dot matmul: each tile of A (weights) does g tiles of B one
  after another; 1 is A tiles first, as upstream (default: 8 on Xe-LPG iGPUs, 1 elsewhere)
- `GGML_VK_MMQ_REG=0` / `=1`: dense Q8_0 / Q4_K / Q5_K / Q6_K prefill with the register matmul (weights converted to
  int8 first) off / on (default: on for Xe-LPG iGPUs only; needs integer dot and subgroup size 16)
- `GGML_VK_MMQ_REG_Q5_0=0`: dense Q5_0 back on MMQ (the register matmul needs an even number of blocks per row).
- `GGML_VK_MMQ_REG_Q5K=0` / `GGML_VK_MMQ_REG_Q6K=0`: dense Q5_K / Q6_K back on MMQ (the other types stay on the
  register matmul)
- `GGML_VK_MMQ_REG_WG4=<n>`: tokens from which the register matmul runs 4 subgroups per workgroup instead of 1
  (default 1536)
- `GGML_VK_EARLY_POOL_MB=<n>`: allocate n MB at device init, before the weights, and place the buffers allocated once
  weights exist (compute buffer, KV cache, prealloc) in it; what does not fit is allocated as before (default 0, off).
  Meteor Lake, models of 10 GB or more: compute buffer + KV buffers (printed at startup) + about 512 MB, e.g. 4096;
  Lunar Lake: no consistent gain, keep off. Allocated in blocks below the device's allocation limit; a buffer must
  fit in one block. The log at exit prints the peak use (`-lv 4`; llama-bench hides it).
- `GGML_VK_SUBGROUP_OVERRIDE="matmul=16,!iq3_s_q8_1=8"`: subgroup size by pipeline name substring; `!` also replaces a
  size the backend already pins. Check results with `test-backend-ops` under the same setting.
- `GGML_VK_XE_FA_NO_MASK_SKIP=1`: the Intel flash attention decode kernels do not skip KV chunks that are masked for every row (SWA)
- `GGML_VK_XE_FA_DECODE_MAX_N=N`: the Intel flash attention decode kernels run up to N tokens (default 8; q8_0 cache 32,
  16 at head size 128; f16 16 at head size 256 with 8+ query heads per KV head). A q8_0 cache goes through the f16 copy
  from N + 1 tokens (before: 64)
- `GGML_VK_XE1_FA_DECODE_WG128=1`: Xe-LPG, token generation keeps 128 threads per workgroup in the generic flash attention shader (old behavior)
- `GGML_VK_XE1_FA_DEFAULT_TILE=1`: Xe-LPG, the generic flash attention shader keeps the default prefill tiles (head size 256 and 512, old behavior)
- `GGML_VK_XE1_FA_DECODE_RS4=1`: Xe-LPG, token generation with head size 512 keeps row split 4 (old behavior)
- `GGML_VK_XE1_FA_NO_GQA_FOLD=1`: Xe-LPG, a quantized K cache with more GQA heads than tile rows runs without GQA (old behavior)
- `GGML_VK_XE2_FA_PH2_OLD_SHAPE=1`: Xe2, the flash attention decode phase 2 keeps blocks of 256 cells and 16 output columns for head size >= 256 (old behavior)
- `GGML_VK_XE2_FA_PREFILL_NO_QK_SPLIT=1`: Xe2, the flash attention prefill kernel computes QK on rows / 16 subgroups for head size 256 / 512 (old behavior)
- `GGML_VK_XE_FA_NO_DEQUANT=1`: a quantized KV cache converted to f16 for prefill does not use the Intel flash attention kernels (old behavior)
- `GGML_VK_GDN_TB=N`: Gated DeltaNet (Intel variant) tokens per shared memory block for calls of up to 1024 tokens (Xe2 default 8, others 1)
- `GGML_VK_GDN_LONG=N`: Gated DeltaNet (Intel variant) calls with more than N tokens use 1 token per block (default 1024)
- `GGML_VK_GDN_COPY_V=N`: Gated DeltaNet (Intel variant) copies a strided v into a contiguous buffer when the call has more than N tokens; -1 never (Xe2 default 512, others -1)
- `GGML_VK_MMVQ_IQ_SHMEM=1`: IQ2/IQ3 MMVQ copy the (bit-packed) grid table into shared memory per workgroup instead of reading it from a storage buffer

- `LLAMA_GPT_OSS_DOWN_F16ACC=1` (read by llama.cpp, not the backend): gpt-oss MoE down projection without the f32
  accumulator request (old behavior; nan on Lunar Lake)
- `LLAMA_QSA_PROMPT_ROWS=1` / `=<n>` (read by llama.cpp): Qwen4 prompts attend through the K/V row lists instead of the
  n_kv-wide mask, always (`1`) or from n cache cells on (one sequence; Lunar Lake pp512 at depth 8192 0.65x with `1`;
  Meteor Lake with the Xe-LPG row-list kernel: 16384 recommended). `LLAMA_KV_ROWS_DISABLE=1` (upstream) takes the
  mask for decode too (tg at depth 32768 0.83x on Lunar Lake)

PowerShell keeps environment variables for the whole session: remove them (`Remove-Item Env:NAME`) before
measuring a baseline.
