#if !defined(GGML_TYPES_COMP)
#define GGML_TYPES_COMP

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_16bit_storage : require

#ifdef USE_OCP_FP4
#extension GL_EXT_float_e2m1 : require
#extension GL_EXT_float_e4m3 : require
#endif

#ifdef USE_NATIVE_FP8
#extension GL_EXT_float_e4m3 : require
#endif

#ifdef USE_NATIVE_BF16
#extension GL_EXT_bfloat16 : require
#endif

#if defined(DATA_A_F8_E4M3)
#extension GL_EXT_shader_8bit_storage : require
#endif

// Qualcomm drivers miscompile unpack8() and pack32() on 8-bit vectors. On those devices the host
// defines AVOID_8BIT_VECTORS, and the 8-bit vector types and these two builtins are replaced
// with 32-bit integer code. FP8, FP4 and coopmat2 shaders need the real 8-bit types and keep them.
#if defined(AVOID_8BIT_VECTORS) && !defined(DATA_A_F8_E4M3) && !defined(USE_OCP_FP4) && !defined(COOPMAT2)
uvec4 avoid8_unpack8(const uint32_t w) {
    return uvec4(bitfieldExtract(w, 0, 8), bitfieldExtract(w, 8, 8), bitfieldExtract(w, 16, 8), bitfieldExtract(w, 24, 8));
}
ivec4 avoid8_unpack8(const int32_t w) {
    return ivec4(bitfieldExtract(w, 0, 8), bitfieldExtract(w, 8, 8), bitfieldExtract(w, 16, 8), bitfieldExtract(w, 24, 8));
}
uint32_t avoid8_pack32(const uvec4 v) {
    return (v.x & 0xFFu) | ((v.y & 0xFFu) << 8) | ((v.z & 0xFFu) << 16) | (v.w << 24);
}
int32_t avoid8_pack32(const ivec4 v) {
    return int32_t((uint(v.x) & 0xFFu) | ((uint(v.y) & 0xFFu) << 8) | ((uint(v.z) & 0xFFu) << 16) | (uint(v.w) << 24));
}
uint32_t avoid8_pack32(const u16vec2 v) { return pack32(v); }
int32_t avoid8_pack32(const i16vec2 v) { return pack32(v); }
#define unpack8 avoid8_unpack8
#define pack32  avoid8_pack32
#define i8vec2  ivec2
#define u8vec2  uvec2
#define i8vec4  ivec4
#define u8vec4  uvec4
#endif

#if defined(DATA_A_F32)
#define QUANT_K 1
#define QUANT_R 1

#if LOAD_VEC_A == 4
#define A_TYPE vec4
#elif LOAD_VEC_A == 8
#define A_TYPE mat2x4
#else
#define A_TYPE float
#endif
#define A_TYPEV4 vec4
#endif

#if defined(DATA_A_F16)
#define QUANT_K 1
#define QUANT_R 1

#if LOAD_VEC_A == 4
#define A_TYPE f16vec4
#elif LOAD_VEC_A == 8
#define A_TYPE f16mat2x4
#else
#define A_TYPE float16_t
#endif
#define A_TYPEV4 f16vec4
#endif

#if defined(DATA_A_BF16)
#define QUANT_K 1
#define QUANT_R 1

#ifdef USE_NATIVE_BF16
#if LOAD_VEC_A == 4
#define A_TYPE bf16vec4
#elif LOAD_VEC_A == 8
#error unsupported
#else
#define A_TYPE bfloat16_t
#endif
#define A_TYPEV4 bf16vec4
#else
#if LOAD_VEC_A == 4
#define A_TYPE u16vec4
#elif LOAD_VEC_A == 8
#error unsupported
#else
#define A_TYPE uint16_t
#endif
#define A_TYPEV4 u16vec4
#endif
#endif

#if defined(DATA_A_F8_E4M3)
#define QUANT_K 1
#define QUANT_R 1

#if LOAD_VEC_A == 4
#define A_TYPE u8vec4
#else
#define A_TYPE uint8_t
#endif
#define A_TYPE_PACKED32 uint32_t
#endif

#define QUANT_K_Q4_0 32
#define QUANT_R_Q4_0 2

struct block_q4_0
{
    float16_t d;
    uint8_t qs[16];
};
struct block_q4_0_packed16
{
    float16_t d;
    uint16_t qs[16/2];
};

#if defined(DATA_A_Q4_0)
#define QUANT_K QUANT_K_Q4_0
#define QUANT_R QUANT_R_Q4_0
#define QUANT_AUXF 1
#define A_TYPE block_q4_0
#define A_TYPE_PACKED16 block_q4_0_packed16
#define DATA_A_QUANT_LEGACY
#endif

#define QUANT_K_Q4_1 32
#define QUANT_R_Q4_1 2

struct block_q4_1
{
    float16_t d;
    float16_t m;
    uint8_t qs[16];
};

struct block_q4_1_packed16
{
    float16_t d;
    float16_t m;
    uint16_t qs[16/2];
};

struct block_q4_1_packed32
{
    f16vec2 dm;
    uint32_t qs[16/4];
};

#if defined(DATA_A_Q4_1)
#define QUANT_K QUANT_K_Q4_1
#define QUANT_R QUANT_R_Q4_1
#define QUANT_AUXF 2
#define A_TYPE block_q4_1
#define A_TYPE_PACKED16 block_q4_1_packed16
#define A_TYPE_PACKED32 block_q4_1_packed32
#define DATA_A_QUANT_LEGACY
#endif

#define QUANT_K_Q5_0 32
#define QUANT_R_Q5_0 2

struct block_q5_0
{
    float16_t d;
    uint16_t qh[2];
    uint8_t qs[16];
};

struct block_q5_0_packed16
{
    float16_t d;
    uint16_t qh[2];
    uint16_t qs[16/2];
};

#if defined(DATA_A_Q5_0)
#define QUANT_K QUANT_K_Q5_0
#define QUANT_R QUANT_R_Q5_0
#define QUANT_AUXF 1
#define A_TYPE block_q5_0
#define A_TYPE_PACKED16 block_q5_0_packed16
#define DATA_A_QUANT_LEGACY
#endif

#define QUANT_K_Q5_1 32
#define QUANT_R_Q5_1 2

struct block_q5_1
{
    float16_t d;
    float16_t m;
    uint qh;
    uint8_t qs[16];
};

struct block_q5_1_packed16
{
    float16_t d;
    float16_t m;
    uint qh;
    uint16_t qs[16/2];
};

struct block_q5_1_packed32
{
    f16vec2 dm;
    uint qh;
    uint32_t qs[16/4];
};

#if defined(DATA_A_Q5_1)
#define QUANT_K QUANT_K_Q5_1
#define QUANT_R QUANT_R_Q5_1
#define QUANT_AUXF 2
#define A_TYPE block_q5_1
#define A_TYPE_PACKED16 block_q5_1_packed16
#define A_TYPE_PACKED32 block_q5_1_packed32
#define DATA_A_QUANT_LEGACY
#endif

#define QUANT_K_Q8_0 32
#define QUANT_R_Q8_0 1

struct block_q8_0
{
    float16_t d;
    int8_t qs[32];
};

struct block_q8_0_packed16
{
    float16_t d;
    int16_t qs[32/2];
};

#if defined(DATA_A_Q8_0)
#define QUANT_K QUANT_K_Q8_0
#define QUANT_R QUANT_R_Q8_0
#define QUANT_AUXF 1
#define A_TYPE block_q8_0
#define A_TYPE_PACKED16 block_q8_0_packed16
#define DATA_A_QUANT_LEGACY
#endif

#define QUANT_K_Q1_0 128
#define QUANT_R_Q1_0 1

struct block_q1_0
{
    float16_t d;
    uint8_t qs[QUANT_K_Q1_0 / 8];
};

#if defined(DATA_A_Q1_0)
#define QUANT_K QUANT_K_Q1_0
#define QUANT_R QUANT_R_Q1_0
#define QUANT_AUXF 1
#define A_TYPE block_q1_0
#endif

#define QUANT_K_Q2_0 64
#define QUANT_R_Q2_0 1

struct block_q2_0
{
    float16_t d;
    uint8_t qs[QUANT_K_Q2_0 / 4];
};

struct block_q2_0_packed16
{
    float16_t d;
    uint16_t qs[QUANT_K_Q2_0 / 8];
};

#if defined(DATA_A_Q2_0)
#define QUANT_K QUANT_K_Q2_0
#define QUANT_R QUANT_R_Q2_0
#define QUANT_AUXF 1
#define A_TYPE block_q2_0
#define A_TYPE_PACKED16 block_q2_0_packed16
#define DATA_A_QUANT_LEGACY
#endif

#define QUANT_K_Q8_1 32
#define QUANT_R_Q8_1 1

struct block_q8_1
{
    f16vec2 ds;
    int8_t qs[32];
};

struct block_q8_1_packed16
{
    f16vec2 ds;
    int16_t qs[16];
};

struct block_q8_1_packed32
{
    f16vec2 ds;
    int32_t qs[8];
};

// 4 blocks in one to allow 16-byte/128-bit alignment and loads
struct block_q8_1_x4
{
    f16vec2 ds[4];
    int32_t qs[32];
};

struct block_q8_1_x4_packed128
{
    f16vec2 ds[4];
    ivec4 qs[8];
};

// K-quants
#define QUANT_K_Q2_K 256

struct block_q2_K
{
    uint8_t scales[QUANT_K_Q2_K/16];
    uint8_t qs[QUANT_K_Q2_K/4];
    f16vec2 dm;
};

struct block_q2_K_packed16
{
    uint16_t scales[QUANT_K_Q2_K/16/2];
    uint16_t qs[QUANT_K_Q2_K/4/2];
    f16vec2 dm;
};

struct block_q2_K_packed32
{
    uint32_t scales[QUANT_K_Q2_K/16/4];
    uint32_t qs[QUANT_K_Q2_K/4/4];
    f16vec2 dm;
};

#if defined(DATA_A_Q2_K)
#define QUANT_K QUANT_K_Q2_K
#define QUANT_R 1
#define A_TYPE block_q2_K
#define A_TYPE_PACKED16 block_q2_K_packed16
#define A_TYPE_PACKED32 block_q2_K_packed32
#define SCALES_PER_32 2
#define DATA_A_QUANT_K
#endif

#define QUANT_K_TQ1_0 256

// TQ1_0: base-3 packed trits, 5 per byte in `qs` (48B) and 4 in `qh` (4B).
struct block_tq1_0
{
    uint8_t qs[(QUANT_K_TQ1_0 - 4 * QUANT_K_TQ1_0 / 64) / 5];
    uint8_t qh[QUANT_K_TQ1_0 / 64];
    float16_t d;
};

// Element e in [0,255] -> its packed byte (0..47 qs, 48..51 qh) and digit.
uint tq1_0_byte_of(uint e) {
    return e < 160u ? (e % 32u)
         : e < 240u ? 32u + ((e - 160u) % 16u)
         : 48u + ((e - 240u) % 4u);
}
uint tq1_0_digit_of(uint e) {
    return e < 160u ? (e / 32u)
         : e < 240u ? ((e - 160u) / 16u)
         : ((e - 240u) / 4u);
}
// The 8-bit truncation below is part of the format, not an optimisation:
// the C reference does `uint8_t q = qs[..] * pow3[n]`.
uint tq1_0_trit(uint qbyte, uint t) {
    const uint POW3_PACKED = (1u << 28) | (3u << 21) | (9u << 14) | (27u << 7) | 81u;
    return ((((qbyte * ((POW3_PACKED >> (7u * (4u - t))) & 0x7Fu)) & 255u) * 3u) >> 8);
}

#if defined(DATA_A_TQ1_0)
#define QUANT_K QUANT_K_TQ1_0
#define QUANT_R 1
#define A_TYPE block_tq1_0
#define DATA_A_QUANT_K
#endif

#define QUANT_K_TQ2_0 256

// ternary (BitNet): 2-bit codes, w = (q - 1) * d; qs layout matches q2_K's
// two 32-byte groups with four bit-levels per byte
struct block_tq2_0
{
    uint8_t qs[QUANT_K_TQ2_0/4];
    float16_t d;
};

struct block_tq2_0_packed16
{
    uint16_t qs[QUANT_K_TQ2_0/4/2];
    float16_t d;
};

#if defined(DATA_A_TQ2_0)
#define QUANT_K QUANT_K_TQ2_0
#define QUANT_R 1
#define A_TYPE block_tq2_0
#define A_TYPE_PACKED16 block_tq2_0_packed16
#define DATA_A_QUANT_K
#endif

#define QUANT_K_Q3_K 256

struct block_q3_K
{
    uint8_t hmask[QUANT_K_Q3_K/8];
    uint8_t qs[QUANT_K_Q3_K/4];
    uint8_t scales[12];
    float16_t d;
};

struct block_q3_K_packed16
{
    uint16_t hmask[QUANT_K_Q3_K/8/2];
    uint16_t qs[QUANT_K_Q3_K/4/2];
    uint16_t scales[12/2];
    float16_t d;
};

#if defined(DATA_A_Q3_K)
#define QUANT_K QUANT_K_Q3_K
#define QUANT_R 1
#define A_TYPE block_q3_K
#define A_TYPE_PACKED16 block_q3_K_packed16
#define DATA_A_QUANT_K
#endif

#define QUANT_K_Q4_K 256

struct block_q4_K
{
    f16vec2 dm;
    uint8_t scales[3*QUANT_K_Q4_K/64];
    uint8_t qs[QUANT_K_Q4_K/2];
};

struct block_q4_K_packed16
{
    f16vec2 dm;
    uint16_t scales[3*QUANT_K_Q4_K/64/2];
    uint16_t qs[QUANT_K_Q4_K/2/2];
};

struct block_q4_K_packed32
{
    f16vec2 dm;
    uint32_t scales[3*QUANT_K_Q4_K/64/4];
    uint32_t qs[QUANT_K_Q4_K/2/4];
};

struct block_q4_K_packed128
{
    uvec4 q4k[9];
};

#if defined(DATA_A_Q4_K)
#define QUANT_K QUANT_K_Q4_K
#define QUANT_R 1
#define A_TYPE block_q4_K
#define A_TYPE_PACKED16 block_q4_K_packed16
#define A_TYPE_PACKED32 block_q4_K_packed32
#define DATA_A_QUANT_K
#endif

#define QUANT_K_Q5_K 256

struct block_q5_K
{
    f16vec2 dm;
    uint8_t scales[12];
    uint8_t qh[QUANT_K_Q5_K/8];
    uint8_t qs[QUANT_K_Q5_K/2];
};

struct block_q5_K_packed16
{
    f16vec2 dm;
    uint16_t scales[12/2];
    uint16_t qh[QUANT_K_Q5_K/8/2];
    uint16_t qs[QUANT_K_Q5_K/2/2];
};

struct block_q5_K_packed32
{
    f16vec2 dm;
    uint32_t scales[12/4];
    uint32_t qh[QUANT_K_Q5_K/8/4];
    uint32_t qs[QUANT_K_Q5_K/2/4];
};

struct block_q5_K_packed128
{
    uvec4 q5k[11];
};

#if defined(DATA_A_Q5_K)
#define QUANT_K QUANT_K_Q5_K
#define QUANT_R 1
#define A_TYPE block_q5_K
#define A_TYPE_PACKED16 block_q5_K_packed16
#define A_TYPE_PACKED32 block_q5_K_packed32
#define DATA_A_QUANT_K
#endif

#define QUANT_K_Q6_K 256

struct block_q6_K
{
    uint8_t ql[QUANT_K_Q6_K/2];
    uint8_t qh[QUANT_K_Q6_K/4];
    int8_t scales[QUANT_K_Q6_K/16];
    float16_t d;
};

struct block_q6_K_packed16
{
    uint16_t ql[QUANT_K_Q6_K/2/2];
    uint16_t qh[QUANT_K_Q6_K/4/2];
    int16_t scales[QUANT_K_Q6_K/16/2];
    float16_t d;
};

#if defined(DATA_A_Q6_K)
#define QUANT_K QUANT_K_Q6_K
#define QUANT_R 1
#define A_TYPE block_q6_K
#define A_TYPE_PACKED16 block_q6_K_packed16
#define DATA_A_QUANT_K
#endif

// IQuants

#define QUANT_K_IQ1_S 256
#define QUANT_R_IQ1_S 1

struct block_iq1_s {
    float16_t d;
    uint8_t  qs[QUANT_K_IQ1_S/8];
    uint16_t qh[QUANT_K_IQ1_S/32];
};

struct block_iq1_s_packed16 {
    float16_t d;
    uint16_t qs[QUANT_K_IQ1_S/8/2];
    uint16_t qh[QUANT_K_IQ1_S/32];
};

#define QUANT_K_IQ1_M 256
#define QUANT_R_IQ1_M 1

struct block_iq1_m {
    uint8_t  qs[QUANT_K_IQ1_M/8];
    uint8_t  qh[QUANT_K_IQ1_M/16];
    uint16_t scales[QUANT_K_IQ1_M/64];
};

struct block_iq1_m_packed16 {
    uint16_t qs[QUANT_K_IQ1_M/8/2];
    uint16_t qh[QUANT_K_IQ1_M/16/2];
    uint16_t scales[QUANT_K_IQ1_M/64];
};

struct block_iq1_m_packed32 {
    uint32_t qs[QUANT_K_IQ1_M/8/4];
    uint32_t qh[QUANT_K_IQ1_M/16/4];
    uint32_t scales[QUANT_K_IQ1_M/64/2];
};

struct block_iq1_m_packed64 {
    uint64_t  qs[QUANT_K_IQ1_M/8/8];
    uint64_t  qh[QUANT_K_IQ1_M/16/8];
    uint64_t scales;
};

#if defined(DATA_A_IQ1_S)
#define QUANT_K QUANT_K_IQ1_S
#define QUANT_R QUANT_R_IQ1_S
#define A_TYPE block_iq1_s
#define A_TYPE_PACKED16 block_iq1_s_packed16
#endif

#if defined(DATA_A_IQ1_M)
#define QUANT_K QUANT_K_IQ1_M
#define QUANT_R QUANT_R_IQ1_M
#define A_TYPE block_iq1_m
#define A_TYPE_PACKED16 block_iq1_m_packed16
#define A_TYPE_PACKED32 block_iq1_m_packed32
#endif

// IQ1/IQ2/IQ3 grid tables are read from a storage buffer and copied to shared memory by init_iq_shmem.
// The binding and offsets must match IQ_GRID_BINDING and vk_iq_grids in ggml-vulkan.
#define IQ_GRID_BINDING 12
// Offsets are in bytes; divide by the element size when indexing.
#define IQ1S_GRID_OFFSET     0
#define IQ1S_GRID_GPU_OFFSET 4096
#define IQ2XXS_GRID_OFFSET   12288
#define IQ2XS_GRID_OFFSET    14336
#define IQ2S_GRID_OFFSET     18432
#define IQ3XXS_GRID_OFFSET   26624
#define IQ3S_GRID_OFFSET     27648

#if defined(DATA_A_IQ1_S) || defined(DATA_A_IQ1_M)
#define IQ1S_DELTA 0.125f
#define IQ1M_DELTA 0.125f

layout (binding = IQ_GRID_BINDING) readonly buffer IQGrid { uint32_t iq_grid[]; };

#define IQ1S_GRID_SIZE 2048
// The buffer packs two 16-bit grid entries per uint32, so it needs no 16-bit storage buffer support
#define IQ1S_GRID_PACKED_LEN (IQ1S_GRID_SIZE / 2)

shared uint16_t iq1s_grid[IQ1S_GRID_SIZE];
#if defined(NEEDS_IQ1S_GRID_GPU)
shared uint32_t iq1s_grid_gpu[IQ1S_GRID_SIZE];
#endif

#define NEEDS_INIT_IQ_SHMEM
void init_iq_shmem(uvec3 wgsize)
{
    // copy the table into shared memory and sync
    [[unroll]] for (uint i = 0; i < IQ1S_GRID_PACKED_LEN; i += wgsize.x) {
        uint idx = i + gl_LocalInvocationIndex.x;
        if (IQ1S_GRID_PACKED_LEN % wgsize.x == 0 || idx < IQ1S_GRID_PACKED_LEN) {
            u16vec2 g = unpack16(iq_grid[IQ1S_GRID_OFFSET / 4 + idx]);  // bytes to uint32 index
            iq1s_grid[2*idx+0] = g.x;
            iq1s_grid[2*idx+1] = g.y;
        }
    }
#if defined(NEEDS_IQ1S_GRID_GPU)
    [[unroll]] for (uint i = 0; i < iq1s_grid_gpu.length(); i += wgsize.x) {
        uint idx = i + gl_LocalInvocationIndex.x;
        if (iq1s_grid_gpu.length() % wgsize.x == 0 || idx < iq1s_grid_gpu.length()) {
            iq1s_grid_gpu[idx] = iq_grid[IQ1S_GRID_GPU_OFFSET / 4 + idx];  // bytes to uint32 index
        }
    }
#endif
    barrier();
}
#endif

#if defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S)
layout (binding = IQ_GRID_BINDING) readonly buffer IQGrid { uvec2 iq_grid[]; };

#if defined(DATA_A_IQ2_S) && defined(IQ_GRID_BUFFER)
// the grid is read from a storage buffer (see mul_mat_vec_iface.glsl), nothing to keep in shared memory
#elif defined(DATA_A_IQ2_S) && defined(IQ_GRID_PACKED)
// 1024 entries x 16 bits (8 two-bit level codes), two entries per word
shared uint32_t iq2s_grid_p[512];
#elif defined(DATA_A_IQ2_S)
shared uvec2 iq2s_grid[1024];
#elif defined(IQ_GRID_BUFFER)
// IQ2_XS / IQ2_XXS MMVQ: the grid is read from a storage buffer
#elif defined(DATA_A_IQ2_XS)
shared uvec2 iq2xs_grid[512];
#else
shared uvec2 iq2xxs_grid[256];
#endif
#endif

#define QUANT_K_IQ2_XXS 256
#define QUANT_R_IQ2_XXS 1

struct block_iq2_xxs
{
    float16_t d;
    uint8_t qs[QUANT_K_IQ2_XXS/4];
};

struct block_iq2_xxs_packed16
{
    float16_t d;
    uint16_t qs[QUANT_K_IQ2_XXS/8];
};

#if defined(DATA_A_IQ2_XXS)
#if !defined(IQ_GRID_BUFFER)
#define NEEDS_INIT_IQ_SHMEM
void init_iq_shmem(uvec3 wgsize)
{
    // copy the table into shared memory and sync
    [[unroll]] for (uint i = 0; i < iq2xxs_grid.length(); i += wgsize.x) {
        if (iq2xxs_grid.length() % wgsize.x == 0 || i + gl_LocalInvocationIndex.x < iq2xxs_grid.length()) {
            iq2xxs_grid[i + gl_LocalInvocationIndex.x] = iq_grid[IQ2XXS_GRID_OFFSET / 8 + i + gl_LocalInvocationIndex.x];  // bytes to uvec2 index
        }
    }
    barrier();
}

#endif

#define QUANT_K QUANT_K_IQ2_XXS
#define QUANT_R QUANT_R_IQ2_XXS
#define A_TYPE block_iq2_xxs
#define A_TYPE_PACKED16 block_iq2_xxs_packed16
#endif

#define QUANT_K_IQ2_XS 256
#define QUANT_R_IQ2_XS 1

struct block_iq2_xs
{
    float16_t d;
    uint16_t qs[QUANT_K_IQ2_XS/8];
    uint8_t scales[QUANT_K_IQ2_XS/32];
};

struct block_iq2_xs_packed16
{
    float16_t d;
    uint16_t qs[QUANT_K_IQ2_XS/8];
    uint16_t scales[QUANT_K_IQ2_XS/64];
};

#if defined(DATA_A_IQ2_XS)
#if !defined(IQ_GRID_BUFFER)
#define NEEDS_INIT_IQ_SHMEM
void init_iq_shmem(uvec3 wgsize)
{
    // copy the table into shared memory and sync
    [[unroll]] for (uint i = 0; i < iq2xs_grid.length(); i += wgsize.x) {
        if (iq2xs_grid.length() % wgsize.x == 0 || i + gl_LocalInvocationIndex.x < iq2xs_grid.length()) {
            iq2xs_grid[i + gl_LocalInvocationIndex.x] = iq_grid[IQ2XS_GRID_OFFSET / 8 + i + gl_LocalInvocationIndex.x];  // bytes to uvec2 index
        }
    }
    barrier();
}

#endif

#define QUANT_K QUANT_K_IQ2_XS
#define QUANT_R QUANT_R_IQ2_XS
#define A_TYPE block_iq2_xs
#define A_TYPE_PACKED16 block_iq2_xs_packed16
#endif

#define QUANT_K_IQ2_S 256
#define QUANT_R_IQ2_S 1

struct block_iq2_s
{
    float16_t d;
    uint8_t qs[QUANT_K_IQ2_S/4];
    uint8_t qh[QUANT_K_IQ2_S/32];
    uint8_t scales[QUANT_K_IQ2_S/32];
};

struct block_iq2_s_packed16
{
    float16_t d;
    uint16_t qs[QUANT_K_IQ2_S/8];
    uint16_t qh[QUANT_K_IQ2_S/64];
    uint16_t scales[QUANT_K_IQ2_S/64];
};

#if defined(DATA_A_IQ2_S)
#if !defined(IQ_GRID_BUFFER)
#define NEEDS_INIT_IQ_SHMEM
#if defined(IQ_GRID_PACKED)
// Packed iq2s grid: every grid byte is one of 3 levels {0x08, 0x19, 0x2b}, so an 8-byte entry
// is 8 two-bit codes (code j in bits 2j..2j+1). This cuts the per-workgroup shared memory copy
// from 8 KiB to 2 KiB, which matters for mat-vec where many small workgroups each copy the table.
// Generated from ggml-common.h; element i holds packed words i, i+128, i+256, i+384.
const uvec4 iq2s_grid_packed_const[128] = {
    uvec4(0x00020000, 0x11581155, 0x41414125, 0x60516048), uvec4(0x00080005, 0x11641161, 0x41464144, 0x60606054),
    uvec4(0x0011000a, 0x11821180, 0x41504149, 0x60906084), uvec4(0x00160014, 0x11881185, 0x41554152, 0x61026100),
    uvec4(0x00200019, 0x11941191, 0x41614158, 0x61086105), uvec4(0x00250022, 0x12041201, 0x41804164, 0x61146111),
    uvec4(0x00410028, 0x12101209, 0x41854182, 0x61416120), uvec4(0x00460044, 0x12211215, 0x41914188, 0x61506144),
    uvec4(0x00500049, 0x12401224, 0x41a04194, 0x61996180), uvec4(0x00550052, 0x12511245, 0x42044201, 0x62106204),
    uvec4(0x00610058, 0x12811254, 0x42124210, 0x62566240), uvec4(0x00660064, 0x12901284, 0x42184215, 0x640062a1),
    uvec4(0x00800069, 0x14021400, 0x42404224, 0x64086405), uvec4(0x00850082, 0x14081405, 0x42484245, 0x64146411),
    uvec4(0x00910088, 0x14141411, 0x42544251, 0x64416420), uvec4(0x00a00094, 0x14191416, 0x42814260, 0x64506444),
    uvec4(0x00aa00a5, 0x14251420, 0x44004284, 0x65016480), uvec4(0x01040101, 0x14411428, 0x44054402, 0x65106504),
    uvec4(0x01090106, 0x14461444, 0x440a4408, 0x654a6540), uvec4(0x01120110, 0x14501449, 0x44144411, 0x65926568),
    uvec4(0x01180115, 0x14551452, 0x44194416, 0x66946600), uvec4(0x01240121, 0x14611458, 0x44224420, 0x68046801),
    uvec4(0x01420140, 0x14801464, 0x44284425, 0x68656810), uvec4(0x01480145, 0x14851482, 0x44444441, 0x69006898),
    uvec4(0x01540151, 0x14911488, 0x44494446, 0x6a42692a), uvec4(0x01590156, 0x14a01494, 0x44524450, 0x80006aa1),
    uvec4(0x01650160, 0x15041501, 0x44584455, 0x80058002), uvec4(0x01810168, 0x15091506, 0x44644461, 0x80118008),
    uvec4(0x01900184, 0x15121510, 0x44824480, 0x80198014), uvec4(0x01950192, 0x15181515, 0x44884485, 0x80258020),
    uvec4(0x01a401a1, 0x15241521, 0x44944491, 0x80448041), uvec4(0x02020200, 0x15421540, 0x450144a0, 0x80528050),
    uvec4(0x02080205, 0x15481545, 0x45064504, 0x80588055), uvec4(0x02140211, 0x15541551, 0x45104509, 0x80808061),
    uvec4(0x022a0220, 0x15811560, 0x45154512, 0x80918085), uvec4(0x02440241, 0x15901584, 0x45214518, 0x81018094),
    uvec4(0x02490246, 0x16051600, 0x45404524, 0x81098104), uvec4(0x02550250, 0x16111608, 0x45454542, 0x81128110),
    uvec4(0x02850280, 0x16201614, 0x45514548, 0x81188115), uvec4(0x0294028a, 0x16441641, 0x45604554, 0x81248121),
    uvec4(0x040102a2, 0x16801650, 0x4581456a, 0x81428140), uvec4(0x04060404, 0x180116aa, 0x45904584, 0x81488145),
    uvec4(0x04100409, 0x18061804, 0x46024600, 0x81548151), uvec4(0x04150412, 0x18101809, 0x46084605, 0x81848181),
    uvec4(0x04210418, 0x18181815, 0x46144611, 0x81a98190), uvec4(0x04260424, 0x18401821, 0x46414620, 0x82058200),
    uvec4(0x04400429, 0x18451842, 0x46504644, 0x8211820a), uvec4(0x04450442, 0x18511848, 0x46a54680, 0x82418214),
    uvec4(0x044a0448, 0x18601854, 0x48044801, 0x82508244), uvec4(0x04540451, 0x18841881, 0x48104809, 0x84048401),
    uvec4(0x04590456, 0x19021900, 0x48154812, 0x84098406), uvec4(0x04620460, 0x19081905, 0x48214818, 0x84128410),
    uvec4(0x04810465, 0x19141911, 0x48404824, 0x84188415), uvec4(0x04860484, 0x19411920, 0x48454842, 0x84408421),
    uvec4(0x04900489, 0x19501944, 0x48514848, 0x84458442), uvec4(0x04980495, 0x19a21969, 0x48604854, 0x84518448),
    uvec4(0x04a404a1, 0x1a101a04, 0x48904884, 0x84608454), uvec4(0x05020500, 0x1a561a40, 0x49024900, 0x84848481),
    uvec4(0x05080505, 0x20022000, 0x49084905, 0x85008490), uvec4(0x0511050a, 0x20082005, 0x49144911, 0x85058502),
    uvec4(0x05160514, 0x20142011, 0x49414920, 0x85118508), uvec4(0x05200519, 0x20192016, 0x49504944, 0x85208514),
    uvec4(0x05280525, 0x20252020, 0x49964980, 0x85448541), uvec4(0x05440541, 0x2041202a, 0x4a044a01, 0x85808550),
    uvec4(0x05490546, 0x20502044, 0x4a404a10, 0x8601858a), uvec4(0x05520550, 0x20552052, 0x50025000, 0x86108604),
    uvec4(0x05580555, 0x20802064, 0x50085005, 0x86408629), uvec4(0x05640561, 0x2094208a, 0x50145011, 0x88058800),
    uvec4(0x05820580, 0x210120aa, 0x50195016, 0x88148811), uvec4(0x05880585, 0x21102104, 0x50225020, 0x88448841),
    uvec4(0x05940591, 0x21152112, 0x50285025, 0x88a28850), uvec4(0x060105a0, 0x21402121, 0x50445041, 0x89048901),
    uvec4(0x06060604, 0x21452142, 0x50495046, 0x89658940), uvec4(0x06100609, 0x21542151, 0x50525050, 0x8a588a22),
    uvec4(0x06400615, 0x21812160, 0x50585055, 0x8a828a5a), uvec4(0x06480645, 0x21902184, 0x50645061, 0x90018aa2),
    uvec4(0x06540651, 0x220a2200, 0x50825080, 0x90099004), uvec4(0x06810660, 0x22282222, 0x50885085, 0x90129010),
    uvec4(0x06900684, 0x2244222a, 0x50945091, 0x90189015), uvec4(0x08020800, 0x22882250, 0x51045101, 0x90409024),
    uvec4(0x08080805, 0x22a8228a, 0x51095106, 0x90459042), uvec4(0x08140811, 0x24042401, 0x51125110, 0x90519048),
    uvec4(0x08190816, 0x24092406, 0x51185115, 0x90609054), uvec4(0x08250820, 0x24152410, 0x51245121, 0x90849081),
    uvec4(0x0841082a, 0x24212418, 0x51425140, 0x91009090), uvec4(0x08460844, 0x24402424, 0x51485145, 0x91119105),
    uvec4(0x08500849, 0x24452442, 0x51545151, 0x91419114), uvec4(0x08550852, 0x24512448, 0x51815160, 0x91509144),
    uvec4(0x08610858, 0x24602454, 0x51905184, 0x9201915a), uvec4(0x08800864, 0x24842481, 0x52055200, 0x92109204),
    uvec4(0x08940885, 0x25002490, 0x52115208, 0x92a69240), uvec4(0x090108aa, 0x25082505, 0x52205214, 0x94029400),
    uvec4(0x09100904, 0x25142511, 0x52445241, 0x94089405), uvec4(0x09150912, 0x25412520, 0x52695250, 0x94149411),
    uvec4(0x09210918, 0x25502544, 0x54015280, 0x94419420), uvec4(0x09450940, 0x25802566, 0x54065404, 0x94509444),
    uvec4(0x09510948, 0x26042601, 0x54105409, 0x94969480), uvec4(0x09600954, 0x26402610, 0x54155412, 0x95049501),
    uvec4(0x09900981, 0x28002659, 0x54215418, 0x95409510), uvec4(0x0a110a00, 0x28112805, 0x54405424, 0x95a19598),
    uvec4(0x0a220a14, 0x28412814, 0x54455442, 0x96469600), uvec4(0x0a2a0a28, 0x28502844, 0x54515448, 0x98019664),
    uvec4(0x0a990a50, 0x28aa288a, 0x54605454, 0x98109804), uvec4(0x10041001, 0x29042901, 0x54845481, 0x98409826),
    uvec4(0x10091006, 0x29952910, 0x55005490, 0x990098a9), uvec4(0x10121010, 0x2a222a0a, 0x55055502, 0x99529949),
    uvec4(0x10181015, 0x2a882a64, 0x55115508, 0xa0009a90), uvec4(0x10241021, 0x40012a8a, 0x55205514, 0xa00aa005),
    uvec4(0x10401026, 0x40064004, 0x55445541, 0xa022a014), uvec4(0x10451042, 0x40104009, 0x55805550, 0xa041a02a),
    uvec4(0x10511048, 0x40154012, 0x56045601, 0xa050a044), uvec4(0x10561054, 0x401a4018, 0x56265610, 0xa0aaa0a2),
    uvec4(0x10601059, 0x40244021, 0x58005640, 0xa165a140), uvec4(0x10651062, 0x40404026, 0x58055802, 0xa20aa202),
    uvec4(0x10811068, 0x40454042, 0x58115808, 0xa228a222), uvec4(0x10861084, 0x404a4048, 0x58205814, 0xa282a22a),
    uvec4(0x10951090, 0x40544051, 0x58445841, 0xa28aa288), uvec4(0x10a11098, 0x40594056, 0x585a5850, 0xa401a2a8),
    uvec4(0x110010a4, 0x40624060, 0x59015880, 0xa410a404), uvec4(0x11051102, 0x40814065, 0x59105904, 0xa489a440),
    uvec4(0x110a1108, 0x40904084, 0x5a005940, 0xa500a4a4), uvec4(0x11141111, 0x40984095, 0x5a855a19, 0xa651a519),
    uvec4(0x11191116, 0x40a440a1, 0x60015aa8, 0xa828a80a), uvec4(0x11221120, 0x41024100, 0x60066004, 0xa954a8a2),
    uvec4(0x11281125, 0x41084105, 0x60126010, 0xaa08a986), uvec4(0x11441141, 0x41144111, 0x60186015, 0xaa20aa0a),
    uvec4(0x11491146, 0x41194116, 0x60246021, 0xaa28aa22), uvec4(0x11521150, 0x41224120, 0x60456040, 0xaaaaaa88)
};

void init_iq_shmem(uvec3 wgsize)
{
    // copy the packed table into shared memory and sync
    [[unroll]] for (uint i = 0; i < iq2s_grid_packed_const.length(); i += wgsize.x) {
        const uint idx = i + gl_LocalInvocationIndex.x;
        if (iq2s_grid_packed_const.length() % wgsize.x == 0 || idx < iq2s_grid_packed_const.length()) {
            const uvec4 v = iq2s_grid_packed_const[idx];
            iq2s_grid_p[idx      ] = v.x;
            iq2s_grid_p[idx + 128] = v.y;
            iq2s_grid_p[idx + 256] = v.z;
            iq2s_grid_p[idx + 384] = v.w;
        }
    }
    barrier();
}

// 4 two-bit codes (bits 0..7) -> 4 grid bytes. Level of code c is 8 + 17*c + (c >> 1),
// i.e. 0x08, 0x19, 0x2b; every byte stays below 0x80, so nothing carries between bytes.
uint32_t iq2_grid_expand4(const uint32_t c) {
    const uint32_t x = (c & 0x03u) | ((c & 0x0Cu) << 6) | ((c & 0x30u) << 12) | ((c & 0xC0u) << 18);
    return x * 17u + ((x >> 1) & 0x01010101u) + 0x08080808u;
}

uvec2 iq2s_grid_get(const uint idx) {
    const uint32_t c = (iq2s_grid_p[idx >> 1] >> ((idx & 1u) << 4)) & 0xFFFFu;
    return uvec2(iq2_grid_expand4(c & 0xFFu), iq2_grid_expand4(c >> 8));
}
#else
void init_iq_shmem(uvec3 wgsize)
{
    // copy the table into shared memory and sync
    [[unroll]] for (uint i = 0; i < iq2s_grid.length(); i += wgsize.x) {
        if (iq2s_grid.length() % wgsize.x == 0 || i + gl_LocalInvocationIndex.x < iq2s_grid.length()) {
            iq2s_grid[i + gl_LocalInvocationIndex.x] = iq_grid[IQ2S_GRID_OFFSET / 8 + i + gl_LocalInvocationIndex.x];  // bytes to uvec2 index
        }
    }
    barrier();
}

uvec2 iq2s_grid_get(const uint idx) {
    return iq2s_grid[idx];
}
#endif

#endif

#define QUANT_K QUANT_K_IQ2_S
#define QUANT_R QUANT_R_IQ2_S
#define A_TYPE block_iq2_s
#define A_TYPE_PACKED16 block_iq2_s_packed16
#endif

#if defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S)
layout (binding = IQ_GRID_BINDING) readonly buffer IQGrid { uint32_t iq_grid[]; };

#if defined(DATA_A_IQ3_S) && defined(IQ_GRID_BUFFER)
#elif defined(DATA_A_IQ3_S) && defined(IQ_GRID_PACKED)
// 512 entries x 12 bits (4 three-bit level codes) stored as 16 bits, two entries per word
shared uint32_t iq3s_grid_p[256];
#elif defined(DATA_A_IQ3_S)
shared uint32_t iq3s_grid[512];
#elif defined(IQ_GRID_BUFFER)
// IQ3_XXS MMVQ: the grid is read from a storage buffer
#else
shared uint32_t iq3xxs_grid[256];
#endif
#endif

#define QUANT_K_IQ3_XXS 256
#define QUANT_R_IQ3_XXS 1

struct block_iq3_xxs
{
    float16_t d;
    uint8_t qs[QUANT_K_IQ3_XXS/4 + QUANT_K_IQ3_XXS/8];
};

struct block_iq3_xxs_packed16
{
    float16_t d;
    uint16_t qs[QUANT_K_IQ3_XXS/8 + QUANT_K_IQ3_XXS/16];
};

#if defined(DATA_A_IQ3_XXS)
#if !defined(IQ_GRID_BUFFER)
#define NEEDS_INIT_IQ_SHMEM
void init_iq_shmem(uvec3 wgsize)
{
    // copy the table into shared memory and sync
    [[unroll]] for (uint i = 0; i < iq3xxs_grid.length(); i += wgsize.x) {
        if (iq3xxs_grid.length() % wgsize.x == 0 || i + gl_LocalInvocationIndex.x < iq3xxs_grid.length()) {
            iq3xxs_grid[i + gl_LocalInvocationIndex.x] = iq_grid[IQ3XXS_GRID_OFFSET / 4 + i + gl_LocalInvocationIndex.x];  // bytes to uint32 index
        }
    }
    barrier();
}

#endif

#define QUANT_K QUANT_K_IQ3_XXS
#define QUANT_R QUANT_R_IQ3_XXS
#define A_TYPE block_iq3_xxs
#define A_TYPE_PACKED16 block_iq3_xxs_packed16
#endif

#define QUANT_K_IQ3_S 256
#define QUANT_R_IQ3_S 1

struct block_iq3_s
{
    float16_t d;
    uint8_t qs[QUANT_K_IQ3_S/4];
    uint8_t qh[QUANT_K_IQ3_S/32];
    uint8_t signs[QUANT_K_IQ3_S/8];
    uint8_t scales[QUANT_K_IQ3_S/64];
};

struct block_iq3_s_packed16
{
    float16_t d;
    uint16_t qs[QUANT_K_IQ3_S/4/2];
    uint16_t qh[QUANT_K_IQ3_S/32/2];
    uint16_t signs[QUANT_K_IQ3_S/8/2];
    uint16_t scales[QUANT_K_IQ3_S/64/2];
};

#if defined(DATA_A_IQ3_S)
#if !defined(IQ_GRID_BUFFER)
#define NEEDS_INIT_IQ_SHMEM
#if defined(IQ_GRID_PACKED)
// Packed iq3s grid: every grid byte is an odd level 2*c+1 (c = 0..7), so a 4-byte entry is
// 4 three-bit codes (code j in bits 3j..3j+2). 2 KiB -> 1 KiB of shared memory per workgroup.
// Generated from ggml-common.h; element i holds packed words i, i+64, i+128, i+192.
const uvec4 iq3s_grid_packed_const[64] = {
    uvec4(0x00010000, 0x02430241, 0x051a0513, 0x09020900), uvec4(0x00050002, 0x02480246, 0x0521051d, 0x091f0914),
    uvec4(0x00080007, 0x0251024c, 0x053d053a, 0x09390920), uvec4(0x000a0009, 0x025b0258, 0x05490544, 0x09470945),
    uvec4(0x000e000c, 0x02680261, 0x055f0552, 0x09720951), uvec4(0x00110010, 0x0278026a, 0x056b0560, 0x099c098b),
    uvec4(0x001b0015, 0x0280027e, 0x05800578, 0x09c809b0), uvec4(0x00220020, 0x028d028a, 0x05870582, 0x09d809cd),
    uvec4(0x00270025, 0x0290028f, 0x05ad0591, 0x09e909e3), uvec4(0x002b0029, 0x029a0294, 0x05c505b1, 0x0a080a02),
    uvec4(0x00320030, 0x02a302a0, 0x05d605c9, 0x0a120a0c), uvec4(0x003c0039, 0x02b002ad, 0x05e305d8, 0x0a240a20),
    uvec4(0x0040003f, 0x02c102ba, 0x060205e8, 0x0a2a0a27), uvec4(0x00420041, 0x02c702c4, 0x060b0609, 0x0a3c0a36),
    uvec4(0x00480044, 0x02cb02c8, 0x060f060d, 0x0a430a41), uvec4(0x004d0049, 0x02d702d1, 0x06190612, 0x0a4a0a45),
    uvec4(0x00530050, 0x02dc02d8, 0x061d061b, 0x0a5a0a51), uvec4(0x00590057, 0x02f202e1, 0x06240622, 0x0a800a7a),
    uvec4(0x0064005d, 0x030302f8, 0x06290627, 0x0a930a89), uvec4(0x00750071, 0x030a0305, 0x06390633, 0x0a9e0a98),
    uvec4(0x0080007a, 0x0319030c, 0x06430641, 0x0ac20aab), uvec4(0x00850081, 0x0322031b, 0x064c0645, 0x0ac80ac7),
    uvec4(0x00880087, 0x03280326, 0x06530651, 0x0ae40ad7), uvec4(0x008e008b, 0x0341032c, 0x06700660, 0x0af50ae9),
    uvec4(0x00950091, 0x034b0348, 0x067e067a, 0x0b010afb), uvec4(0x009c0098, 0x03580351, 0x068a0680, 0x0b100b04),
    uvec4(0x00a500a2, 0x0369035a, 0x069a0690, 0x0b260b1a), uvec4(0x00a900a7, 0x03940390, 0x06a8069c, 0x0b560b4a),
    uvec4(0x00b800ab, 0x03a40397, 0x06c806c1, 0x0b6b0b69), uvec4(0x00c300bb, 0x03c103a6, 0x06d106cc, 0x0bc20ba2),
    uvec4(0x00cd00c9, 0x03c803c3, 0x06d706d3, 0x0bd20bc4), uvec4(0x00d200d0, 0x03d103ca, 0x06e106d8, 0x0c0b0c09),
    uvec4(0x00db00d9, 0x03e103dd, 0x06e706e3, 0x0c190c0d), uvec4(0x00e400de, 0x03f803f2, 0x06fb06ed, 0x0c300c1b),
    uvec4(0x00ea00e8, 0x04010400, 0x07090703, 0x0c500c40), uvec4(0x00f900f7, 0x04050403, 0x0712070e, 0x0c740c57),
    uvec4(0x010000fd, 0x04080407, 0x072a0719, 0x0c9c0c8a), uvec4(0x010f010b, 0x040c040a, 0x07340730, 0x0cad0ca2),
    uvec4(0x01140111, 0x0411040e, 0x07480741, 0x0cb80cb2), uvec4(0x0120011a, 0x04170413, 0x0755074a, 0x0ccc0cc0),
    uvec4(0x01290123, 0x041a0418, 0x0764075a, 0x0ce00cd1), uvec4(0x01420138, 0x04230421, 0x077b076e, 0x0d230d15),
    uvec4(0x01500144, 0x04280425, 0x07a1078e, 0x0d400d32), uvec4(0x01560152, 0x0437042a, 0x07c307c1, 0x0d5c0d43),
    uvec4(0x0161015b, 0x043b0438, 0x07d207d0, 0x0d850d70), uvec4(0x01670165, 0x0440043d, 0x080007dd, 0x0dc90da0),
    uvec4(0x017b0176, 0x04480442, 0x080a0804, 0x0e000dcb), uvec4(0x01890186, 0x044f044b, 0x08140810, 0x0e070e04),
    uvec4(0x0199018b, 0x04550452, 0x081a0817, 0x0e120e10), uvec4(0x01b901aa, 0x045c0459, 0x08280821, 0x0e200e1e),
    uvec4(0x01c201c0, 0x04690462, 0x08420838, 0x0e320e2c), uvec4(0x01d001c4, 0x04840481, 0x08490847, 0x0e490e42),
    uvec4(0x01d601d2, 0x04910487, 0x0852084b, 0x0e630e54), uvec4(0x01e801db, 0x04980493, 0x085d0858, 0x0e810e65),
    uvec4(0x020001ec, 0x04a1049f, 0x08690863, 0x0e880e84), uvec4(0x02020201, 0x04af04ab, 0x0881086d, 0x0e910e8e),
    uvec4(0x02080204, 0x04bc04b9, 0x08880883, 0x0ea90e98), uvec4(0x020b0209, 0x04c204c0, 0x0891088d, 0x0eda0ec2),
    uvec4(0x020f020d, 0x04c904c5, 0x08a0089b, 0x0eeb0edd), uvec4(0x02120210, 0x04d404d2, 0x08b208af, 0x0f050f01),
    uvec4(0x021c0219, 0x04db04d9, 0x08c408b8, 0x0f100f0b), uvec4(0x022c021e, 0x04e804e2, 0x08cb08c9, 0x0f520f28),
    uvec4(0x0231022e, 0x050104f6, 0x08d208d0, 0x0f820f62), uvec4(0x0240023a, 0x05100507, 0x08dd08d9, 0x0fc00f99)
};

void init_iq_shmem(uvec3 wgsize)
{
    // copy the packed table into shared memory and sync
    [[unroll]] for (uint i = 0; i < iq3s_grid_packed_const.length(); i += wgsize.x) {
        const uint idx = i + gl_LocalInvocationIndex.x;
        if (iq3s_grid_packed_const.length() % wgsize.x == 0 || idx < iq3s_grid_packed_const.length()) {
            const uvec4 v = iq3s_grid_packed_const[idx];
            iq3s_grid_p[idx      ] = v.x;
            iq3s_grid_p[idx +  64] = v.y;
            iq3s_grid_p[idx + 128] = v.z;
            iq3s_grid_p[idx + 192] = v.w;
        }
    }
    barrier();
}

// 4 three-bit codes (bits 0..11) -> 4 grid bytes 2*c+1
uint32_t iq3_grid_expand4(const uint32_t c) {
    const uint32_t x = (c & 0x007u) | ((c & 0x038u) << 5) | ((c & 0x1C0u) << 10) | ((c & 0xE00u) << 15);
    return (x << 1) + 0x01010101u;
}

uint32_t iq3s_grid_get(const uint idx) {
    return iq3_grid_expand4(iq3s_grid_p[idx >> 1] >> ((idx & 1u) << 4));
}
#else
void init_iq_shmem(uvec3 wgsize)
{
    // copy the table into shared memory and sync
    [[unroll]] for (uint i = 0; i < iq3s_grid.length(); i += wgsize.x) {
        if (iq3s_grid.length() % wgsize.x == 0 || i + gl_LocalInvocationIndex.x < iq3s_grid.length()) {
            iq3s_grid[i + gl_LocalInvocationIndex.x] = iq_grid[IQ3S_GRID_OFFSET / 4 + i + gl_LocalInvocationIndex.x];  // bytes to uint32 index
        }
    }
    barrier();
}

uint32_t iq3s_grid_get(const uint idx) {
    return iq3s_grid[idx];
}
#endif

#endif

#define QUANT_K QUANT_K_IQ3_S
#define QUANT_R QUANT_R_IQ3_S
#define A_TYPE block_iq3_s
#define A_TYPE_PACKED16 block_iq3_s_packed16
#endif

#define QUANT_K_IQ4_XS 256
#define QUANT_R_IQ4_XS 1

struct block_iq4_xs
{
    float16_t d;
    uint16_t scales_h;
    uint8_t scales_l[QUANT_K_IQ4_XS/64];
    uint8_t qs[QUANT_K_IQ4_XS/2];
};

struct block_iq4_xs_packed16
{
    float16_t d;
    uint16_t scales_h;
    uint16_t scales_l[QUANT_K_IQ4_XS/128];
    uint16_t qs[QUANT_K_IQ4_XS/4];
};

struct block_iq4_xs_packed32
{
    float16_t d;
    uint16_t scales_h;
    uint32_t scales_l;
    uint32_t qs[QUANT_K_IQ4_XS/8];
};

#if defined(DATA_A_IQ4_XS)
#define QUANT_K QUANT_K_IQ4_XS
#define QUANT_R QUANT_R_IQ4_XS
#define A_TYPE block_iq4_xs
#define A_TYPE_PACKED16 block_iq4_xs_packed16
#define A_TYPE_PACKED32 block_iq4_xs_packed32
#endif

#define QUANT_K_IQ4_NL 32
#define QUANT_R_IQ4_NL 2

struct block_iq4_nl
{
    float16_t d;
    uint8_t qs[QUANT_K_IQ4_NL/2];
};

struct block_iq4_nl_packed16
{
    float16_t d;
    uint16_t qs[QUANT_K_IQ4_NL/2/2];
};

#if defined(DATA_A_IQ4_NL)
#define QUANT_K QUANT_K_IQ4_NL
#define QUANT_R QUANT_R_IQ4_NL
#define QUANT_AUXF 1
#define A_TYPE block_iq4_nl
#define A_TYPE_PACKED16 block_iq4_nl_packed16
#endif

#define QUANT_K_MXFP4 32
#define QUANT_R_MXFP4 2

struct block_mxfp4
{
    uint8_t e;
    uint8_t qs[QUANT_K_MXFP4/2];
};

#if defined(DATA_A_MXFP4)
#define QUANT_K QUANT_K_MXFP4
#define QUANT_R QUANT_R_MXFP4
#define QUANT_AUXF 1
#define A_TYPE block_mxfp4
#endif

#define QUANT_K_NVFP4 64
#define QUANT_R_NVFP4 1

struct block_nvfp4
{
    uint8_t d[QUANT_K_NVFP4 / 16];
    uint8_t qs[QUANT_K_NVFP4 / 2];
};

struct block_nvfp4_packed16
{
    uint16_t d[QUANT_K_NVFP4 / 16 / 2];
    uint16_t qs[QUANT_K_NVFP4 / 2 / 2];
};

struct block_nvfp4_packed32
{
    uint32_t d[QUANT_K_NVFP4 / 16 / 4];
    uint32_t qs[QUANT_K_NVFP4 / 2 / 4];
};

#if defined(DATA_A_NVFP4)
#define QUANT_K QUANT_K_NVFP4
#define QUANT_R QUANT_R_NVFP4
#define QUANT_AUXF 1
#define A_TYPE block_nvfp4
#define A_TYPE_PACKED16 block_nvfp4_packed16
#define A_TYPE_PACKED32 block_nvfp4_packed32
#endif

#if defined(DATA_A_IQ4_NL) || defined(DATA_A_IQ4_XS)
const int8_t kvalues_iq4nl_const[16] = {
    int8_t(-127), int8_t(-104), int8_t(-83), int8_t(-65), int8_t(-49), int8_t(-35), int8_t(-22), int8_t(-10),
    int8_t(1), int8_t(13), int8_t(25), int8_t(38), int8_t(53), int8_t(69), int8_t(89), int8_t(113)
};

#ifdef KVALUES_IQ4NL_I8
shared int8_t kvalues_iq4nl[16];
#else
shared FLOAT_TYPE kvalues_iq4nl[16];
#endif

#if defined(DATA_A_IQ4_NL) || defined(DATA_A_IQ4_XS)
#define NEEDS_INIT_IQ_SHMEM
void init_iq_shmem(uvec3 wgsize)
{
    // copy the table into shared memory and sync
    for (uint i = gl_LocalInvocationIndex.x; i < kvalues_iq4nl.length(); i += wgsize.x) {
#ifdef KVALUES_IQ4NL_I8
        kvalues_iq4nl[i] = kvalues_iq4nl_const[i];
#else
        kvalues_iq4nl[i] = FLOAT_TYPE(kvalues_iq4nl_const[i]);
#endif
    }
    barrier();
}

#ifdef KVALUES_IQ4NL_I8
i32vec2 iq4nl_to_i8x8(uint32_t vui) {
    const u8vec4 i0 = unpack8( vui       & 0x0F0F0F0F);
    const u8vec4 i1 = unpack8((vui >> 4) & 0x0F0F0F0F);

    return i32vec2(
        pack32(i8vec4(kvalues_iq4nl[i0.x], kvalues_iq4nl[i0.y], kvalues_iq4nl[i0.z], kvalues_iq4nl[i0.w])),
        pack32(i8vec4(kvalues_iq4nl[i1.x], kvalues_iq4nl[i1.y], kvalues_iq4nl[i1.z], kvalues_iq4nl[i1.w])));
}
#endif
#endif
#endif

#if defined(DATA_A_MXFP4) || defined(DATA_A_NVFP4)
#if !defined(USE_OCP_FP4)
const int8_t kvalues_mxfp4_const[16] = {
    int8_t(0), int8_t(1), int8_t(2), int8_t(3), int8_t(4), int8_t(6), int8_t(8), int8_t(12),
    int8_t(0), int8_t(-1), int8_t(-2), int8_t(-3), int8_t(-4), int8_t(-6), int8_t(-8), int8_t(-12),
};

shared int8_t kvalues_mxfp4[16];
#endif

#if defined(DATA_A_NVFP4) && !defined(USE_OCP_FP4)
// Cover all scale bytes accepted by ggml_validate_row_data.
// ue4m3_to_fp32_build() masks the exponent and mantissa, but checks the full byte for 0 and 0x7F.
shared float ue4m3_fp32_lut[256];

float ue4m3_to_fp32_build(uint u) {
    if (u == 0u || u == 127u) {
        return 0.0;
    }
    const uint exp = (u >> 3) & 15u;
    const uint man = u & 7u;
    if (exp == 0u) {
        return float(man) * (1.0 / 512.0);
    }
    const uint bits = (exp + 120u) << 23 | (man << 20);
    return uintBitsToFloat(bits);
}
#endif

#if (defined(DATA_A_MXFP4) || defined(DATA_A_NVFP4)) && !defined(USE_OCP_FP4)
#define NEEDS_INIT_IQ_SHMEM
void init_iq_shmem(uvec3 wgsize)
{
    // copy the table into shared memory and sync
    for (uint i = gl_LocalInvocationIndex.x; i < kvalues_mxfp4.length(); i += wgsize.x) {
        kvalues_mxfp4[i] = kvalues_mxfp4_const[i];
    }
#if defined(DATA_A_NVFP4)
    for (uint i = gl_LocalInvocationIndex.x; i < 256u; i += wgsize.x) {
        ue4m3_fp32_lut[i] = ue4m3_to_fp32_build(i);
    }
#endif
    barrier();
}
#endif
#endif

// returns the bfloat value in the low 16b.
// See ggml_compute_fp32_to_bf16
uint32_t fp32_to_bf16(float f)
{
    uint32_t u = floatBitsToUint(f);
    u = (u + (0x7fff + ((u >> 16) & 1))) >> 16;
    return u;
}

float bf16_to_fp32(uint32_t u)
{
    return uintBitsToFloat(u << 16);
}

// Saturating f32 -> OCP e4m3 conversion, ties-to-even, matches ggml_fp32_to_f8_e4m3 in ggml-impl.h.
uint8_t fp32_to_e4m3_bits(float x) {
    const uint b = floatBitsToUint(x);
    const uint sign = (b >> 24) & 0x80u;
    const uint rest = b & 0x7FFFFFFFu;
    if (rest >= 0x43E00000u) {
        // |x| >= 448 or inf: saturate; NaN gets the canonical 0x7F
        return uint8_t(rest > 0x7F800000u ? 0x7Fu : (sign | 0x7Eu));
    }
    if (rest < 0x3C800000u) {
        // below the smallest normal: round(x * 512) into the subnormal man, 8 carries into the smallest normal
        return uint8_t(sign | uint(roundEven(abs(x) * 512.0)));
    }
    uint man = (rest >> 20) & 0x7u;      // top 3 mantissa bits
    const uint rem = rest & 0xFFFFFu;    // 20 dropped bits
    uint e = (rest >> 23) - 120u;        // rebias: f32 bias 127 -> e4m3 bias 7
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1u) != 0u)) {
        man += 1u;
        if (man == 8u) {
            man = 0u;
            e += 1u;
        }
    }
    if (e >= 15u && man >= 7u) {
        // would encode NaN, saturate to 448
        return uint8_t(sign | 0x7Eu);
    }
    return uint8_t(sign | (e << 3) | man);
}

vec4 bf16_to_fp32(uvec4 u)
{
    return vec4(bf16_to_fp32(u.x), bf16_to_fp32(u.y), bf16_to_fp32(u.z), bf16_to_fp32(u.w));
}

#if defined(DATA_A_BF16)
#define A_TO_FLOAT(x) bf16_to_fp32(uint32_t(x))
#else
#define A_TO_FLOAT(x) float(x)
#endif
#if defined(DATA_B_BF16)
#define B_TO_FLOAT(x) bf16_to_fp32(uint32_t(x))
#else
#define B_TO_FLOAT(x) float(x)
#endif
#if defined(DATA_C_BF16)
#define C_TO_FLOAT(x) bf16_to_fp32(uint32_t(x))
#else
#define C_TO_FLOAT(x) float(x)
#endif
#if defined(DATA_D_BF16)
#ifdef USE_NATIVE_BF16
#define FLOAT_TO_D(x) D_TYPE(x)
#else
#define FLOAT_TO_D(x) D_TYPE(fp32_to_bf16(x))
#endif
#else
#define FLOAT_TO_D(x) D_TYPE(x)
#endif

// OCP E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa. No infinities; S.1111.111 is NaN.
#ifdef USE_NATIVE_FP8
float e4m3_to_fp32(uint8_t x) {
    return float(uintBitsToFloate4m3EXT(x));
}

vec4 e4m3_to_fp32(u8vec4 x) {
    return vec4(uintBitsToFloate4m3EXT(x));
}
#else
float e4m3_to_fp32(uint8_t input_bits) {
    const uint x = uint(input_bits);
    const uint e = (x >> 3) & 0xFu;
    const uint m = x & 0x7u;
    const uint normal = ((e + 120u) << 23) | (m << 20);
    const uint subnormal = floatBitsToUint(float(m) * (1.0 / 512.0));
    const uint magnitude = e == 0u ? subnormal : normal;
    const uint bits = (x & 0x7Fu) == 0x7Fu ? 0x7FC00000u : magnitude;
    return uintBitsToFloat(bits | ((x & 0x80u) << 24));
}

vec4 e4m3_to_fp32(u8vec4 input_bits) {
    const uvec4 x = uvec4(input_bits);
    const uvec4 e = (x >> 3) & 0xFu;
    const uvec4 m = x & 0x7u;
    const uvec4 normal = ((e + 120u) << 23) | (m << 20);
    const uvec4 subnormal = floatBitsToUint(vec4(m) * (1.0 / 512.0));
    const uvec4 magnitude = mix(normal, subnormal, equal(e, uvec4(0u)));
    const uvec4 bits = mix(magnitude, uvec4(0x7FC00000u), equal(x & 0x7Fu, uvec4(0x7Fu)));
    return uintBitsToFloat(bits | ((x & 0x80u) << 24));
}
#endif

#if defined(FLOAT16) && !defined(USE_NATIVE_FP8)
// one e4m3 byte in the low byte of each 16-bit half
// shift exp/mantissa into f16 position and rebias exp by 8; subnormals via (0x2400 | m) - 2^-6; 480.0 is the 0x7F NaN
f16vec2 e4m3x2_to_f16(uint p) {
    const uint h = (p & 0x007F007Fu) << 7;
    const f16vec2 normal = unpackFloat2x16(h + 0x20002000u);
    const f16vec2 subnormal = unpackFloat2x16(h | 0x24002400u) - f16vec2(0.015625);
    f16vec2 v = mix(normal, subnormal, lessThan(normal, f16vec2(0.015625)));
    v = mix(v, unpackFloat2x16(0x7E007E00u), equal(normal, f16vec2(480.0)));
    return unpackFloat2x16(packFloat2x16(v) | ((p & 0x00800080u) << 8));
}

f16vec4 e4m3_to_f16(uint32_t x) {
    const f16vec2 even = e4m3x2_to_f16(x & 0x00FF00FFu);
    const f16vec2 odd = e4m3x2_to_f16((x >> 8) & 0x00FF00FFu);
    return f16vec4(even.x, odd.x, even.y, odd.y);
}

f16vec2 e4m3_to_f16(uint8_t a, uint8_t b) {
    return e4m3x2_to_f16(uint(a) | (uint(b) << 16));
}

float16_t e4m3_to_f16(uint8_t x) {
    return e4m3x2_to_f16(uint(x)).x;
}
#elif defined(FLOAT16)
f16vec4 e4m3_to_f16(uint32_t x) {
    return f16vec4(e4m3_to_fp32(unpack8(x)));
}

f16vec2 e4m3_to_f16(uint8_t a, uint8_t b) {
    return f16vec2(e4m3_to_fp32(a), e4m3_to_fp32(b));
}

float16_t e4m3_to_f16(uint8_t x) {
    return float16_t(e4m3_to_fp32(x));
}
#endif

vec4 e4m3_to_fp32(uint32_t x) {
    return e4m3_to_fp32(unpack8(x));
}

float e8m0_to_fp32(uint8_t x) {
    uint32_t bits;

    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = x;
        bits = bits << 23;
    }

    return uintBitsToFloat(bits);
}

#if defined(DATA_A_NVFP4)
#if defined(USE_OCP_FP4)
floate4m3_t ue4m3_from_bits(uint8_t x) {
    if (x == uint8_t(0x7F)) {
        return floate4m3_t(0.0);
    }
    return uintBitsToFloate4m3EXT(x);
}
#endif

float ue4m3_to_fp32(uint8_t x) {
#if defined(USE_OCP_FP4)
    return float(ue4m3_from_bits(x));
#else
    return ue4m3_fp32_lut[uint(x)];
#endif
}
#endif

#if BDA

#extension GL_EXT_buffer_reference : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable

#define BDA_STORAGE_T uint64_t
#define BDA_OFFSET_T uint64_t

#else

#define BDA_STORAGE_T uvec2
#define BDA_OFFSET_T uint

#endif

#endif // !defined(GGML_TYPES_COMP)
