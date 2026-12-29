// fused MoE epilogue of the MUL_MAT_ID store (p.moe_w != 0): router weights of a MUL, per-expert scale, ADD_ID bias;
// one float array bound in place of the ids (see vk_mat_mat_id_push_constants)
layout (binding = 3) readonly buffer MOE_W {float data_moe_w[];};

// fused MoE epilogue, row_idx: (slot, token), row: output row, expert: the tile's expert
float apply_moe_w(const float v, const u16vec2 row_idx, const uint row, const uint expert) {
    if (p.moe_w == 0) {
        return v;
    }
    // bit 0: router weight, bit 1: bias; precise keeps the order of the unfused ops ((acc * scale + bias) * w)
    const uint i = row_idx.x * p.moe_w_s1 + row_idx.y * p.moe_w_s2;
    precise float r = v;
    if (p.moe_s_off != 0) {
        r = r * data_moe_w[p.moe_s_off + i];
    }
    if ((p.moe_w & 2) != 0) {
        r = r + data_moe_w[p.moe_b_off + expert * p.moe_b_s1 + row];
    }
    if ((p.moe_w & 1) != 0) {
        r = r * data_moe_w[i];
    }
    return r;
}
