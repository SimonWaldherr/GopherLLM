#include <metal_stdlib>
using namespace metal;

struct InklingExpertsParams {
    uint dim, hidden, gate_up_row_bytes, down_row_bytes;
    uint gate_up_type, down_type, count, batch;
    float gate_cap, up_cap;
};

struct InklingExpertChoice {
    uint expert, slot;
    float weight, gate_up_scale, down_scale;
};

struct InklingRouterParams {
    uint dim, experts, count;
    float scale;
};

kernel void inkling_router_scores(const device float* weights [[buffer(0)]],
    const device float* input [[buffer(1)]], device float* scores [[buffer(2)]],
    constant InklingRouterParams& p [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint expert = group * 4 + simd;
    if (expert >= p.experts) return;
    const device float* row = weights + ulong(expert) * p.dim;
    float dot = 0.0f;
    for (uint i = lane; i < p.dim; i += 32) dot += row[i] * input[i];
    float logit = simd_sum(dot);
    if (lane == 0) {
        float e = precise::exp(-abs(logit));
        scores[expert] = (logit >= 0.0f ? 1.0f : e) / (1.0f + e);
    }
}

kernel void inkling_router_choices(const device float* weights [[buffer(0)]],
    const device float* scores [[buffer(1)]], device InklingExpertChoice* choices [[buffer(2)]],
    constant InklingRouterParams& p [[buffer(3)]]) {
    const device float* correction = weights + ulong(p.experts) * p.dim;
    const device float* gate_scales = correction + p.experts;
    const device float* down_scales = gate_scales + p.experts;
    uint indices[32];
    float ranking[32];
    for (uint i = 0; i < p.count; ++i) {
        indices[i] = i;
        ranking[i] = scores[i] + correction[i];
    }
    // Match the CPU selection exactly, including rank order and ties. The
    // correction participates in selection only, never in mixture weights.
    uint minimum = 0;
    for (uint i = 1; i < p.count; ++i) {
        if (ranking[i] < ranking[minimum]) minimum = i;
    }
    for (uint i = p.count; i < p.experts; ++i) {
        float score = scores[i] + correction[i];
        if (!(score > ranking[minimum])) continue;
        indices[minimum] = i;
        ranking[minimum] = score;
        minimum = 0;
        for (uint j = 1; j < p.count; ++j) {
            if (ranking[j] < ranking[minimum]) minimum = j;
        }
    }
    float sum = 0.0f;
    for (uint i = 0; i < p.count; ++i) sum += scores[indices[i]];
    float inverse = 1.0f / (sum + 1e-20f);
    for (uint i = 0; i < p.count; ++i) {
        uint expert = indices[i];
        choices[i] = {expert, i, (scores[expert] * inverse) * p.scale, gate_scales[expert], down_scales[expert]};
    }
}

// GGUF blocks store their binary16 scales little-endian. Expert planes and
// quantized blocks need not start at an aligned half address.
static inline float read_scale(const device uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

constant char iq4_nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline float4 iq4_nl_lookup(uchar4 code) {
    return float4(iq4_nl_values[code.x], iq4_nl_values[code.y], iq4_nl_values[code.z], iq4_nl_values[code.w]);
}

constant char fp4_doubled_values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static inline float4 nvfp4_lookup(uchar4 code) {
    return float4(fp4_doubled_values[code.x], fp4_doubled_values[code.y], fp4_doubled_values[code.z], fp4_doubled_values[code.w]);
}

// Half the E4M3 scale pairs with the doubled E2M1 codebook above. GGUF
// treats the reserved positive NaN code as zero.
static inline float read_nvfp4_scale(uchar bits) {
    if (bits == 127) return 0.0f;
    int mantissa = bits & 7;
    int exponent = (bits >> 3) & 15;
    return exponent == 0 ? float(mantissa) / 1024.0f : ldexp(float(8 + mantissa), exponent - 11);
}

static inline float k_quant_value(const device uchar* block, uint type, uint i) {
    uint group32 = i / 32;
    uint lane = i % 32;
    if (type == 11) { // Q3_K
        uint shift = group32 % 4;
        uint scale_group = i / 16;
        uchar high = block[104 + scale_group % 4];
        uchar lo = block[96 + scale_group % 8];
        int scale = int((lo >> (4 * (scale_group / 8))) & 15)
                  + 16 * int((high >> (2 * (scale_group / 4))) & 3) - 32;
        int q = int((block[32 + 32 * (group32 / 4) + lane] >> (2 * shift)) & 3);
        if ((block[lane] & (1u << group32)) == 0) q -= 4;
        return read_scale(block + 108) * float(scale * q);
    }
    if (type == 10) { // Q2_K
        uchar scale = block[i / 16];
        uint q = (block[16 + 32 * (group32 / 4) + lane] >> (2 * (group32 % 4))) & 3;
        return read_scale(block + 80) * float((scale & 15) * q) - read_scale(block + 82) * float(scale >> 4);
    }
    if (type == 14) { // Q6_K
        uint quarter = group32 % 4;
        uchar low = block[64 * (group32 / 4) + 32 * (quarter % 2) + lane];
        uchar high = block[128 + 32 * (group32 / 4) + lane];
        int q = int((low >> (4 * (quarter / 2))) & 15) + 16 * int((high >> (2 * quarter)) & 3) - 32;
        int scale = int(as_type<char>(block[192 + i / 16]));
        return read_scale(block + 208) * float(scale * q);
    }
    // Q4_K and Q5_K share the scale/min layout and the low-nibble order.
    const device uchar* scales = block + 4;
    uint scale, minimum;
    if (group32 < 4) {
        scale = scales[group32] & 63;
        minimum = scales[group32 + 4] & 63;
    } else {
        scale = (scales[group32 + 4] & 15) | (uint(scales[group32 - 4] >> 6) << 4);
        minimum = (scales[group32 + 4] >> 4) | (uint(scales[group32] >> 6) << 4);
    }
    uint low_offset = type == 12 ? 16 : 48;
    uint q = (block[low_offset + 32 * (group32 / 2) + lane] >> (4 * (group32 % 2))) & 15;
    if (type == 13) q += 16 * ((block[16 + lane] >> group32) & 1);
    return read_scale(block) * float(scale * q) - read_scale(block + 2) * float(minimum);
}

static inline uint iq_even_signs(uint mask) {
    return mask | ((popcount(mask) & 1) << 7);
}

static inline float iq_quant_value(const device uchar* block, const device uchar* table, uint type, uint i) {
    uint group = i / 32;
    uint code = i / 8;
    uint lane = i % 8;
    uint magnitude, signs;
    float scale;
    if (type == 17) { // IQ2_XS
        uint packed = uint(block[2 + 2 * code]) | (uint(block[3 + 2 * code]) << 8);
        magnitude = table[(packed & 511) * 8 + lane];
        signs = iq_even_signs(packed >> 9);
        scale = (0.5f + float((block[66 + group] >> (4 * ((i / 16) % 2))) & 15)) * 0.25f;
    } else if (type == 22) { // IQ2_S
        uint index = uint(block[2 + code]) | (uint((block[66 + group] >> (2 * (code % 4))) & 3) << 8);
        magnitude = table[index * 8 + lane];
        signs = block[34 + code];
        scale = (0.5f + float((block[74 + group] >> (4 * ((i / 16) % 2))) & 15)) * 0.25f;
    } else if (type == 18) { // IQ3_XXS
        const device uchar* p = block + 66 + 4 * group;
        uint packed = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
        magnitude = table[uint(block[2 + i / 4]) * 4 + i % 4];
        signs = iq_even_signs((packed >> (7 * (code % 4))) & 127);
        scale = (0.5f + float(packed >> 28)) * 0.5f;
    } else { // IQ3_S
        uint index = uint(block[2 + i / 4]) | (uint((block[66 + group] >> ((i / 4) % 8)) & 1) << 8);
        magnitude = table[index * 4 + i % 4];
        signs = block[74 + code];
        scale = float(1 + 2 * ((block[106 + group / 2] >> (4 * (group % 2))) & 15));
    }
    int q = (signs & (1u << lane)) == 0 ? int(magnitude) : -int(magnitude);
    return read_scale(block) * (scale * float(q));
}

static inline float packed_row_dot(const device uchar* row, const device float* x, const device uchar* table,
        uint cols, uint type, uint lane) {
    float acc = 0.0f;
    if (type == 8) { // Q8_0
        for (uint i = lane; i < cols; i += 32) {
            const device uchar* block = row + (i / 32) * 34;
            acc += read_scale(block) * float(as_type<char>(block[2 + lane])) * x[i];
        }
    } else if (type == 20) { // IQ4_NL
        // Four lanes consume one block. Each lane loads four packed bytes
        // and the two corresponding activation vectors, then scales once.
        // 18-byte blocks alternate between aligned and unaligned addresses.
        const uint quarter = lane & 3u;
        const device float4* x4 = reinterpret_cast<const device float4*>(x);
        for (uint b = lane / 4; b < cols / 32; b += 8) {
            const device uchar* block = row + b * 18;
            uchar4 packed = *reinterpret_cast<const device packed_uchar4*>(block + 2 + quarter * 4);
            float4 lo = iq4_nl_lookup(packed & uchar4(15));
            float4 hi = iq4_nl_lookup(packed >> uchar4(4));
            uint input = b * 8 + quarter;
            acc += read_scale(block) * (dot(lo, x4[input]) + dot(hi, x4[input + 4]));
        }
    } else if (type == 40) { // NVFP4
        // Two lanes share a UE4M3 scale and cover both nibble halves of
        // their 16-weight subgroup. Four such groups make a 64-weight block.
        const uint pair_lane = lane & 1u;
        const device float4* x4 = reinterpret_cast<const device float4*>(x);
        for (uint group = lane / 2; group < cols / 16; group += 16) {
            const device uchar* block = row + (group / 4) * 36;
            const uint subgroup = group & 3u;
            uchar4 packed = *reinterpret_cast<const device packed_uchar4*>(block + 4 + subgroup * 8 + pair_lane * 4);
            float4 lo = nvfp4_lookup(packed & uchar4(15));
            float4 hi = nvfp4_lookup(packed >> uchar4(4));
            uint input = group * 4 + pair_lane;
            acc += read_nvfp4_scale(block[subgroup]) * (dot(lo, x4[input]) + dot(hi, x4[input + 2]));
        }
    } else if (type == 17 || type == 18 || type == 21 || type == 22) {
        uint stride = type == 17 ? 74 : type == 18 ? 98 : type == 21 ? 110 : 82;
        for (uint i = lane; i < cols; i += 32) {
            acc += iq_quant_value(row + (i / 256) * stride, table, type, i % 256) * x[i];
        }
    } else {
        uint stride = type == 10 ? 84 : type == 11 ? 110 : type == 12 ? 144 : type == 13 ? 176 : 210;
        for (uint i = lane; i < cols; i += 32) {
            acc += k_quant_value(row + (i / 256) * stride, type, i % 256) * x[i];
        }
    }
    return simd_sum(acc);
}

kernel void inkling_gate_up(
    const device uchar* weights [[buffer(0)]], const device float* x [[buffer(1)]],
    device float* hidden [[buffer(2)]], constant InklingExpertsParams& p [[buffer(3)]],
    const device InklingExpertChoice* choices [[buffer(4)]], const device uchar* table [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + simd;
    if (row >= p.hidden) return;
    InklingExpertChoice choice = choices[group.y];
    ulong expert_row = ulong(choice.expert) * p.hidden * 2 + row;
    const device uchar* gate_row = weights + expert_row * p.gate_up_row_bytes;
    const device uchar* up_row = gate_row + ulong(p.hidden) * p.gate_up_row_bytes;
    const device float* input = x + (choice.slot / p.count) * p.dim;
    float gate = packed_row_dot(gate_row, input, table, p.dim, p.gate_up_type, lane);
    float up = packed_row_dot(up_row, input, table, p.dim, p.gate_up_type, lane);
    if (lane == 0) {
        gate *= choice.gate_up_scale;
        up *= choice.gate_up_scale;
        float clipped_gate = p.gate_cap * tanh(gate / p.gate_cap);
        float clipped_up = p.up_cap * tanh(up / p.up_cap);
        float e = precise::exp(-abs(gate));
        float sigmoid = (gate >= 0.0f ? 1.0f : e) / (1.0f + e);
        hidden[group.y * p.hidden + row] = clipped_gate * sigmoid * clipped_up;
    }
}

kernel void inkling_down(
    const device uchar* weights [[buffer(0)]], const device float* hidden [[buffer(1)]],
    device float* down [[buffer(2)]], constant InklingExpertsParams& p [[buffer(3)]],
    const device InklingExpertChoice* choices [[buffer(4)]], const device uchar* table [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + simd;
    if (row >= p.dim) return;
    InklingExpertChoice choice = choices[group.y];
    ulong expert_row = ulong(choice.expert) * p.dim + row;
    const device uchar* data = weights + expert_row * p.down_row_bytes;
    float sum = packed_row_dot(data, hidden + group.y * p.hidden, table, p.hidden, p.down_type, lane);
    if (lane == 0) down[choice.slot * p.dim + row] = choice.weight * (choice.down_scale * sum);
}

kernel void inkling_reduce(const device float* down [[buffer(0)]], device float* out [[buffer(1)]],
    constant InklingExpertsParams& p [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= p.dim) return;
    uint start = pos.y * p.count;
    float sum = 0.0f;
    for (uint i = 0; i < p.count; ++i) sum += down[(start + i) * p.dim + pos.x];
    out[pos.y * p.dim + pos.x] = sum;
}
