#include <metal_stdlib>
using namespace metal;

struct InklingExpertsParams {
    uint dim, hidden, gate_up_row_bytes, down_row_bytes;
    uint gate_up_type, down_type, count, batch;
    float gate_cap, up_cap;
    uint shared_gate_up;
    uint paired_down;
    uint minicpm5;
};

struct InklingExpertChoice {
    uint expert, slot;
    float weight, gate_up_scale, down_scale;
};

struct InklingRouterParams {
    uint dim, experts, count;
    float scale;
    uint batch, raw_logits;
    float min_sum;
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
        if (p.raw_logits) {
            scores[expert] = logit;
        } else {
            float e = precise::exp(-abs(logit));
            scores[expert] = (logit >= 0.0f ? 1.0f : e) / (1.0f + e);
        }
    }
}

kernel void inkling_router_choices(const device float* weights [[buffer(0)]],
    const device float* scores [[buffer(1)]], device InklingExpertChoice* choices [[buffer(2)]],
    constant InklingRouterParams& p [[buffer(3)]], uint token [[thread_position_in_grid]]) {
    scores += token * p.experts;
    const uint first = token * p.count;
    const uint vector_stride = p.raw_logits ? 0 : p.experts;
    const device float* correction = weights + ulong(vector_stride) * p.dim;
    const device float* gate_scales = correction + vector_stride;
    const device float* down_scales = gate_scales + vector_stride;
    uint indices[32];
    float ranking[32];
    for (uint i = 0; i < p.count; ++i) {
        indices[i] = i;
        ranking[i] = p.raw_logits ? scores[i] : scores[i] + correction[i];
    }
    // Match the CPU selection exactly, including rank order and ties. The
    // correction participates in selection only, never in mixture weights.
    uint minimum = 0;
    for (uint i = 1; i < p.count; ++i) {
        if (ranking[i] < ranking[minimum]) minimum = i;
    }
    for (uint i = p.count; i < p.experts; ++i) {
        float score = p.raw_logits ? scores[i] : scores[i] + correction[i];
        if (!(score > ranking[minimum])) continue;
        indices[minimum] = i;
        ranking[minimum] = score;
        minimum = 0;
        for (uint j = 1; j < p.count; ++j) {
            if (ranking[j] < ranking[minimum]) minimum = j;
        }
    }
    float sum = 0.0f;
    if (p.raw_logits) {
        // Qwen4 ranks raw logits and normalizes only the selected experts.
        float maximum = ranking[0];
        for (uint i = 1; i < p.count; ++i) {
            if (ranking[i] > maximum) maximum = ranking[i];
        }
        for (uint i = 0; i < p.count; ++i) {
            ranking[i] = precise::exp(ranking[i] - maximum);
            sum += ranking[i];
        }
    } else {
        for (uint i = 0; i < p.count; ++i) sum += scores[indices[i]];
        sum += 1e-20f;
    }
    float inverse = 1.0f / sum;
    for (uint i = 0; i < p.count; ++i) {
        uint expert = indices[i];
        float weight = ((p.raw_logits ? ranking[i] : scores[expert]) * inverse) * p.scale;
        choices[first + i] = {expert, first + i, weight,
            p.raw_logits ? 1.0f : gate_scales[expert], p.raw_logits ? 1.0f : down_scales[expert]};
    }
}

// MiniCPM5 selects 16 of 160 experts. Keep one slot per SIMD lane. Walk
// candidates in input order and replace the first minimum on strict wins,
// preserving the CPU's tie handling and the order of the final reduction.
kernel void minicpm5_router_choices(const device float* weights [[buffer(0)]],
    const device float* scores [[buffer(1)]], device InklingExpertChoice* choices [[buffer(2)]],
    constant InklingRouterParams& p [[buffer(3)]], uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    scores += token * p.experts;
    const device float* correction = weights + ulong(p.experts) * p.dim;
    uint expert = lane;
    float rank = lane < p.count ? scores[lane] + correction[lane] : INFINITY;
    float minimum = simd_min(rank);
    for (uint base = p.count; base < p.experts; base += 32) {
        uint i = base + lane;
        float candidate = i < p.experts ? scores[i] + correction[i] : -INFINITY;
        // The cutoff only rises. Skip an entire block if no candidate wins.
        if (simd_max(candidate) <= minimum) continue;
        for (uint j = 0; j < min(32u, p.experts - base); ++j) {
            float score = simd_shuffle(candidate, ushort(j));
            if (score > minimum) {
                uint replace = simd_min(rank == minimum ? lane : 32u);
                if (lane == replace) { rank = score; expert = base + j; }
                minimum = simd_min(rank);
            }
        }
    }
    float probability = lane < p.count ? scores[expert] : 0.0f;
    float sum = 0.0f;
    for (uint i = 0; i < p.count; ++i) sum += simd_shuffle(probability, ushort(i));
    if (lane < p.count) {
        uint slot = token * p.count + lane;
        float weight = (probability * (1.0f / max(sum, p.min_sum))) * p.scale;
        choices[slot] = {expert, slot, weight, 1.0f, 1.0f};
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

static inline float iq2_iq3_tile(const device uchar* block, const device uchar* table, uint type,
        uint group, uint lane, thread float4& low, thread float4& high) {
    const uint code = 4 * group + lane;
    const device packed_uchar4* grid = reinterpret_cast<const device packed_uchar4*>(table);
    uchar4 lo, hi;
    uint signs;
    float scale;
    if (type == 17 || type == 22) { // IQ2_XS and IQ2_S
        uint index;
        if (type == 17) {
            uint packed = uint(block[2 + 2 * code]) | (uint(block[3 + 2 * code]) << 8);
            index = packed & 511;
            signs = iq_even_signs(packed >> 9);
            scale = 0.5f + float((block[66 + group] >> (4 * (lane / 2))) & 15);
        } else {
            index = uint(block[2 + code]) | (uint((block[66 + group] >> (2 * lane)) & 3) << 8);
            signs = block[34 + code];
            scale = 0.5f + float((block[74 + group] >> (4 * (lane / 2))) & 15);
        }
        lo = grid[2 * index];
        hi = grid[2 * index + 1];
        scale *= 0.25f;
    } else { // IQ3_XXS and IQ3_S
        uint i0 = block[2 + code * 2];
        uint i1 = block[3 + code * 2];
        if (type == 18) {
            uchar4 bits = *reinterpret_cast<const device packed_uchar4*>(block + 66 + 4 * group);
            uint packed = as_type<uint>(bits);
            signs = iq_even_signs((packed >> (7 * lane)) & 127);
            scale = (0.5f + float(packed >> 28)) * 0.5f;
        } else {
            uint high = uint(block[66 + group]) >> (2 * lane);
            i0 |= (high & 1u) << 8;
            i1 |= (high & 2u) << 7;
            signs = block[74 + code];
            scale = float(1 + 2 * ((block[106 + group / 2] >> (4 * (group & 1))) & 15));
        }
        lo = grid[i0];
        hi = grid[i1];
    }
    uchar4 bits = uchar4(signs);
    float4 a = float4(lo), b = float4(hi);
    low = select(a, -a, (bits & uchar4(1, 2, 4, 8)) != uchar4(0));
    high = select(b, -b, (bits & uchar4(16, 32, 64, 128)) != uchar4(0));
    return read_scale(block) * scale;
}

static inline float iq2_iq3_tile_dot(const device uchar* block, const device uchar* table, uint type,
        uint group, uint lane, float4 x0, float4 x1) {
    float4 low, high;
    float scale = iq2_iq3_tile(block, table, type, group, lane, low, high);
    return scale * (dot(low, x0) + dot(high, x1));
}

static inline float iq4_xs_tile_dot(const device uchar* row, uint group, uint quarter, float4 x0, float4 x1) {
    const uint subgroup = group & 7u;
    const device uchar* block = row + (group / 8) * 136;
    const uint high = uint(block[2]) | (uint(block[3]) << 8);
    const uint low = uint(block[4 + subgroup / 2]) >> (4 * (subgroup & 1u));
    const int scale = int((((high >> (2 * subgroup)) & 3u) << 4) | (low & 15u)) - 32;
    uchar4 bytes = *reinterpret_cast<const device packed_uchar4*>(block + 8 + 16 * subgroup + 4 * quarter);
    float4 lo = iq4_nl_lookup(bytes & uchar4(15));
    float4 hi = iq4_nl_lookup(bytes >> uchar4(4));
    return (read_scale(block) * float(scale)) * (dot(lo, x0) + dot(hi, x1));
}

static inline float packed_row_dot(const device uchar* row, const device float* x, const device uchar* table,
        uint cols, uint type, uint lane) {
    float acc = 0.0f;
    if (type == 8) { // Q8_0
        const uint quarter = lane & 3u;
        const device float4* x4 = reinterpret_cast<const device float4*>(x);
        for (uint b = lane / 4; b < cols / 32; b += 8) {
            const device uchar* block = row + b * 34;
            const device packed_char4* packed = reinterpret_cast<const device packed_char4*>(block + 2);
            char4 lo = packed[quarter], hi = packed[quarter + 4];
            uint input = b * 8 + quarter;
            acc += read_scale(block) * (dot(float4(lo), x4[input]) + dot(float4(hi), x4[input + 4]));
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
        // One lane consumes a full signed group of eight codebook values.
        const uint in_group = lane & 3u;
        const device float4* x4 = reinterpret_cast<const device float4*>(x);
        for (uint group = lane / 4; group < cols / 32; group += 8) {
            const device uchar* block = row + (group / 8) * stride;
            const uint i = group * 8 + 2 * in_group;
            acc += iq2_iq3_tile_dot(block, table, type, group & 7u, in_group, x4[i], x4[i + 1]);
        }
    } else {
        uint stride = type == 10 ? 84 : type == 11 ? 110 : type == 12 ? 144 : type == 13 ? 176 : 210;
        for (uint i = lane; i < cols; i += 32) {
            acc += k_quant_value(row + (i / 256) * stride, type, i % 256) * x[i];
        }
    }
    return simd_sum(acc);
}

// Zero leaves the type in the dispatch parameters for the generic pipeline.
constant uint inkling_expert_type [[function_constant(0)]];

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
    const uint type = inkling_expert_type != 0 ? inkling_expert_type : p.gate_up_type;
    float gate = packed_row_dot(gate_row, input, table, p.dim, type, lane);
    float up = packed_row_dot(up_row, input, table, p.dim, type, lane);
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

// Eight lanes share the scales for two Q4_K groups, each reading the two
// weights packed into the same byte. One SIMD group covers a full superblock.
static inline void q4_k_pair(const device uchar* block, uint pair, uint quarter, thread float4& lo, thread float4& hi) {
    const uint j = (pair & 1u) * 2;
    const device uchar* scales = block + 4;
    uchar2 scale, minimum;
    if (pair < 2) {
        scale = uchar2(scales[j], scales[j + 1]) & uchar2(63);
        minimum = uchar2(scales[j + 4], scales[j + 5]) & uchar2(63);
    } else {
        uchar2 high = uchar2(scales[j + 8], scales[j + 9]);
        scale = (high & uchar2(15)) | (uchar2(scales[j], scales[j + 1]) >> uchar2(6) << uchar2(4));
        minimum = (high >> uchar2(4)) | (uchar2(scales[j + 4], scales[j + 5]) >> uchar2(6) << uchar2(4));
    }
    const float2 d = read_scale(block) * float2(scale);
    const float2 m = read_scale(block + 2) * float2(minimum);
    uchar4 packed = *reinterpret_cast<const device packed_uchar4*>(block + 16 + pair * 32 + quarter * 4);
    lo = d.x * float4(packed & uchar4(15)) - m.x;
    hi = d.y * float4(packed >> uchar4(4)) - m.y;
}

static inline float q4_k_pair_dot(const device uchar* block, uint pair, uint quarter, float4 x0, float4 x1) {
    float4 lo, hi;
    q4_k_pair(block, pair, quarter, lo, hi);
    return dot(lo, x0) + dot(hi, x1);
}

// Q6_K uses a separate pair of high bits for each quarter of 128
// values. Keep the same two 32-value activation tiles as Q4_K.
static inline void q6_k_pair(const device uchar* block, uint pair, uint quarter, thread float4& lo, thread float4& hi) {
    const uint halfBlock = pair / 2, side = pair & 1;
    const device uchar* low = block + halfBlock * 64 + quarter * 4;
    uchar4 a = *reinterpret_cast<const device packed_uchar4*>(low);
    uchar4 b = *reinterpret_cast<const device packed_uchar4*>(low + 32);
    uchar4 high = *reinterpret_cast<const device packed_uchar4*>(block + 128 + halfBlock * 32 + quarter * 4);
    a = (a >> uchar4(4 * side)) & uchar4(15);
    b = (b >> uchar4(4 * side)) & uchar4(15);
    high >>= uchar4(4 * side);
    const device char* sc = reinterpret_cast<const device char*>(block + 192 + 4 * pair + quarter / 4);
    float d = read_scale(block + 208);
    lo = (float4(a | ((high & uchar4(3)) << uchar4(4))) - 32.0f) * (d * float(sc[0]));
    hi = (float4(b | ((high & uchar4(12)) << uchar4(2))) - 32.0f) * (d * float(sc[2]));
}

// Qwen4 stores gate and up as independent expert-major tensors. Reuse each
// activation tile in the two projections and write only the SwiGLU product.
kernel void qwen4_gate_up(
    const device uchar* gate_bank [[buffer(0)]], const device float* x [[buffer(1)]],
    device float* hidden [[buffer(2)]], constant InklingExpertsParams& p [[buffer(3)]],
    const device InklingExpertChoice* choices [[buffer(4)]], const device uchar* up_bank [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x * 4 + simd;
    if (row >= p.hidden) return;
    const InklingExpertChoice choice = choices[group.y];
    const ulong offset = (ulong(choice.expert) * p.hidden + row) * p.gate_up_row_bytes;
    const device uchar* gate_row = gate_bank + offset;
    const device uchar* up_row = up_bank + offset;
    const device float4* x4 = reinterpret_cast<const device float4*>(x + (choice.slot / p.count) * p.dim);
    float gate = 0.0f, up = 0.0f;
    if (p.minicpm5) {
        // Eight lanes per block let each lane reuse the scale header for
        // four activation pairs. MiniCPM5's gate and up are both Q4_K.
        const uint quarter = lane & 7;
        for (uint b = lane / 8; b < p.dim / 256; b += 4) {
            #pragma clang loop unroll(full)
            for (uint pair = 0; pair < 4; ++pair) {
                uint i = b * 64 + pair * 16 + quarter;
                float4 x0 = x4[i], x1 = x4[i + 8];
                gate += q4_k_pair_dot(gate_row + b * 144, pair, quarter, x0, x1);
                up += q4_k_pair_dot(up_row + b * 144, pair, quarter, x0, x1);
            }
        }
    } else if (inkling_expert_type == 12) { // Q4_K
        const uint pair = lane / 8, quarter = lane & 7u;
        for (uint b = 0; b < p.dim / 256; b++) {
            const uint i = b * 64 + pair * 16 + quarter;
            float4 x0 = x4[i], x1 = x4[i + 8];
            gate += q4_k_pair_dot(gate_row + b * 144, pair, quarter, x0, x1);
            up += q4_k_pair_dot(up_row + b * 144, pair, quarter, x0, x1);
        }
    } else { // IQ4_XS
        const uint quarter = lane & 3u;
        for (uint tile = lane / 4; tile < p.dim / 32; tile += 8) {
            const uint i = tile * 8 + quarter;
            float4 x0 = x4[i], x1 = x4[i + 4];
            gate += iq4_xs_tile_dot(gate_row, tile, quarter, x0, x1);
            up += iq4_xs_tile_dot(up_row, tile, quarter, x0, x1);
        }
    }
    gate = simd_sum(gate) * choice.gate_up_scale;
    up = simd_sum(up) * choice.gate_up_scale;
    if (lane == 0) {
        const float e = precise::exp(-abs(gate));
        const float sigmoid = (gate >= 0.0f ? 1.0f : e) / (1.0f + e);
        hidden[group.y * p.hidden + row] = (gate * sigmoid) * up;
    }
}

kernel void qwen4_down(
    const device uchar* weights [[buffer(0)]], const device float* hidden [[buffer(1)]],
    device float* down [[buffer(2)]], constant InklingExpertsParams& p [[buffer(3)]],
    const device InklingExpertChoice* choices [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x * 4 + simd;
    if (row >= p.dim) return;
    const InklingExpertChoice choice = choices[group.y];
    const device uchar* data = weights + (ulong(choice.expert) * p.dim + row) * p.down_row_bytes;
    const device float* x = hidden + group.y * p.hidden;
    float sum = 0.0f;
    if (p.minicpm5) {
        // A 512-wide row has just two blocks. Use half a SIMD group per
        // block, with the same unpacking as the grouped prompt kernel.
        const device float4* x4 = reinterpret_cast<const device float4*>(x);
        const uint quarter = lane & 7;
        for (uint b = lane / 16; b < p.hidden / 256; b += 2) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint pair = 2 * j + ((lane / 8) & 1);
                uint i = b * 64 + pair * 16 + quarter;
                float4 low, high;
                if (inkling_expert_type == 12) q4_k_pair(data + b * 144, pair, quarter, low, high);
                else q6_k_pair(data + b * 210, pair, quarter, low, high);
                sum += dot(low, x4[i]) + dot(high, x4[i+8]);
            }
        }
        sum = simd_sum(sum);
    } else if (inkling_expert_type == 12) { // Q4_K
        const device float4* x4 = reinterpret_cast<const device float4*>(x);
        const uint pair = lane / 8, quarter = lane & 7u;
        for (uint b = 0; b < p.hidden / 256; b++) {
            const uint i = b * 64 + pair * 16 + quarter;
            sum += q4_k_pair_dot(data + b * 144, pair, quarter, x4[i], x4[i + 8]);
        }
        sum = simd_sum(sum);
    } else { // Q6_K has no codebook.
        sum = packed_row_dot(data, x, nullptr, p.hidden, 14, lane);
    }
    if (lane == 0) down[choice.slot * p.dim + row] = choice.weight * (choice.down_scale * sum);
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
    const uint type = inkling_expert_type != 0 ? inkling_expert_type : p.down_type;
    float sum = packed_row_dot(data, hidden + group.y * p.hidden, table, p.hidden, type, lane);
    if (lane == 0) down[choice.slot * p.dim + row] = choice.weight * (choice.down_scale * sum);
}

kernel void inkling_reduce(const device float* down [[buffer(0)]], device float* out [[buffer(1)]],
    constant InklingExpertsParams& p [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= p.dim) return;
    uint start = pos.y * p.count;
    float sum = 0.0f;
    for (uint i = 0; i < p.count; ++i) sum += down[(start + i) * p.dim + pos.x];
    uint index = pos.y * p.dim + pos.x;
    // MiniCPM5's always-on expert has already written its contribution.
    if (p.minicpm5) sum += out[index];
    out[index] = sum;
}
