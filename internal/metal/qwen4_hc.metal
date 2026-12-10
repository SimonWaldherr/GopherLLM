#include <metal_stdlib>
using namespace metal;

struct Qwen4HCShape {
    uint dim, streams, rank;
    float epsilon;
};

static inline float qwen4_hc_sigmoid(float x) {
    float e = precise::exp(-abs(x));
    return (x >= 0.0f ? 1.0f : e) / (1.0f + e);
}

kernel void qwen4_hc_normalize(
    const device float* residual [[buffer(0)]],
    const device float* gamma [[buffer(1)]],
    device float* normalized [[buffer(2)]],
    constant Qwen4HCShape& p [[buffer(3)]],
    uint stream [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[4];
    uint start = stream * p.dim;
    float squares = 0.0f;
    for (uint i = tid; i < p.dim; i += 128) {
        float v = residual[start + i];
        squares += v * v;
    }
    squares = simd_sum(squares);
    if (lane == 0) partial[simd] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = simd_sum(lane < 4 ? partial[lane] : 0.0f);
    float inv = rsqrt(sum / float(p.dim) + p.epsilon);
    for (uint i = tid; i < p.dim; i += 128) {
        uint j = start + i;
        normalized[j] = residual[j] * inv * gamma[j];
    }
}

kernel void qwen4_hc_silu(device float* projected [[buffer(0)]],
    constant Qwen4HCShape& p [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.rank) return;
    float x = projected[i] / float(p.streams);
    projected[i] = x * qwen4_hc_sigmoid(x);
}

kernel void qwen4_hc_mix(const device float* normalized [[buffer(0)]],
    const device float* gate [[buffer(1)]], device float* mixed [[buffer(2)]],
    constant Qwen4HCShape& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.dim) return;
    float value = 0.0f;
    for (uint stream = 0; stream < p.streams; stream++) {
        uint j = stream * p.dim + i;
        value += normalized[j] * qwen4_hc_sigmoid(gate[j]);
    }
    mixed[i] = value / float(p.streams);
}

static inline void qwen4_hc_mix4(const device float* normalized, device float* mixed,
    uint row, uint dim, uint lane, float sum, float scale) {
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 1);
    float contribution = 0.0f;
    if (lane % 8 == 0) {
        contribution = normalized[row] * qwen4_hc_sigmoid(sum * scale);
    }
    float total = simd_shuffle(contribution, 0) + simd_shuffle(contribution, 8) +
        simd_shuffle(contribution, 16) + simd_shuffle(contribution, 24);
    if (lane == 0) mixed[dim] = total * 0.25f;
}

static inline float qwen4_hc_half(const device uchar* packed) {
    ushort bits = ushort(packed[0]) | (ushort(packed[1]) << 8);
    return float(as_type<half>(bits));
}

// For the four-stream, rank-256 GGUF mixer, each SIMDgroup produces one
// model lane. Eight threads reduce one packed row per stream, then mix
// the four gated values without writing out the projected rows.
kernel void qwen4_hc_q4_mix(const device uchar* weights [[buffer(0)]],
    const device float4* rank [[buffer(1)]], const device float* normalized [[buffer(2)]],
    device float* mixed [[buffer(3)]], constant Qwen4HCShape& p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint dim = group * 4 + simd;
    if (dim >= p.dim) return;
    uint row = (lane / 8) * p.dim + dim;
    uint quad = lane % 8;
    const device uchar* block = weights + ulong(row) * 144;
    const device uchar* codes = block + 4;
    const device packed_uchar4* packed = reinterpret_cast<const device packed_uchar4*>(block + 16);
    float d = qwen4_hc_half(block), dmin = qwen4_hc_half(block + 2);
    float sum = 0.0f;
    #pragma unroll
    for (uint pair = 0; pair < 4; pair++) {
        uint j = (pair % 2) * 2;
        uint2 sc = uint2(codes[j], codes[j + 1]);
        uint2 mn = uint2(codes[j + 4], codes[j + 5]);
        if (pair < 2) {
            sc &= 63u;
            mn &= 63u;
        } else {
            // Entries 4–7 store their low four bits in the last four bytes.
            uint2 high = uint2(codes[j + 8], codes[j + 9]);
            sc = (high & 15u) | ((sc >> 6) << 4);
            mn = (high >> 4) | ((mn >> 6) << 4);
        }
        float2 scale = d * float2(sc);
        float2 minimum = dmin * float2(mn);
        uint4 q = uint4(uchar4(packed[pair * 8 + quad]));
        uint i = pair * 16 + quad;
        sum += dot(scale.x * float4(q & 15u) - minimum.x, rank[i]);
        sum += dot(scale.y * float4(q >> 4) - minimum.y, rank[i + 8]);
    }
    qwen4_hc_mix4(normalized, mixed, row, dim, lane, sum, 1.0f);
}

kernel void qwen4_hc_q6_mix(const device uchar* weights [[buffer(0)]],
    const device float* rank [[buffer(1)]], const device float* normalized [[buffer(2)]],
    device float* mixed [[buffer(3)]], constant Qwen4HCShape& p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint dim = group * 4 + simd;
    if (dim >= p.dim) return;
    uint stream = lane / 8;
    uint row = stream * p.dim + dim;
    const device uchar* packed = weights + ulong(row) * 210;

    float sum = 0.0f;
    #pragma unroll
    for (uint halfBlock = 0; halfBlock < 2; halfBlock++) {
        const device uchar* lo = packed + halfBlock * 64;
        const device uchar* hi = packed + 128 + halfBlock * 32;
        const device uchar* scales = packed + 192 + halfBlock * 8;
        const device float* x = rank + halfBlock * 128;
        #pragma unroll
        for (uint i = lane % 8; i < 32; i += 8) {
            uint first = lo[i];
            uint second = lo[i + 32];
            uint high = hi[i];
            float4 codes = float4(
                (first & 15) | ((high & 3) << 4),
                (second & 15) | ((high & 12) << 2),
                (first >> 4) | (high & 48),
                (second >> 4) | ((high & 192) >> 2));
            const device uchar* s = scales + i / 16;
            float4 factors = float4(as_type<char>(s[0]), as_type<char>(s[2]),
                as_type<char>(s[4]), as_type<char>(s[6]));
            float4 inputs = float4(x[i], x[i + 32], x[i + 64], x[i + 96]);
            sum += dot((codes - 32.0f) * factors, inputs);
        }
    }
    qwen4_hc_mix4(normalized, mixed, row, dim, lane, sum, qwen4_hc_half(packed + 208));
}

kernel void qwen4_hc_scatter(device float* residual [[buffer(0)]],
    const device float* update [[buffer(1)]], const device float* projected [[buffer(2)]],
    constant Qwen4HCShape& p [[buffer(3)]],
    uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.dim) return;
    float weight = 2.0f * qwen4_hc_sigmoid(projected[p.rank + i.y] / float(p.streams));
    residual[i.y * p.dim + i.x] += update[i.x] * weight;
}
