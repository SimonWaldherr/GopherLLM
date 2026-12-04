#include <metal_stdlib>
using namespace metal;

struct Qwen4PLEParams {
    uint dim, streams, tap_count, dilation, pos;
    float epsilon, inv_sqrt_dim;
};

static inline float qwen4_ple_sum(float value, threadgroup float* partial, uint lane, uint simd) {
    value = simd_sum(value);
    if (lane == 0) partial[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < 4 ? partial[lane] : 0.0f);
}

kernel void qwen4_ple_update(
    const device float* key [[buffer(0)]], const device float* value [[buffer(1)]],
    const device float* weights [[buffer(2)]], device float* residual [[buffer(3)]],
    device float* ring [[buffer(4)]], constant Qwen4PLEParams& p [[buffer(5)]],
    uint stream [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint wide = p.dim * p.streams;
    const uint offset = p.dim * stream;
    const device float* norm_key = weights + offset;
    const device float* norm_query = norm_key + wide;
    const device float* norm_conv = norm_query + wide;
    const device float* conv_weight = weights + 3 * wide;
    key += offset;
    residual += offset;

    threadgroup float2 partial_norms[4];
    threadgroup float partial_dot[4];
    threadgroup float partial_gated[4];
    float2 norms = 0.0f;
    for (uint i = tid; i < p.dim; i += 128) {
        float2 kq(key[i], residual[i]);
        norms += kq * kq;
    }
    norms = float2(simd_sum(norms.x), simd_sum(norms.y));
    if (lane == 0) partial_norms[simd] = norms;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    norms = lane < 4 ? partial_norms[lane] : float2(0.0f);
    const float2 inv_rms = rsqrt(float2(simd_sum(norms.x), simd_sum(norms.y)) / float(p.dim) + p.epsilon);

    float dot = 0.0f;
    for (uint i = tid; i < p.dim; i += 128) {
        const float k = (key[i] * inv_rms.x) * norm_key[i];
        const float q = (residual[i] * inv_rms.y) * norm_query[i];
        dot += k * q;
    }
    float score = qwen4_ple_sum(dot, partial_dot, lane, simd) * p.inv_sqrt_dim;
    if (score != 0.0f) score = copysign(sqrt(max(abs(score), 1e-6f)), score);
    const float gate = 1.0f / (1.0f + precise::exp(-score));

    float gated_squares = 0.0f;
    for (uint i = tid; i < p.dim; i += 128) {
        const float gated = value[i] * gate;
        gated_squares += gated * gated;
    }
    const float gated_norm = rsqrt(qwen4_ple_sum(gated_squares, partial_gated, lane, simd) / float(p.dim) + p.epsilon);

    const uint history = (p.tap_count - 1) * p.dilation;
    const uint newest = p.pos % history;
    for (uint i = tid; i < p.dim; i += 128) {
        const uint channel = offset + i;
        const device float* taps = conv_weight + channel * p.tap_count;
        const float gated = value[i] * gate;
        const float current = (gated * gated_norm) * norm_conv[i];
        float conv = 0.0f;
        for (uint tap = 0; tap + 1 < p.tap_count; tap++) {
            const uint delay = (p.tap_count - 1 - tap) * p.dilation;
            if (delay <= p.pos) {
                const uint slot = (newest + history - delay) % history;
                conv += taps[tap] * ring[slot * wide + channel];
            }
        }
        conv += taps[p.tap_count - 1] * current;
        residual[i] += gated + conv / (1.0f + precise::exp(-conv));
        // A channel reads its oldest tap before it overwrites that slot.
        ring[newest * wide + channel] = current;
    }
}
