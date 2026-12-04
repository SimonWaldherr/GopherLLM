#include <metal_stdlib>
using namespace metal;

struct Qwen4DeltaParams {
    uint heads, groups;
    float epsilon;
};

enum : uint { qwen4_delta_width = 128, qwen4_delta_simd = 32 };

static float qwen4_delta_sigmoid(float x) {
    float e = precise::exp(-abs(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

static float qwen4_delta_softplus(float x) {
    float e = precise::exp(-abs(x));
    // Keep small negative-input results when 1 + e rounds to 1.
    if (e < 0.0001f) return max(0.0f, x) + e * (1.0f - 0.5f * e);
    return max(0.0f, x) + precise::log(1.0f + e);
}

// Each group covers a complete Q, K, or V vector. Keep Q/K normalization
// with the convolution so the recurrent pass only reads normalized vectors.
kernel void gllm_qwen4_delta_conv(
    const device float *qkv [[buffer(0)]],
    const device float4 *taps [[buffer(1)]],
    device packed_float3 *history [[buffer(2)]],
    device float *convolved [[buffer(3)]],
    constant Qwen4DeltaParams &p [[buffer(4)]],
    uint vec [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint wave [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[4];
    uint channel = vec * qwen4_delta_width + tid;
    float3 prev = float3(history[channel]);
    float input = qkv[channel];
    float4 w = taps[channel];
    float x = w.x * prev.x + w.y * prev.y + w.z * prev.z + w.w * input;
    history[channel] = packed_float3(prev.y, prev.z, input);
    x *= qwen4_delta_sigmoid(x);

    if (vec < 2 * p.groups) {
        float squares = simd_sum(x * x);
        if (lane == 0) partial[wave] = squares;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = rsqrt(partial[0] + partial[1] + partial[2] + partial[3] + p.epsilon);
        if (vec < p.groups) scale *= 0.08838834765f; // 1/sqrt(128)
        x *= scale;
    }
    convolved[channel] = x;
}

// State is [value head][value channel][key channel]. Each SIMD group owns
// one complete row at a time, keeping that row in registers across recall,
// update and readout. Value heads share Q/K by head modulo key groups.
kernel void gllm_qwen4_delta_recurrent(
    const device float4 *convolved [[buffer(0)]],
    const device float *gate [[buffer(1)]],
    const device float *alpha [[buffer(2)]],
    const device float *beta [[buffer(3)]],
    const device float *a [[buffer(4)]],
    const device float *dt [[buffer(5)]],
    const device float *gamma [[buffer(6)]],
    device float4 *state [[buffer(7)]],
    device float *out [[buffer(8)]],
    constant Qwen4DeltaParams &p [[buffer(9)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint wave [[simdgroup_index_in_threadgroup]]) {
    uint group = head % p.groups;
    float4 q = convolved[group * qwen4_delta_simd + lane];
    float4 k = convolved[(group + p.groups) * qwen4_delta_simd + lane];
    const device float *v = reinterpret_cast<const device float *>(convolved)
        + (2 * p.groups + head) * qwen4_delta_width;
    float decay = precise::exp(qwen4_delta_softplus(alpha[head] + dt[head]) * a[head]);
    float rate = qwen4_delta_sigmoid(beta[head]);
    threadgroup float readout[qwen4_delta_width];
    threadgroup float partial[4];
    for (uint row = wave; row < qwen4_delta_width; row += 4) {
        uint index = (head * qwen4_delta_width + row) * qwen4_delta_simd + lane;
        float4 s = state[index] * decay;
        float recall = simd_sum(dot(s, k));
        float delta = rate * (v[row] - recall);
        s = fma(float4(delta), k, s);
        state[index] = s;
        float y = simd_sum(dot(s, q));
        if (lane == 0) readout[row] = y;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = readout[tid];
    float squares = simd_sum(y * y);
    if (lane == 0) partial[wave] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (partial[0] + partial[1] + partial[2] + partial[3]) / qwen4_delta_width;
    uint channel = head * qwen4_delta_width + tid;
    out[channel] = y * (gamma[tid] * rsqrt(mean + p.epsilon)) * qwen4_delta_sigmoid(gate[channel]);
}
