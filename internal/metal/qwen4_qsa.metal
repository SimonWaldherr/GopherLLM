#include <metal_stdlib>
using namespace metal;

struct Qwen4Attention {
    uint heads, kvHeads, width, positions;
    uint ropePairs;
    float epsilon, scale;
};

// The query and its sigmoid gate occupy adjacent rows for each head. Only
// the query is normalized and rotated. Store a complete key/value row once.
kernel void qwen4_prepare_attention(device float *queries [[buffer(0)]],
        const device float *keys [[buffer(1)]], const device float *values [[buffer(2)]],
        device float *cache [[buffer(3)]], const device float *norm [[buffer(4)]],
        const device float2 *rope [[buffer(5)]], constant Qwen4Attention &p [[buffer(6)]],
        uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const bool key = head >= p.heads;
    const uint h = key ? head - p.heads : head;
    device float *row = queries + h * 2 * p.width;
    const device float *x = key ? keys + h * p.width : row;
    const device float *w = norm + (key ? p.width : 0);
    const uint kvWidth = p.kvHeads * p.width;
    device float *destination = key ? cache + (p.positions - 1) * 2 * kvWidth + h * p.width : row;

    float sum = 0;
    for (uint j = lane; j < p.width; j += 32) {
        sum += x[j] * x[j];
    }
    const float inv = rsqrt(simd_sum(sum) / float(p.width) + p.epsilon);
    for (uint pair = lane; pair < p.width / 2; pair += 32) {
        const bool rotate = pair < p.ropePairs;
        const uint first = rotate ? pair : 2 * pair;
        const uint second = rotate ? pair + p.ropePairs : first + 1;
        float2 v = float2(x[first] * inv * w[first], x[second] * inv * w[second]);
        if (rotate) {
            const float2 angle = rope[pair]; // cosine, sine
            v = float2(v.x * angle.x - v.y * angle.y, v.x * angle.y + v.y * angle.x);
        }
        destination[first] = v.x;
        destination[second] = v.y;
        if (key) {
            destination[kvWidth + first] = values[h * p.width + first];
            destination[kvWidth + second] = values[h * p.width + second];
        }
    }
}

kernel void qwen4_attention_scores(const device float4 *queries [[buffer(0)]],
        const device float4 *cache [[buffer(1)]], device float *scores [[buffer(2)]],
        constant Qwen4Attention &p [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint head = group.y;
    const uint kvHead = head / (p.heads / p.kvHeads);
    const uint width = p.width / 4;
    const uint kvWidth = p.kvHeads * width;
    const device float4 *q = queries + 2 * head * width;
    const uint end = min(p.positions, (group.x + 1) * 16);
    for (uint position = group.x * 16 + simd; position < end; position += 4) {
        const device float4 *k = cache + 2 * position * kvWidth + kvHead * width;
        float dotProduct = 0;
        for (uint d = lane; d < width; d += 32) {
            dotProduct += dot(q[d], k[d]);
        }
        const float total = simd_sum(dotProduct) * p.scale;
        if (lane == 0) {
            scores[head * p.positions + position] = total;
        }
    }
}

kernel void qwen4_attention_values(const device float *queries [[buffer(0)]],
        const device float *cache [[buffer(1)]], const device float *scores [[buffer(2)]],
        device float *output [[buffer(3)]], constant Qwen4Attention &p [[buffer(4)]],
        threadgroup float *probabilities [[threadgroup(0)]], uint head [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint groupSize = 128;
    constexpr uint simdGroups = groupSize / 32;
    threadgroup float reductions[simdGroups];
    const device float *row = scores + head * p.positions;
    float maximum = -INFINITY;
    for (uint i = tid; i < p.positions; i += groupSize) {
        maximum = max(maximum, row[i]);
    }
    maximum = simd_max(maximum);
    if (lane == 0) {
        reductions[simd] = maximum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = -INFINITY;
    for (uint i = 0; i < simdGroups; ++i) {
        maximum = max(maximum, reductions[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = tid; i < p.positions; i += groupSize) {
        const float w = exp(row[i] - maximum);
        probabilities[i] = w;
        sum += w;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        reductions[simd] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (uint i = 0; i < simdGroups; ++i) {
        sum += reductions[i];
    }

    const uint kvWidth = p.kvHeads * p.width;
    const uint kvHead = head / (p.heads / p.kvHeads);
    const device float *v = cache + kvWidth + kvHead * p.width;
    const device float *gate = queries + (2 * head + 1) * p.width;
    for (uint d = tid; d < p.width; d += groupSize) {
        float result = 0;
        for (uint i = 0; i < p.positions; ++i) {
            result += v[2 * i * kvWidth + d] * probabilities[i];
        }
        output[head * p.width + d] = (result / sum) / (1.0f + exp(-gate[d]));
    }
}
