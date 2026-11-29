#include <metal_stdlib>
using namespace metal;

kernel void inkling_graph_f32(const device float *weight [[buffer(0)]],
    const device float *x [[buffer(1)]], device float *out [[buffer(2)]],
    constant uint2 &shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + simd;
    if (row >= shape.x) return;
    const device float *weights = weight + ulong(row) * shape.y;
    float sum = 0.0f;
    for (uint i = lane; i < shape.y; i += 32) sum = fma(weights[i], x[i], sum);
    sum = simd_sum(sum);
    if (lane == 0) out[row] = sum;
}
