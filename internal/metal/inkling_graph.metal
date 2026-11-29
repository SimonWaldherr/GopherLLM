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

kernel void inkling_graph_f32_batch(const device float *weight [[buffer(0)]],
    const device float *x [[buffer(1)]], device float *out [[buffer(2)]],
    constant uint3 &shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + simd;
    if (row >= shape.x) return;
    const device float *weights = weight + ulong(row) * shape.y;
    uint first = group.y * 4;
    uint count = shape.z - first;
    x += ulong(first) * shape.y;
    out += ulong(first) * shape.x;
    float4 sum = 0.0f;
    for (uint i = lane; i < shape.y; i += 32) {
        float4 activation = float4(x[i], count > 1 ? x[i + shape.y] : 0.0f, count > 2 ? x[i + 2 * shape.y] : 0.0f,
            count > 3 ? x[i + 3 * shape.y] : 0.0f);
        sum = fma(float4(weights[i]), activation, sum);
    }
    sum = float4(simd_sum(sum.x), simd_sum(sum.y), simd_sum(sum.z), simd_sum(sum.w));
    if (lane == 0) {
        out[row] = sum.x;
        if (count > 1) out[shape.x + row] = sum.y;
        if (count > 2) out[2 * shape.x + row] = sum.z;
        if (count > 3) out[3 * shape.x + row] = sum.w;
    }
}

// Four lanes decode one Q8_0 block and reuse the vectors for up to four
// prompt positions. Packed loads also handle the unaligned 34-byte stride.
kernel void inkling_graph_q8_batch(const device uchar *weight [[buffer(0)]],
    const device float4 *x [[buffer(1)]], device float *out [[buffer(2)]],
    constant uint4 &shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + simd;
    if (row >= shape.x) return;
    const device uchar *weights = weight + ulong(row) * shape.w;
    uint first = group.y * 4, count = min(4u, shape.z - first), quarter = lane & 3u;
    x += ulong(first) * (shape.y / 4);
    float4 sum = 0.0f;
    for (uint b = lane / 4; b < shape.y / 32; b += 8) {
        const device uchar *block = weights + b * 34;
        float scale = float(as_type<half>(ushort(ushort(block[0]) | (ushort(block[1]) << 8))));
        const device packed_char4 *codes = reinterpret_cast<const device packed_char4*>(block + 2);
        float4 lo = float4(codes[quarter]), hi = float4(codes[quarter + 4]);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 4; ++t) {
            if (t < count) {
                uint i = t * (shape.y / 4) + b * 8 + quarter;
                sum[t] += scale * (dot(lo, x[i]) + dot(hi, x[i + 4]));
            }
        }
    }
    sum = float4(simd_sum(sum.x), simd_sum(sum.y), simd_sum(sum.z), simd_sum(sum.w));
    if (lane == 0) {
        for (uint t = 0; t < count; ++t) out[ulong(first + t) * shape.x + row] = sum[t];
    }
}
