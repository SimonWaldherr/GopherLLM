#include <metal_stdlib>
using namespace metal;

// With 2048 input features, a SIMDgroup can assign four adjacent lanes
// to each of the eight Q6_K blocks. Each lane reads contiguous byte groups
// and uses four-wide products for the corresponding input features.
kernel void qwen4_head_q6(const device uchar* weights [[buffer(0)]],
    const device float4* input [[buffer(1)]], device float* logits [[buffer(2)]],
    constant uint& rows [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + simd;
    if (row >= rows) return;
    uint blockIndex = lane / 4;
    uint quad = lane % 4;
    const device uchar* block = weights + ulong(row) * (8 * 210) + blockIndex * 210;
    const device float4* x = input + blockIndex * 64;
    float sum = 0.0f;
    #pragma unroll
    for (uint halfBlock = 0; halfBlock < 2; halfBlock++) {
        const device packed_uchar4* low = reinterpret_cast<const device packed_uchar4*>(block + halfBlock * 64);
        const device packed_uchar4* high = reinterpret_cast<const device packed_uchar4*>(block + 128 + halfBlock * 32);
        const device char* scales = reinterpret_cast<const device char*>(block + 192 + halfBlock * 8);
        const device float4* part = x + halfBlock * 32;
        #pragma unroll
        for (uint stripe = 0; stripe < 2; stripe++) {
            uint i = quad + stripe * 4;
            uint4 lo = uint4(uchar4(low[i]));
            uint4 lo2 = uint4(uchar4(low[i + 8]));
            uint4 hi = uint4(uchar4(high[i]));
            float4 a = float4((lo & 15u) | ((hi & 3u) << 4)) - 32.0f;
            float4 b = float4((lo2 & 15u) | ((hi & 12u) << 2)) - 32.0f;
            float4 c = float4((lo >> 4) | (hi & 48u)) - 32.0f;
            float4 d = float4((lo2 >> 4) | ((hi & 192u) >> 2)) - 32.0f;
            sum += float(scales[stripe]) * dot(a, part[i]);
            sum += float(scales[stripe + 2]) * dot(b, part[i + 8]);
            sum += float(scales[stripe + 4]) * dot(c, part[i + 16]);
            sum += float(scales[stripe + 6]) * dot(d, part[i + 24]);
        }
    }
    ushort bits = ushort(block[208]) | (ushort(block[209]) << 8);
    float value = simd_sum(sum * float(as_type<half>(bits)));
    if (lane == 0) logits[row] = value;
}
