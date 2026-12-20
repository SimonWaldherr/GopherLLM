#include <metal_stdlib>
using namespace metal;

inline float nemo_relu_squared(float x) {
    float v = 16.0f*precise::tanh(max(x,0.0f)/16.0f);
    return v*v;
}

kernel void nemo_activation(device float *hidden [[buffer(0)]], uint row [[thread_position_in_grid]]) {
    hidden[row] = nemo_relu_squared(hidden[row]);
}

// A single threadgroup reduces the ten expert rows and applies RMSNorm.
// Three channels per thread cover the entire 768-wide latent vector.
kernel void nemo_reduce(const device float *rows [[buffer(0)]],
                        device float *out [[buffer(1)]],
                        constant float *norm [[buffer(2)]],
                        constant float *mix [[buffer(3)]],
                        constant float &eps [[buffer(4)]],
                        uint i [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    float3 x = 0;
    for (uint j=0; j<10; j++) {
        const device float *p = rows + j*768 + i;
        x = fma(float3(p[0],p[256],p[512]), mix[j], x);
    }
    threadgroup float partial[8];
    float sum = simd_sum(dot(x,x));
    if (lane==0) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane<8 ? partial[lane] : 0.0f);
    x *= precise::rsqrt(sum/768.0f + eps);
    out[i] = x.x*norm[i];
    out[i+256] = x.y*norm[i+256];
    out[i+512] = x.z*norm[i+512];
}

// A lane owns eight consecutive values, so one SIMD group consumes a
// complete IQ block. The lookup tables are shared with the CPU decoder.
struct NemoIQ {
    uint cols, rows, type, blockBytes;
};

kernel void nemo_iq(const device uchar *planes [[buffer(0)]],
                    const device float4 *input [[buffer(1)]],
                    device float *output [[buffer(2)]],
                    const device uchar *grid [[buffer(3)]],
                    constant NemoIQ &p [[buffer(4)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint simd [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row = group*4 + simd;
    uint blocks = p.cols/256;
    bool up = p.cols == 768;
    uint inputOffset = up ? 0 : (row/p.rows)*(p.cols/4);
    uint section = lane/4, local = lane%4;
    float sum = 0;
    for (uint b=0; b<blocks; ++b) {
        const device uchar *block = planes + (row*blocks+b)*p.blockBytes;
        float d = float(*(const device half *)block);
        float4 lo, hi;
        if (p.type == 19) { // IQ1_S
            ushort h = ((const device ushort *)(block+34))[section];
            uint index = block[2+lane] | (((h>>(local*3))&7u)<<8);
            uint code = ((const device ushort *)grid)[index];
            float offset = (h&0x8000) ? -1.125f : -0.875f;
            lo = float4((uint4(code)>>uint4(0,2,4,6))&3u) + offset;
            hi = float4((uint4(code)>>uint4(8,10,12,14))&3u) + offset;
            d *= float(2*((h>>12)&7)+1);
        } else {
            uint index, signs, scale;
            if (p.type == 16) { // IQ2_XXS
                const device uchar *part = block+2+8*section;
                uint bits = as_type<uint>(*((const device packed_uchar4 *)(part+4)));
                index = part[local];
                signs = (bits>>(local*7))&127;
                scale = bits>>28;
            } else if (p.type == 17) { // IQ2_XS
                ushort word = ((const device ushort *)(block+2))[lane];
                index = word&511;
                signs = word>>9;
                scale = (block[66+section]>>(4*(local/2)))&15;
            } else { // IQ2_S
                index = block[2+lane] | (((block[66+section]>>(2*local))&3u)<<8);
                signs = block[34+lane];
                scale = (block[74+section]>>(4*(local/2)))&15;
            }
            if (p.type != 22) signs |= (popcount(signs)&1)<<7;
            const device uchar4 *values = (const device uchar4 *)grid + 2*index;
            lo = float4(values[0])*select(float4(1),float4(-1),(uint4(signs)&uint4(1,2,4,8))!=0);
            hi = float4(values[1])*select(float4(1),float4(-1),(uint4(signs)&uint4(16,32,64,128))!=0);
            d *= (0.5f+float(scale))*0.25f;
        }
        uint i = inputOffset + b*64 + lane*2;
        sum += d*(dot(lo,input[i])+dot(hi,input[i+1]));
    }
    sum = simd_sum(sum);
    if (lane==0) {
        output[row] = up ? nemo_relu_squared(sum) : sum;
    }
}
