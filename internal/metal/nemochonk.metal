#include <metal_stdlib>
using namespace metal;

// One SIMD group per row. Each lane handles eight values per block.
kernel void nemo_iq4_xs(const device uchar *weights [[buffer(0)]],
                        const device float4 *input [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant uint2 &shape [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint cols = shape.x, row = group.x * 4 + simd;
    input += group.y * (cols / 4);
    out += group.y * shape.y;
    const device uchar *p = weights + row * (cols / 256 * 136);
    uint quarter = lane & 3u;
    float sum = 0;
    for (uint tile = lane / 4; tile < cols / 32; tile += 8) {
        uint i = tile * 8 + quarter;
        sum += iq4_xs_tile_dot(p, tile, quarter, input[i], input[i+4]);
    }
    sum = simd_sum(sum);
    if (lane == 0) out[row] = sum;
}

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
                        uint i [[thread_index_in_threadgroup]],
                        uint token [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    float3 x = 0;
    for (uint j=0; j<10; j++) {
        const device float *p = rows + (token*10+j)*768 + i;
        x = fma(float3(p[0],p[256],p[512]), mix[token*10+j], x);
    }
    threadgroup float partial[8];
    float sum = simd_sum(dot(x,x));
    if (lane==0) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane<8 ? partial[lane] : 0.0f);
    x *= precise::rsqrt(sum/768.0f + eps);
    out += token*768;
    out[i] = x.x*norm[i];
    out[i+256] = x.y*norm[i+256];
    out[i+512] = x.z*norm[i+512];
}

// A lane owns eight consecutive values, so one SIMD group consumes a
// complete IQ block. The lookup tables are shared with the CPU decoder.
constant uint nemo_type [[function_constant(0)]];
constant bool nemo_up [[function_constant(1)]];

kernel void nemo_iq(const device uchar *planes [[buffer(0)]],
                    const device float4 *input [[buffer(1)]],
                    device float *output [[buffer(2)]],
                    const device uchar *grid [[buffer(3)]],
                    constant ushort2 *routes [[buffer(4)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint simd [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint blockBytes = nemo_type == 16 ? 66 : nemo_type == 17 ? 74 : nemo_type == 19 ? 50 : 82;
    uint blocks = nemo_up ? 3 : 16, rows = nemo_up ? 4096 : 768;
    ushort2 route = routes[group.y];
    uint channel = group.x*4 + simd;
    uint row = route.y*rows + channel;
    uint weightRow = route.x*rows + channel;
    uint inputOffset = (nemo_up ? route.y/10u : uint(route.y))*blocks*64;
    uint section = lane/4, local = lane%4;
    float sum = 0;
    for (uint b=0; b<blocks; ++b) {
        const device uchar *block = planes + (weightRow*blocks+b)*blockBytes;
        float d = float(*(const device half *)block);
        float4 lo, hi;
        if (nemo_type == 19) { // IQ1_S
            ushort h = ((const device ushort *)(block+34))[section];
            uint index = block[2+lane] | (((h>>(local*3))&7u)<<8);
            uint code = ((const device ushort *)grid)[index];
            float offset = (h&0x8000) ? -1.125f : -0.875f;
            lo = float4((uint4(code)>>uint4(0,2,4,6))&3u) + offset;
            hi = float4((uint4(code)>>uint4(8,10,12,14))&3u) + offset;
            d *= float(2*((h>>12)&7)+1);
        } else {
            uint index, signs, scale;
            if (nemo_type == 16) { // IQ2_XXS
                const device uchar *part = block+2+8*section;
                uint bits = as_type<uint>(*((const device packed_uchar4 *)(part+4)));
                index = part[local];
                signs = (bits>>(local*7))&127;
                scale = bits>>28;
            } else if (nemo_type == 17) { // IQ2_XS
                ushort word = ((const device ushort *)(block+2))[lane];
                index = word&511;
                signs = word>>9;
                scale = (block[66+section]>>(4*(local/2)))&15;
            } else { // IQ2_S
                index = block[2+lane] | (((block[66+section]>>(2*local))&3u)<<8);
                signs = block[34+lane];
                scale = (block[74+section]>>(4*(local/2)))&15;
            }
            if (nemo_type != 22) signs |= (popcount(signs)&1)<<7;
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
        output[row] = nemo_up ? nemo_relu_squared(sum) : sum;
    }
}

// One SIMD group owns a 128-channel stripe for the entire prompt chunk.
// Raw projections are consumed in time order. History stores the last
// three raw values, even when the chunk ends partway through the filter.
struct NemoDeltaParams {
    uint count;
    float eps, minDecay;
};
kernel void nemo_conv(device float4 *q [[buffer(0)]],
                      device float4 *k [[buffer(1)]],
                      device float4 *v [[buffer(2)]],
                      const device packed_float3 *history [[buffer(3)]],
                      device packed_float3 *nextHistory [[buffer(6)]],
                      const device float4 *filter [[buffer(4)]],
                      constant NemoDeltaParams &p [[buffer(5)]],
                      uint stripe [[simdgroup_index_in_threadgroup]],
                      uint group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint i = (4*group + stripe)*32 + lane;
    uint base = i*4;
    float3 h0 = history[base], h1 = history[base+1];
    float3 h2 = history[base+2], h3 = history[base+3];
    float4 f0 = filter[base], f1 = filter[base+1];
    float4 f2 = filter[base+2], f3 = filter[base+3];
    bool query = i < 768, key = i < 3072;
    device float4 *data = query ? q+i : key ? k+(i-768) : v+(i-3072);
    uint stride = query ? 768 : key ? 2304 : 1152;
    for (uint t=0; t<p.count; t++) {
        float4 x = data[t*stride];
        float4 y(dot(float4(h0,x.x),f0), dot(float4(h1,x.y),f1),
                 dot(float4(h2,x.z),f2), dot(float4(h3,x.w),f3));
        h0 = float3(h0.yz,x.x); h1 = float3(h1.yz,x.y);
        h2 = float3(h2.yz,x.z); h3 = float3(h3.yz,x.w);
        y /= 1.0f + precise::exp(-y);
        if (key) y *= precise::rsqrt(simd_sum(dot(y,y)) + 1e-6f);
        data[t*stride] = y;
    }
    nextHistory[base] = packed_float3(h0); nextHistory[base+1] = packed_float3(h1);
    nextHistory[base+2] = packed_float3(h2); nextHistory[base+3] = packed_float3(h3);
}

// A SIMD group holds one state row in registers across all positions.
// Apply one decay and three ordered rank-one updates before the query.
kernel void nemo_delta(const device float4 *q [[buffer(0)]],
                       const device float4 *k [[buffer(1)]],
                       const device float *v [[buffer(2)]],
                       const device float *gate [[buffer(3)]],
                       const device float *alpha [[buffer(4)]],
                       const device float *beta [[buffer(5)]],
                       const device float4 *state [[buffer(6)]],
                       device float4 *nextState [[buffer(11)]],
                       device float *out [[buffer(7)]],
                       constant float *a [[buffer(8)]],
                       constant float *dt [[buffer(9)]],
                       constant NemoDeltaParams &p [[buffer(10)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row = group*4+simd, head = row/64;
    float4 s = state[row*32+lane];
    for (uint t=0; t<p.count; t++) {
        uint h = t*24+head;
        float z = alpha[h]+dt[head];
        float e = precise::exp(-abs(z));
        float decay = a[head]*(max(z,0.0f)+(e<0.0003f ? e : precise::log(1.0f+e)));
        if (p.minDecay<0) decay = clamp(decay,p.minDecay,0.0f);
        s *= precise::exp(decay);
        for (uint j=0; j<3; j++) {
            uint step = t*72+j*24+head;
            float4 key = k[step*32+lane];
            float residual = v[step*64+row%64]-simd_sum(dot(s,key));
            s = fma(key, residual/(1.0f+precise::exp(-beta[step])), s);
        }
        float y = simd_sum(dot(s,q[h*32+lane]));
        if (lane==0) {
            uint i = t*1536+row;
            float g = gate[i];
            out[i] = y * 0.08838834764831845f * (g/(1.0f+precise::exp(-g)));
        }
    }
    nextState[row*32+lane] = s;
}

kernel void nemo_head_norm(device float2 *x [[buffer(0)]],
                           const device float2 *weight [[buffer(1)]],
                           constant NemoDeltaParams &p [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    float2 y = x[i];
    float scale = precise::rsqrt(simd_sum(dot(y,y))/64.0f+p.eps);
    x[i] = (y*scale)*weight[i%768];
}

// Bridge the attention output and shared FFN for each token.
// One threadgroup covers all 3072 channels, including the RMS reduction.
struct NemoLink {
    float mix[9], write[3], read[3], eps;
};

kernel void nemo_ffn_input(device float4 *streams [[buffer(0)]],
                           const device float4 *update [[buffer(1)]],
                           device float4 *out [[buffer(2)]],
                           constant NemoLink &p [[buffer(3)]],
                           uint token [[threadgroup_position_in_grid]],
                           uint count [[threadgroups_per_grid]],
                           uint i [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
    uint stride = count*768;
    float sum = 0;
    float4 values[3];
    for (uint j=0; j<3; j++) {
        uint k = token*768+j*256+i;
        float4 x = streams[k], y = streams[stride+k], z = streams[2*stride+k], u = update[k];
        float4 a = p.mix[0]*x + p.mix[1]*y + p.mix[2]*z + p.write[0]*u;
        float4 b = p.mix[3]*x + p.mix[4]*y + p.mix[5]*z + p.write[1]*u;
        float4 c = p.mix[6]*x + p.mix[7]*y + p.mix[8]*z + p.write[2]*u;
        streams[k] = a;
        streams[stride+k] = b;
        streams[2*stride+k] = c;
        values[j] = p.read[0]*a + p.read[1]*b + p.read[2]*c;
        sum += dot(values[j],values[j]);
    }
    threadgroup float partial[8];
    sum = simd_sum(sum);
    if (lane==0) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane<8 ? partial[lane] : 0.0f);
    float scale = precise::rsqrt(sum/3072.0f + p.eps);
    for (uint j=0; j<3; j++) {
        uint k = token*768+j*256+i;
        out[k] = (values[j]*scale)*streams[3*stride+j*256+i];
    }
}
