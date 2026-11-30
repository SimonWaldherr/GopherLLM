#include <metal_stdlib>
using namespace metal;

struct EncoderNorm {
    uint dim, flags;
    float eps;
};

// The optional update and its bias are added before normalization. x and
// normalized use separate slabs, so the residual remains live.
kernel void encoder_norm(device float* x [[buffer(0)]], const device float* update [[buffer(1)]],
    const device float* update_bias [[buffer(2)]], const device float* weight [[buffer(3)]],
    const device float* bias [[buffer(4)]], device float* normalized [[buffer(5)]],
    constant EncoderNorm& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    x += ulong(row) * p.dim;
    update += ulong(row) * p.dim;
    bool add = (p.flags & 1) != 0, affine = (p.flags & 2) != 0;
    float sum = 0, squares = 0;
    for (uint j = tid; j < p.dim; j += 128) {
        float v = x[j];
        if (add) {
            v += update[j] + ((p.flags & 4) != 0 ? update_bias[j] : 0.0f);
            x[j] = v;
        }
        if (affine) sum += v;
        squares += v * v;
    }
    threadgroup float2 partials[4];
    float2 totals(simd_sum(sum), simd_sum(squares));
    if (lane == 0) partials[simd] = totals;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    totals = (partials[0] + partials[1]) + (partials[2] + partials[3]);
    float mean = affine ? totals.x / float(p.dim) : 0.0f;
    float scale = rsqrt(max(0.0f, totals.y / float(p.dim) - mean * mean) + p.eps);
    normalized += ulong(row) * p.dim;
    for (uint j = tid; j < p.dim; j += 128) {
        normalized[j] = (x[j] - mean) * scale * weight[j] + (affine ? bias[j] : 0.0f);
    }
}

struct EncoderShape { uint dim, flags; };
struct EncoderRotary { uint dim, flags, sequence; };

kernel void encoder_rotary(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
    device float* v [[buffer(2)]], const device float2* phase [[buffer(3)]],
    const device float* qb [[buffer(4)]], const device float* kb [[buffer(5)]],
    const device float* vb [[buffer(6)]], constant EncoderRotary& p [[buffer(7)]], const device uint* starts [[buffer(8)]],
    uint2 pos [[thread_position_in_grid]]) {
    bool temporal = p.flags != 0;
    uint head = pos.x / 64, j = pos.x % 64;
    ulong base = ulong(pos.y) * p.dim + head * 128;
    uint a = temporal ? j : 2*j, b = temporal ? j+64 : 2*j+1;
    uint local = p.sequence == 0 ? pos.y - starts[pos.y] : pos.y % p.sequence;
    float2 cs = phase[ulong(local) * 64 + j];
    float2 qr(q[base+a], q[base+b]), kr(k[base+a], k[base+b]);
    if (temporal) {
        uint off = head * 128;
        qr += float2(qb[off+a], qb[off+b]);
        kr += float2(kb[off+a], kb[off+b]);
        v[base+a] += vb[off+a];
        v[base+b] += vb[off+b];
    }
    q[base+a] = qr.x*cs.x - qr.y*cs.y;
    q[base+b] = qr.x*cs.y + qr.y*cs.x;
    k[base+a] = kr.x*cs.x - kr.y*cs.y;
    k[base+b] = kr.x*cs.y + kr.y*cs.x;
}

struct EncoderAttention { uint dim, sequence, causal; };

kernel void encoder_attention(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]], device float* out [[buffer(3)]],
    constant EncoderAttention& p [[buffer(4)]], const device uint* starts [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    uint first = p.sequence == 0 ? starts[group.x] : (group.x / p.sequence) * p.sequence;
    uint keys = p.causal != 0 ? (group.x - first) + 1 : p.sequence;
    uint parts = keys < 32 ? 1 : 4;
    uint begin = first + keys * simd / parts, end = first + keys * (simd + 1) / parts;
    ulong offset = group.y * 128 + lane * 4;
    float4 query = *reinterpret_cast<const device float4*>(q + ulong(group.x)*p.dim + offset);
    float m = -INFINITY, sum = 0;
    float4 total = 0;
    if (simd < parts) {
        for (uint j = begin; j < end; ++j) {
            float4 key = *reinterpret_cast<const device float4*>(k + ulong(j)*p.dim + offset);
            float score = simd_sum(dot(query, key)) * 0.08838834765f;
            float next = max(m, score), a = fast::exp(m-next), b = fast::exp(score-next);
            float4 value = *reinterpret_cast<const device float4*>(v + ulong(j)*p.dim + offset);
            total = total*a + value*b;
            sum = sum*a + b;
            m = next;
        }
    }
    threadgroup float2 stats[4];
    threadgroup float4 values[4][32];
    if (lane == 0) stats[simd] = float2(m, sum);
    values[simd][lane] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        m = max(max(stats[0].x, stats[1].x), max(stats[2].x, stats[3].x));
        total = 0;
        sum = 0;
        for (uint j = 0; j < parts; ++j) {
            float factor = fast::exp(stats[j].x - m);
            sum += stats[j].y * factor;
            total += values[j][lane] * factor;
        }
        *reinterpret_cast<device float4*>(out + ulong(group.x)*p.dim + offset) = total/sum;
    }
}

// Compute GELU with the erf form. The polynomial approximates erfc for
// nonnegative arguments with maximum absolute error below 2e-7.
inline float encoder_gelu(float x) {
    float z = abs(x) * 0.70710678118f;
    float t = 1.0f / (1.0f + 0.3275911f*z);
    float tail = ((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t*fast::exp(-z*z);
    return 0.5f * x * (x < 0 ? tail : 2.0f-tail);
}

kernel void encoder_activate(device float* hidden [[buffer(0)]], const device float* up [[buffer(1)]],
    const device float* bias [[buffer(2)]], constant EncoderShape& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    ulong i = ulong(pos.y) * p.dim + pos.x;
    float x = hidden[i];
    hidden[i] = p.flags != 0 ? encoder_gelu(x + bias[pos.x]) : (x / (1.0f + fast::exp(-x))) * up[i];
}

kernel void encoder_residual(device float* x [[buffer(0)]], const device float* delta [[buffer(1)]],
    const device float* bias [[buffer(2)]], constant EncoderShape& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    ulong i = ulong(pos.y) * p.dim + pos.x;
    x[i] += delta[i] + (p.flags != 0 ? bias[pos.x] : 0.0f);
}

kernel void encoder_bf16_vector(const device ushort* weights [[buffer(0)]], const device float* x [[buffer(1)]],
    device float* out [[buffer(2)]], constant EncoderShape& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row = group.x*4+simd;
    if (row >= p.flags) return;
    const device ushort* w = weights + ulong(row)*p.dim;
    x += ulong(group.y)*p.dim;
    float sum = 0;
    for (uint col = lane*4; col < p.dim; col += 128) {
        ushort4 codes = *reinterpret_cast<const device packed_ushort4*>(w+col);
        float4 values = as_type<float4>(uint4(codes)<<16);
        sum += dot(values, *reinterpret_cast<const device float4*>(x+col));
    }
    sum = simd_sum(sum);
    if (lane == 0) out[ulong(group.y)*p.flags+row] = sum;
}
