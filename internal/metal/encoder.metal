#include <metal_stdlib>
#ifdef ENCODER_MATRIX_ATTENTION
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

struct EncoderNorm {
    uint dim, flags;
    float eps;
    uint eosOffset;
};

// The optional update and its bias are added before normalization. x and
// normalized use separate slabs, so the residual remains live.
kernel void encoder_norm(device float* x [[buffer(0)]], const device float* update [[buffer(1)]],
    const device float* update_bias [[buffer(2)]], const device float* weight [[buffer(3)]],
    const device float* bias [[buffer(4)]], device float* normalized [[buffer(5)]],
    constant EncoderNorm& p [[buffer(6)]], const device uint* positions [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    uint original = p.eosOffset == 0 ? row : positions[p.eosOffset + row];
    x += ulong(original) * p.dim;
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
struct EncoderRotary { uint dim, affine, sequence, queries, eosOffset, rows, kvRows; };

struct EncoderGather { uint dim, eosOffset; };

kernel void encoder_gather_eos(const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    const device uint* positions [[buffer(2)]], constant EncoderGather& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    uint row = positions[p.eosOffset + pos.y];
    output[ulong(pos.y)*p.dim + pos.x] = input[ulong(row)*p.dim + pos.x];
}

kernel void encoder_rotary(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
    device float* v [[buffer(2)]], const device float2* phase [[buffer(3)]],
    const device float* qb [[buffer(4)]], const device float* kb [[buffer(5)]],
    const device float* vb [[buffer(6)]], constant EncoderRotary& p [[buffer(7)]], const device uint* starts [[buffer(8)]],
#ifdef ENCODER_HEAD_MAJOR
    device float* rotatedK [[buffer(9)]], device float* rotatedV [[buffer(10)]],
#endif
    uint2 pos [[thread_position_in_grid]]) {
    bool temporal = p.affine != 0;
    uint head = pos.x / 64, j = pos.x % 64;
    ulong base = ulong(pos.y) * p.dim + head * 128;
    uint a = temporal ? j : 2*j, b = temporal ? j+64 : 2*j+1;
#ifdef ENCODER_HEAD_MAJOR
    ulong kvBase = (ulong(head)*p.kvRows + pos.y)*128;
#else
    device float* rotatedK = k;
    device float* rotatedV = v;
    ulong kvBase = base;
#endif
    if (pos.y >= p.rows) {
        // SIMD matrix loads still read a complete key/value tile at the end.
        // Attention masks these positions; keep their values finite too.
        rotatedK[kvBase+a] = rotatedK[kvBase+b] = rotatedV[kvBase+a] = rotatedV[kvBase+b] = 0.0f;
        return;
    }
    uint local = p.sequence == 0 ? pos.y - starts[pos.y] : pos.y % p.sequence;
    float2 cs = phase[ulong(local) * 64 + j];
    float2 kr(k[base+a], k[base+b]);
    if (temporal) {
        uint off = head * 128;
        kr += float2(kb[off+a], kb[off+b]);
        rotatedV[kvBase+a] = v[base+a] + vb[off+a];
        rotatedV[kvBase+b] = v[base+b] + vb[off+b];
    }
#ifdef ENCODER_HEAD_MAJOR
    else {
        rotatedV[kvBase+a] = v[base+a];
        rotatedV[kvBase+b] = v[base+b];
    }
#endif
    rotatedK[kvBase+a] = kr.x*cs.x - kr.y*cs.y;
    rotatedK[kvBase+b] = kr.x*cs.y + kr.y*cs.x;
    if (pos.y < p.queries) {
        float2 qr(q[base+a], q[base+b]);
        if (temporal) {
            uint off = head * 128;
            qr += float2(qb[off+a], qb[off+b]);
        }
        float2 queryPhase = cs;
        if (p.eosOffset != 0) {
            uint row = starts[p.eosOffset + pos.y];
            uint queryLocal = p.sequence == 0 ? row - starts[row] : row % p.sequence;
            queryPhase = phase[ulong(queryLocal)*64 + j];
        }
        q[base+a] = qr.x*queryPhase.x - qr.y*queryPhase.y;
        q[base+b] = qr.x*queryPhase.y + qr.y*queryPhase.x;
    }
}

struct EncoderAttention { uint dim, sequence, causal, eosOffset, queryOffset, kvRows; };

inline uint encoder_kv_stride(constant EncoderAttention& p) {
#ifdef ENCODER_HEAD_MAJOR
    return 128;
#else
    return p.dim;
#endif
}

inline ulong encoder_kv_offset(constant EncoderAttention& p, uint head, uint row) {
#ifdef ENCODER_HEAD_MAJOR
    return (ulong(head)*p.kvRows + row)*128;
#else
    return ulong(row)*p.dim + head*128;
#endif
}

kernel void encoder_attention(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]], device float* out [[buffer(3)]],
    constant EncoderAttention& p [[buffer(4)]], const device uint* starts [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    uint queryRow = p.queryOffset + group.x;
    uint row = p.eosOffset == 0 ? queryRow : starts[p.eosOffset + queryRow];
    uint first = p.sequence == 0 ? starts[row] : (row / p.sequence) * p.sequence;
    uint keys = p.causal != 0 ? (row - first) + 1 : p.sequence;
    uint parts = keys < 32 ? 1 : 4;
    uint begin = first + keys * simd / parts, end = first + keys * (simd + 1) / parts;
    ulong offset = group.y * 128 + lane * 4;
    float4 query = *reinterpret_cast<const device float4*>(q + ulong(queryRow)*p.dim + offset);
    uint kvStride = encoder_kv_stride(p);
    ulong kvOffset = encoder_kv_offset(p, group.y, 0) + lane*4;
    float m = -INFINITY, sum = 0;
    float4 total = 0;
    if (simd < parts) {
        for (uint j = begin; j < end; ++j) {
            float4 key = *reinterpret_cast<const device float4*>(k + ulong(j)*kvStride + kvOffset);
            float score = simd_sum(dot(query, key)) * 0.08838834765f;
            float next = max(m, score), a = fast::exp(m-next), b = fast::exp(score-next);
            float4 value = *reinterpret_cast<const device float4*>(v + ulong(j)*kvStride + kvOffset);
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
        *reinterpret_cast<device float4*>(out + ulong(queryRow)*p.dim + offset) = total/sum;
    }
}

#ifdef ENCODER_MATRIX_ATTENTION
constant bool causal_tile [[function_constant(0)]];

// Eight queries share a streaming tile of up to 32 keys and values. The
// unnormalized output and the softmax denominator use the same running max.
// The dispatcher guarantees complete eight-row groups within each sequence.
kernel void encoder_attention_tiled(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]], device float* out [[buffer(3)]],
    constant EncoderAttention& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    uint queryRow = group.x * 8, head = group.y * 128;
    uint first = (queryRow / p.sequence) * p.sequence;
    uint queryLocal = queryRow - first;
    uint keysInPrefix = causal_tile ? queryLocal + 8 : p.sequence;
    q += ulong(queryRow)*p.dim + head;
    uint kvStride = encoder_kv_stride(p);
    ulong kvOffset = encoder_kv_offset(p, group.y, first);
    k += kvOffset;
    v += kvOffset;
    out += ulong(queryRow)*p.dim + head;

    threadgroup float weights[8][32], partial[8][128];
    threadgroup float correction[8], denominator[8];
    float rowMax[2] = {-INFINITY, -INFINITY};
    float rowSum[2] = {0, 0};
    float acc[8] = {};
#ifdef ENCODER_QUERY_REGISTERS
    // Each SIMD group reuses the same 8×128 query block for every key tile.
    // Constant fragment indices allow the compiler to keep it in registers.
    simdgroup_float8x8 query_fragments[16];
    #pragma clang loop unroll(full)
    for (uint tile = 0; tile < 16; ++tile) {
        simdgroup_load(query_fragments[tile], q + tile*8, p.dim);
    }
#endif
    for (uint tile = 0; tile < keysInPrefix; tile += 32) {
        uint count = min(keysInPrefix - tile, 32u);
        if (simd * 8 < count) {
            simdgroup_float8x8 scores(0.0f);
            const device float* key = k + ulong(tile + simd*8)*kvStride;
#ifdef ENCODER_QUERY_REGISTERS
            #pragma clang loop unroll(full)
            for (uint tile = 0; tile < 16; ++tile) {
                simdgroup_float8x8 keys;
                simdgroup_load(keys, key + tile*8, kvStride, ulong2(0), true);
                simdgroup_multiply_accumulate(scores, query_fragments[tile], keys, scores);
            }
#else
            for (uint col = 0; col < 128; col += 8) {
                simdgroup_float8x8 queries, keys;
                simdgroup_load(queries, q+col, p.dim);
                simdgroup_load(keys, key+col, kvStride, ulong2(0), true);
                simdgroup_multiply_accumulate(scores, queries, keys, scores);
            }
#endif
            simdgroup_store(scores, &weights[0][simd*8], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < 2; ++i) {
            uint row = simd + 4*i;
            bool visible = lane < count && (!causal_tile || tile + lane <= queryLocal + row);
            float score = visible ? weights[row][lane] * 0.08838834765f : -INFINITY;
            float next = max(rowMax[i], simd_max(score));
            float scale = fast::exp(rowMax[i] - next);
            float prob = fast::exp(score - next);
            rowSum[i] = rowSum[i]*scale + simd_sum(prob);
            rowMax[i] = next;
            weights[row][lane] = prob;
            if (lane == 0) {
                correction[row] = scale;
                denominator[row] = rowSum[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c0(0.0f), c1(0.0f), c2(0.0f), c3(0.0f);
        for (uint col = 0; col < count; col += 8) {
            simdgroup_float8x8 probs, values;
            simdgroup_load(probs, &weights[0][col], 32);
            const device float* value = v + ulong(tile+col)*kvStride + simd*32;
            simdgroup_load(values, value, kvStride);
            simdgroup_multiply_accumulate(c0, probs, values, c0);
            simdgroup_load(values, value+8, kvStride);
            simdgroup_multiply_accumulate(c1, probs, values, c1);
            simdgroup_load(values, value+16, kvStride);
            simdgroup_multiply_accumulate(c2, probs, values, c2);
            simdgroup_load(values, value+24, kvStride);
            simdgroup_multiply_accumulate(c3, probs, values, c3);
        }
        simdgroup_store(c0, &partial[0][simd*32], 128);
        simdgroup_store(c1, &partial[0][simd*32+8], 128);
        simdgroup_store(c2, &partial[0][simd*32+16], 128);
        simdgroup_store(c3, &partial[0][simd*32+24], 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint row = 0; row < 8; ++row) {
            acc[row] = acc[row]*correction[row] + partial[row][tid];
        }
    }
    #pragma clang loop unroll(full)
    for (uint row = 0; row < 8; ++row) {
        out[ulong(row)*p.dim + tid] = acc[row] / denominator[row];
    }
}
#endif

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

struct EncoderResidual { uint dim, affine, eosOffset; };

kernel void encoder_residual(device float* x [[buffer(0)]], const device float* delta [[buffer(1)]],
    const device float* bias [[buffer(2)]], constant EncoderResidual& p [[buffer(3)]],
    const device uint* positions [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]]) {
    uint row = p.eosOffset == 0 ? pos.y : positions[p.eosOffset + pos.y];
    ulong i = ulong(pos.y) * p.dim + pos.x;
    x[ulong(row)*p.dim + pos.x] += delta[i] + (p.affine != 0 ? bias[pos.x] : 0.0f);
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
