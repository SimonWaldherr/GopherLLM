#include <metal_stdlib>
using namespace metal;

struct InklingGraphRMSParams {
    uint width;
    uint has_weights;
    float epsilon;
};

static inline float inkling_graph_rms_scale(const device float* x, uint width, float epsilon,
    uint tid, uint simd, uint lane, threadgroup float* partial, threadgroup float& scale) {
    float squares = 0.0f;
    for (uint i = tid; i < width; i += 128) {
        squares += x[i] * x[i];
    }
    squares = simd_sum(squares);
    if (lane == 0) partial[simd] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        scale = rsqrt(sum / float(width) + epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scale;
}

// One group of four SIMD groups computes the norm before any lane writes
// output. The input and output may share the same buffer range.
kernel void inkling_graph_rms(
    const device float* x [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant InklingGraphRMSParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    threadgroup float scale_storage;
    x += ulong(row) * p.width;
    out += ulong(row) * p.width;
    float scale = inkling_graph_rms_scale(x, p.width, p.epsilon, tid, simd, lane, partial, scale_storage);

    if (p.has_weights != 0) {
        for (uint i = tid; i < p.width; i += 128) out[i] = x[i] * scale * weights[i];
    } else {
        for (uint i = tid; i < p.width; i += 128) out[i] = x[i] * scale;
    }
}

// Preserve the separate RMS reductions while writing both halves of each
// normalized control input into one contiguous down-projection row.
kernel void inkling_graph_control_pair(
    const device float* x [[buffer(0)]],
    const device float* message [[buffer(1)]],
    device float* pair [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const device float* v = (group.x == 0 ? x : message) + ulong(group.y) * dim;
    pair += (ulong(group.y) * 2 + group.x) * dim;
    threadgroup float partial[4];
    threadgroup float scale_storage;
    float scale = inkling_graph_rms_scale(v, dim, 1e-6f, tid, simd, lane, partial, scale_storage);
    for (uint i = tid; i < dim; i += 128) pair[i] = v[i] * scale;
}

struct InklingGraphMixParams {
    uint dim;
    uint count;
    uint normalize_current;
};

// Stored blocks are normalized when published. The prior loop row is also
// normalized once for reuse. Normalize a live residual within this dispatch.
kernel void inkling_graph_mix(
    const device float* blocks [[buffer(0)]],
    const device float* current [[buffer(1)]],
    const device float* query [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant InklingGraphMixParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    threadgroup float scale_storage;
    float scale = p.normalize_current
        ? inkling_graph_rms_scale(current, p.dim, 1e-6f, tid, simd, lane, partial, scale_storage)
        : 1.0f;
    if (p.count == 0) {
        for (uint i = tid; i < p.dim; i += 128) out[i] = current[i] * scale;
        return;
    }

    // The graph validates at most 512 layer visits. Each visit can add at
    // most one residual block, plus the separate current row here.
    threadgroup float scores[513];
    for (uint row = simd; row <= p.count; row += 4) {
        const device float* v = row == p.count ? current : blocks + (p.count - 1 - row) * p.dim;
        float dot = 0.0f;
        float row_scale = row == p.count ? scale : 1.0f;
        for (uint i = lane; i < p.dim; i += 32) dot += (v[i] * row_scale) * query[i];
        dot = simd_sum(dot);
        if (lane == 0) scores[row] = dot * rsqrt(float(p.dim));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float peak = scores[p.count];
        for (uint row = 0; row < p.count; ++row) peak = max(peak, scores[row]);
        float total = 0.0f;
        for (uint row = 0; row <= p.count; ++row) {
            scores[row] = exp(scores[row] - peak);
            total += scores[row];
        }
        float inv_total = 1.0f / total;
        for (uint row = 0; row <= p.count; ++row) scores[row] *= inv_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.dim; i += 128) {
        float value = 0.0f;
        for (uint row = 0; row < p.count; ++row) {
            value += scores[row] * blocks[(p.count - 1 - row) * p.dim + i];
        }
        out[i] = value + scores[p.count] * (current[i] * scale);
    }
}

struct InklingGraphControlParams {
    uint dim;
    uint rank;
};

// The down projection is shared by gain and forget. One SIMD group computes
// both of their rows and applies the two control terms in place.
kernel void inkling_graph_control_update(
    device float* x [[buffer(0)]],
    const device float* message [[buffer(1)]],
    const device float* latent [[buffer(2)]],
    const device float* gain [[buffer(3)]],
    const device float* forget [[buffer(4)]],
    constant InklingGraphControlParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / 32;
    if (row >= p.dim) return;

    float g = 0.0f;
    float f = 0.0f;
    for (uint i = lane; i < p.rank; i += 32) {
        uint index = row * p.rank + i;
        g += latent[i] * gain[index];
        f += latent[i] * forget[index];
    }
    g = simd_sum(g);
    f = simd_sum(f);
    if (lane == 0) {
        float prior = x[row];
        x[row] = prior - tanh(f) * prior + tanh(g) * message[row];
    }
}

// Reuse a gain/forget weight pair across up to four prompt positions.
kernel void inkling_graph_control_batch(
    device float* x [[buffer(0)]],
    const device float* message [[buffer(1)]],
    const device float* latent [[buffer(2)]],
    const device float* gain [[buffer(3)]],
    const device float* forget [[buffer(4)]],
    constant packed_uint3& shape [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + simd;
    if (row >= shape.x) return;

    uint first = group.y * 4, count = min(4u, shape.z - first);
    latent += ulong(first) * shape.y;
    ulong weight_row = ulong(row) * shape.y;
    float4 g = 0.0f, f = 0.0f;
    for (uint i = lane; i < shape.y; i += 32) {
        float4 a(latent[i], count > 1 ? latent[shape.y + i] : 0.0f,
            count > 2 ? latent[2 * shape.y + i] : 0.0f,
            count > 3 ? latent[3 * shape.y + i] : 0.0f);
        g += a * gain[weight_row + i];
        f += a * forget[weight_row + i];
    }
    g = float4(simd_sum(g.x), simd_sum(g.y), simd_sum(g.z), simd_sum(g.w));
    f = float4(simd_sum(f.x), simd_sum(f.y), simd_sum(f.z), simd_sum(f.w));
    if (lane == 0) {
        for (uint i = 0; i < count; ++i) {
            ulong offset = ulong(first + i) * shape.x + row;
            float prior = x[offset];
            x[offset] = prior - tanh(f[i]) * prior + tanh(g[i]) * message[offset];
        }
    }
}

struct InklingGraphVectorParams {
    uint length;
    uint add;
};

kernel void inkling_graph_vector(
    device float* dst [[buffer(0)]],
    const device float* src [[buffer(1)]],
    constant InklingGraphVectorParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i < p.length) dst[i] = p.add != 0 ? dst[i] + src[i] : src[i];
}
