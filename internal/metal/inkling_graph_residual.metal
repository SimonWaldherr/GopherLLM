#include <metal_stdlib>
using namespace metal;

struct InklingGraphRMSParams {
    uint width;
    uint has_weights;
    float epsilon;
};

// One group of four SIMD groups computes the norm before any lane writes
// output. The input and output may share the same buffer range.
kernel void inkling_graph_rms(
    const device float* x [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant InklingGraphRMSParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    threadgroup float scale;
    float squares = 0.0f;
    for (uint i = tid; i < p.width; i += 128) {
        squares += x[i] * x[i];
    }
    squares = simd_sum(squares);
    if (lane == 0) partial[simd] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        scale = rsqrt(sum / float(p.width) + p.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.has_weights != 0) {
        for (uint i = tid; i < p.width; i += 128) out[i] = x[i] * scale * weights[i];
    } else {
        for (uint i = tid; i < p.width; i += 128) out[i] = x[i] * scale;
    }
}

struct InklingGraphMixParams {
    uint dim;
    uint count;
};

// Stored blocks and current are already RMS-normalized. Score completed
// blocks newest first, then current, matching the CPU mix and its loop banks.
kernel void inkling_graph_mix(
    const device float* blocks [[buffer(0)]],
    const device float* current [[buffer(1)]],
    const device float* query [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant InklingGraphMixParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (p.count == 0) {
        for (uint i = tid; i < p.dim; i += 128) out[i] = current[i];
        return;
    }

    // The graph validates at most 512 layer visits. Each visit can add at
    // most one residual block, plus the separate current row here.
    threadgroup float scores[513];
    for (uint row = simd; row <= p.count; row += 4) {
        const device float* v = row == p.count ? current : blocks + (p.count - 1 - row) * p.dim;
        float dot = 0.0f;
        for (uint i = lane; i < p.dim; i += 32) dot += v[i] * query[i];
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
        out[i] = value + scores[p.count] * current[i];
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
