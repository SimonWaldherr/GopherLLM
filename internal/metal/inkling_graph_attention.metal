#include <metal_stdlib>
using namespace metal;

struct InklingGraphConvParams {
    uint width, taps, head_width, pos, has_dynamic;
};

// The persistent ring holds unconvolved inputs. Static taps are in oldest
// first order. Optional per-KV-head dynamic taps run from current to oldest.
kernel void inkling_graph_conv(device float* x [[buffer(0)]],
        const device float* weights [[buffer(1)]], const device float* dynamic [[buffer(2)]],
        device float* history [[buffer(3)]], constant InklingGraphConvParams& p [[buffer(4)]],
        uint ch [[thread_position_in_grid]]) {
    if (ch >= p.width) return;
    const uint ring = p.taps - 1;
    const device float* static_taps = weights + ulong(ch) * p.taps;
    const device float* dyn = p.has_dynamic ? dynamic + (ch / p.head_width) * p.taps : nullptr;
    float input = x[ch];
    float sum = input * static_taps[ring];
    if (dyn != nullptr) sum += input * dyn[0];
    for (uint lag = 1; lag <= min(p.pos, ring); ++lag) {
        float value = history[ulong((p.pos - lag) % ring) * p.width + ch];
        sum += value * static_taps[ring - lag];
        if (dyn != nullptr) sum += value * dyn[lag];
    }
    history[ulong(p.pos % ring) * p.width + ch] = input;
    float divisor = float(1 + p.taps + (p.has_dynamic ? p.taps : 0));
    x[ch] = (input + sum) * (1.0f / sqrt(divisor));
}

struct InklingGraphAttentionParams {
    uint heads, kv_heads, head_dim, rel_dim, pos, rows, window, extent;
    float qk_clip, rel_clip, tau, epsilon;
};

// Each SIMD group normalizes a head. Query and relative heads have learned
// clip weights, key heads are clipped without weights and value heads are RMS
// normalized. K/V are copied into this visit's ring in the same dispatch.
kernel void inkling_graph_qkv(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
        device float* v [[buffer(2)]], device float* relative [[buffer(3)]],
        const device float* q_clip [[buffer(4)]], const device float* relative_clip [[buffer(5)]],
        device float* keys [[buffer(6)]], device float* values [[buffer(7)]],
        constant InklingGraphAttentionParams& p [[buffer(8)]],
        uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong slot = ulong(p.pos % p.rows) * p.kv_heads * p.head_dim;
    device float* head = nullptr;
    device float* cache = nullptr;
    const device float* weights = nullptr;
    uint dim = p.head_dim;
    float threshold = p.qk_clip;
    float tau = 1;
    bool value_head = false;
    if (group < p.heads) {
        head = q + ulong(group) * dim;
        weights = q_clip + ulong(group) * dim;
        tau = p.tau;
    } else if (group - p.heads < p.kv_heads) {
        ulong offset = ulong(group - p.heads) * dim;
        head = k + offset;
        cache = keys + slot + offset;
    } else if (group - p.heads - p.kv_heads < p.kv_heads) {
        ulong offset = ulong(group - p.heads - p.kv_heads) * dim;
        head = v + offset;
        cache = values + slot + offset;
        value_head = true;
    } else {
        uint rel_head = group - p.heads - 2 * p.kv_heads;
        dim = p.rel_dim;
        head = relative + ulong(rel_head) * dim;
        weights = relative_clip + ulong(rel_head) * dim;
        threshold = p.rel_clip;
        tau = p.tau;
    }
    float ss = 0;
    for (uint j = lane; j < dim; j += 32) {
        float value = head[j];
        if (weights != nullptr) {
            value *= weights[j];
            head[j] = value;
        }
        ss += value * value;
    }
    ss = simd_sum(ss);
    float scale = value_head ? 1.0f / sqrt(ss / float(dim) + p.epsilon)
                             : tau * threshold / max(sqrt(ss), threshold);
    for (uint j = lane; j < dim; j += 32) {
        float value = head[j] * scale;
        head[j] = value;
        if (cache != nullptr) cache[j] = value;
    }
}

// The query-conditioned sink initializes the online softmax with one unit
// of mass at its logit. Its value is zero, so only actual tokens enter out.
kernel void inkling_graph_attention(const device float* query [[buffer(0)]],
        const device float* relative [[buffer(1)]], const device float* bias [[buffer(2)]],
        const device float* sinks [[buffer(3)]], const device float* gate [[buffer(4)]],
        const device float* keys [[buffer(5)]], const device float* values [[buffer(6)]],
        device float* out [[buffer(7)]], constant InklingGraphAttentionParams& p [[buffer(8)]],
        uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // Each lane owns up to eight output components (head_dim <= 256).
    const ulong qbase = ulong(head) * p.head_dim;
    const ulong rbase = ulong(head) * p.rel_dim;
    const ulong kv_head_base = ulong(head / (p.heads / p.kv_heads)) * p.head_dim;
    const uint kv_width = p.kv_heads * p.head_dim;
    const uint chunks = (p.head_dim + 31) / 32;
    const uint start = p.pos + 1 - min(p.pos + 1, min(p.rows, p.window));
    const float scale = 1.0f / sqrt(float(p.head_dim));
    float q[8], numerator[8];
    for (uint j = 0; j < chunks; ++j) {
        uint col = 32 * j + lane;
        q[j] = col < p.head_dim ? query[qbase + col] : 0;
        numerator[j] = 0;
    }
    float peak = sinks[head];
    float total = 1;
    uint slot = start % p.rows;
    const float rel_first = lane < p.rel_dim ? relative[rbase + lane] : 0;
    for (uint step = start; step <= p.pos; ++step) {
        ulong base = ulong(slot) * kv_width + kv_head_base;
        slot = slot + 1 == p.rows ? 0 : slot + 1;
        float dot = 0;
        for (uint j = 0; j < chunks; ++j) {
            uint col = 32 * j + lane;
            if (col < p.head_dim) dot += q[j] * keys[base + col];
        }
        float score = simd_sum(dot) * scale;
        uint distance = p.pos - step;
        if (distance < p.extent) {
            ulong bias_base = ulong(distance) * p.rel_dim;
            float rel_dot = lane < p.rel_dim ? rel_first * bias[bias_base + lane] : 0;
            for (uint j = 32 + lane; j < p.rel_dim; j += 32) {
                rel_dot += relative[rbase + j] * bias[bias_base + j];
            }
            score += simd_sum(rel_dot);
        }
        float rescale = 1;
        if (score > peak) {
            rescale = exp(peak - score);
            total *= rescale;
            peak = score;
        }
        float weight = exp(score - peak);
        total += weight;
        for (uint j = 0; j < chunks; ++j) {
            uint col = 32 * j + lane;
            if (col < p.head_dim) numerator[j] = numerator[j] * rescale + weight * values[base + col];
        }
    }
    for (uint j = 0; j < chunks; ++j) {
        uint col = 32 * j + lane;
        if (col < p.head_dim) {
            float g = gate[qbase + col];
            float e = exp(-abs(g));
            float sigmoid = (g >= 0 ? 1.0f : e) / (1.0f + e);
            out[qbase + col] = (numerator[j] / total) * sigmoid;
        }
    }
}
