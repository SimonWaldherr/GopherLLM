#include <metal_stdlib>
using namespace metal;

struct InklingGraphConvParams {
    uint width, taps, head_width, pos, has_dynamic;
};

// The persistent ring holds unconvolved inputs. Static taps are in oldest
// first order. Optional per-KV-head dynamic taps run from current to oldest.
static inline float inkling_conv_channel(float input, const device float* static_taps,
        const device float* dyn, device float* history, uint width, uint taps, uint pos, uint ch,
        const device float* batch = nullptr, uint token = 0) {
    const uint ring = taps - 1;
    float sum = input * static_taps[ring];
    if (dyn != nullptr) sum += input * dyn[0];
    for (uint lag = 1; lag <= min(pos, ring); ++lag) {
        float value = batch != nullptr && lag <= token ? batch[ulong(token - lag) * width + ch] :
            history[ulong((pos - lag) % ring) * width + ch];
        sum += value * static_taps[ring - lag];
        if (dyn != nullptr) sum += value * dyn[lag];
    }
    if (batch == nullptr) history[ulong(pos % ring) * width + ch] = input;
    float divisor = float(1 + taps + (dyn != nullptr ? taps : 0));
    return (input + sum) * (1.0f / sqrt(divisor));
}

kernel void inkling_graph_conv(device float* x [[buffer(0)]],
        const device float* weights [[buffer(1)]], const device float* dynamic [[buffer(2)]],
        device float* history [[buffer(3)]], constant InklingGraphConvParams& p [[buffer(4)]],
        uint ch [[thread_position_in_grid]]) {
    if (ch >= p.width) return;
    const device float* dyn = p.has_dynamic ? dynamic + (ch / p.head_width) * p.taps : nullptr;
    x[ch] = inkling_conv_channel(x[ch], weights + ulong(ch) * p.taps, dyn, history, p.width, p.taps, p.pos, ch);
}

struct InklingGraphResidualConvParams {
    uint width, taps, pos, add;
};

// The convolved row is consumed here, so only the next residual and the
// unmodified input in the history ring need to be stored.
kernel void inkling_graph_residual_conv(const device float* x [[buffer(0)]],
        const device float* weights [[buffer(1)]], device float* residual [[buffer(2)]],
        device float* history [[buffer(3)]], constant InklingGraphResidualConvParams& p [[buffer(4)]],
        uint ch [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (ch >= p.width) return;
    float value = inkling_conv_channel(x[ch], weights + ulong(ch) * p.taps, nullptr, history, p.width, p.taps, p.pos, ch);
    residual[ch] = p.add != 0 ? residual[ch] + value : value;
}

struct InklingGraphConvRows { uint width, taps, pos, count; };

kernel void inkling_graph_conv_rows(const device float* input [[buffer(0)]], const device float* weights [[buffer(1)]],
        device float* history [[buffer(2)]], constant InklingGraphConvRows& p [[buffer(3)]],
        device float* output [[buffer(4)]], uint2 grid [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    uint ch = grid.x, token = grid.y;
    if (ch >= p.width) return;
    ulong idx = ulong(token) * p.width + ch;
    output[idx] = inkling_conv_channel(input[idx], weights + ulong(ch) * p.taps, nullptr,
        history, p.width, p.taps, p.pos + token, ch, input, token);
}

kernel void inkling_graph_conv_rows_publish(const device float* input [[buffer(0)]],
        device float* history [[buffer(1)]], constant InklingGraphConvRows& p [[buffer(2)]],
        uint2 grid [[thread_position_in_grid]]) {
    if (grid.x >= p.width) return;
    // Only the last ringful of inputs survives this block.
    uint ring = p.taps - 1, token = p.count - min(p.count, ring) + grid.y;
    history[ulong((p.pos + token) % ring) * p.width + grid.x] = input[ulong(token) * p.width + grid.x];
}

struct InklingGraphAttentionParams {
    uint heads, kv_heads, head_dim, rel_dim, pos, rows, window, extent, local, defer_kv;
    float qk_clip, rel_clip, epsilon;
};

// Each SIMD group normalizes a head. Query and relative heads have learned
// clip weights, key heads are clipped without weights and value heads are RMS
// normalized. K/V are copied into this visit's ring in the same dispatch.
kernel void inkling_graph_qkv(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
        device float* v [[buffer(2)]], device float* relative [[buffer(3)]],
        const device float* q_clip [[buffer(4)]], const device float* relative_clip [[buffer(5)]],
        device float* keys [[buffer(6)]], device float* values [[buffer(7)]],
        constant InklingGraphAttentionParams& p [[buffer(8)]], constant float* taus [[buffer(9)]],
        uint2 work [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint group = work.x, token = work.y;
    const uint kv_width = p.kv_heads * p.head_dim;
    const ulong slot = ulong((p.pos + token) % p.rows) * kv_width;
    q += ulong(token) * p.heads * p.head_dim;
    k += ulong(token) * kv_width;
    v += ulong(token) * kv_width;
    relative += ulong(token) * p.heads * p.rel_dim;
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
        tau = p.local ? 1.0f : taus[token];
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
        tau = p.local ? 1.0f : taus[token];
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
        if (cache != nullptr && !p.defer_kv) cache[j] = value;
    }
}

constant bool inkling_deferred_kv [[function_constant(0)]];
constant uint inkling_attention_parts [[function_constant(1)]];

// The query-conditioned sink initializes the online softmax with one unit
// of mass at its logit. Its value is zero, so only actual tokens enter out.
constant uint inkling_attention_head_dim [[function_constant(2)]];
constant uint inkling_attention_rel_dim [[function_constant(3)]];

kernel void inkling_graph_attention(const device float* query [[buffer(0)]],
        const device float* relative [[buffer(1)]], const device float* bias [[buffer(2)]],
        const device float* sinks [[buffer(3)]], const device float* gate [[buffer(4)]],
        const device float* keys [[buffer(5)]], const device float* values [[buffer(6)]],
        device float* out [[buffer(7)]], constant InklingGraphAttentionParams& p [[buffer(8)]],
        const device float* pending_keys [[buffer(9), function_constant(inkling_deferred_kv)]],
        const device float* pending_values [[buffer(10), function_constant(inkling_deferred_kv)]],
        uint2 work [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint part [[simdgroup_index_in_threadgroup]],
        threadgroup float* partial [[threadgroup(0)]]) {
    const uint head_dim = inkling_attention_head_dim ? inkling_attention_head_dim : p.head_dim;
    const uint rel_dim = inkling_attention_rel_dim ? inkling_attention_rel_dim : p.rel_dim;
    uint head = work.x, token = work.y, pos = p.pos + token;
    query += ulong(token) * p.heads * head_dim;
    relative += ulong(token) * p.heads * rel_dim;
    sinks += ulong(token) * p.heads;
    gate += ulong(token) * p.heads * head_dim;
    out += ulong(token) * p.heads * head_dim;
    // Each lane owns up to eight output components (head_dim <= 256).
    const ulong qbase = ulong(head) * head_dim;
    const ulong rbase = ulong(head) * rel_dim;
    const ulong kv_head_base = ulong(head / (p.heads / p.kv_heads)) * head_dim;
    const uint kv_width = p.kv_heads * head_dim;
    const uint chunks = (head_dim + 31) / 32;
    const uint span = min(pos + 1, min(p.rows, p.window));
    const uint per_part = (span + inkling_attention_parts - 1) / inkling_attention_parts;
    const uint start = pos + 1 - span + part * per_part;
    const uint end = min(pos + 1, start + per_part);
    const float scale = 1.0f / sqrt(float(head_dim));
    float q[8], numerator[8];
    for (uint j = 0; j < chunks; ++j) {
        uint col = 32 * j + lane;
        q[j] = col < head_dim ? query[qbase + col] : 0;
        numerator[j] = 0;
    }
    // Only the first partition contributes the sink's unit mass. The
    // remaining partitions have no score or numerator before the first key.
    float peak = part == 0 ? sinks[head] : -INFINITY;
    float total = part == 0 ? 1.0f : 0.0f;
    uint slot = start % p.rows;
    const float rel_first = lane < rel_dim ? relative[rbase + lane] : 0;
    for (uint step = start; step < end; ++step) {
        ulong base = ulong(slot) * kv_width + kv_head_base;
        slot = slot + 1 == p.rows ? 0 : slot + 1;
        const device float* key_row = keys + base;
        const device float* value_row = values + base;
        if (inkling_deferred_kv && step >= p.pos) {
            ulong offset = ulong(step - p.pos) * kv_width + kv_head_base;
            key_row = pending_keys + offset;
            value_row = pending_values + offset;
        }
        float dot = 0;
        for (uint j = 0; j < chunks; ++j) {
            uint col = 32 * j + lane;
            if (col < head_dim) dot += q[j] * key_row[col];
        }
        float score = simd_sum(dot) * scale;
        uint distance = pos - step;
        if (distance < p.extent) {
            ulong bias_base = ulong(distance) * rel_dim;
            float rel_dot = lane < rel_dim ? rel_first * bias[bias_base + lane] : 0;
            for (uint j = 32 + lane; j < rel_dim; j += 32) {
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
            if (col < head_dim) numerator[j] = numerator[j] * rescale + weight * value_row[col];
        }
    }
    if (inkling_attention_parts > 1) {
        const uint stride = head_dim + 2;
        threadgroup float* row = partial + part * stride;
        for (uint j = 0; j < chunks; ++j) {
            uint col = 32 * j + lane;
            if (col < head_dim) row[col] = numerator[j];
        }
        if (lane == 0) {
            row[head_dim] = peak;
            row[head_dim + 1] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part != 0) return;

        for (uint i = 1; i < inkling_attention_parts; ++i) peak = max(peak, partial[i*stride + head_dim]);
        total = 0;
        for (uint j = 0; j < chunks; ++j) numerator[j] = 0;
        for (uint i = 0; i < inkling_attention_parts; ++i) {
            row = partial + i * stride;
            float weight = exp(row[head_dim] - peak);
            total += weight * row[head_dim + 1];
            for (uint j = 0; j < chunks; ++j) {
                uint col = 32 * j + lane;
                if (col < head_dim) numerator[j] += weight * row[col];
            }
        }
    }
    for (uint j = 0; j < chunks; ++j) {
        uint col = 32 * j + lane;
        if (col < head_dim) {
            float g = gate[qbase + col];
            float e = exp(-abs(g));
            float sigmoid = (g >= 0 ? 1.0f : e) / (1.0f + e);
            out[qbase + col] = (numerator[j] / total) * sigmoid;
        }
    }
}
