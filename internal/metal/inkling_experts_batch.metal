// Appended to inkling_experts.metal so both schedules use the same block
// decoding and choice records.
kernel void inkling_router_scores_batch(const device float* weights [[buffer(0)]],
    const device float* input [[buffer(1)]], device float* scores [[buffer(2)]],
    constant InklingRouterParams& p [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint expert = group.x * 4 + simd;
    if (expert >= p.experts) return;
    const device float* row = weights + ulong(expert) * p.dim;
    uint first = group.y * 4;
    uint count = min(4u, p.batch - first);
    input += ulong(first) * p.dim;
    scores += ulong(first) * p.experts;
    float4 sums = 0.0f;
    for (uint i = lane; i < p.dim; i += 32) {
        float4 x(input[i], count > 1 ? input[i + p.dim] : 0.0f, count > 2 ? input[i + 2 * p.dim] : 0.0f,
            count > 3 ? input[i + 3 * p.dim] : 0.0f);
        sums += row[i] * x;
    }
    float4 logits(simd_sum(sums.x), simd_sum(sums.y), simd_sum(sums.z), simd_sum(sums.w));
    if (lane == 0) {
        if (!p.raw_logits) {
            float4 z = precise::exp(-abs(logits));
            logits = select(z, float4(1), logits >= float4(0)) / (1.0f + z);
        }
        for (uint i = 0; i < count; ++i) scores[i * p.experts + expert] = logits[i];
    }
}

struct InklingExpertGroup {
    uint first, count;
};

// Rank each active pair by (expert, original slot) and compact it into groups.
// The indirect grids launch only active experts, even when the bank is large.
kernel void inkling_group_choices(const device InklingExpertChoice* choices [[buffer(0)]],
    device InklingExpertChoice* sorted [[buffer(1)]], device InklingExpertGroup* groups [[buffer(2)]],
    device uint* dispatch [[buffer(3)]], constant InklingExpertsParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint order[1024];
    uint pairs = p.count * p.batch;
    if (tid < pairs) {
        InklingExpertChoice choice = choices[tid];
        uint rank = 0;
        for (uint i = 0; i < pairs; ++i) {
            uint expert = choices[i].expert;
            rank += expert < choice.expert || (expert == choice.expert && i < tid);
        }
        order[rank] = tid;
        sorted[rank] = choice;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint n = 0, first = 0;
        for (uint i = 1; i < pairs; ++i) {
            // The dot kernels share each weight load across up to four rows.
            if (i - first == 4 || choices[order[i]].expert != choices[order[first]].expert) {
                groups[n++] = {first, i - first};
                first = i;
            }
        }
        groups[n++] = {first, pairs - first};
        dispatch[0] = (p.hidden + 3) / 4;
        dispatch[3] = p.paired_down ? (p.dim + 7) / 8 : (p.dim + 3) / 4;
        dispatch[1] = dispatch[4] = n;
        dispatch[2] = dispatch[5] = 1;
    }
}

static inline float4 inkling_tile_dots(float4 low, float4 high, const device float4* input, uint4 offsets,
    uint index, uint delta, uint count) {
    offsets += index;
    return float4(dot(low, input[offsets.x]) + dot(high, input[offsets.x + delta]),
        count > 1 ? dot(low, input[offsets.y]) + dot(high, input[offsets.y + delta]) : 0.0f,
        count > 2 ? dot(low, input[offsets.z]) + dot(high, input[offsets.z + delta]) : 0.0f,
        count > 3 ? dot(low, input[offsets.w]) + dot(high, input[offsets.w + delta]) : 0.0f);
}

static inline float4 inkling_group_dots(const device uchar* row, const device float* input, const device uchar* table,
    uint cols, uint type, uint lane, uint4 offsets, uint count) {
    if (count == 1 && type != 12 && type != 14) return float4(packed_row_dot(row, input + offsets.x, table, cols, type, lane), 0, 0, 0);
    float4 acc = 0.0f;
    const device float4* x4 = reinterpret_cast<const device float4*>(input);
    if (type == 12 || type == 14) {
        const uint quarter = lane & 7;
        for (uint b = lane / 16; b < cols / 256; b += 2) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint pair = 2 * j + ((lane / 8) & 1);
                float4 low, high;
                if (type == 12) q4_k_pair(row + b * 144, pair, quarter, low, high);
                else q6_k_pair(row + b * 210, pair, quarter, low, high);
                acc += inkling_tile_dots(low, high, x4, offsets / 4, b * 64 + pair * 16 + quarter, 8, count);
            }
        }
    } else if (type == 20) { // IQ4_NL
        uint quarter = lane & 3u;
        for (uint b = lane / 4; b < cols / 32; b += 8) {
            const device uchar* block = row + b * 18;
            uchar4 codes = *reinterpret_cast<const device packed_uchar4*>(block + 2 + quarter * 4);
            float4 low = iq4_nl_lookup(codes & uchar4(15)), high = iq4_nl_lookup(codes >> uchar4(4));
            acc += read_scale(block) * inkling_tile_dots(low, high, x4, offsets / 4, b * 8 + quarter, 4, count);
        }
    } else if (type == 8) { // Q8_0
        uint quarter = lane & 3u;
        for (uint b = lane / 4; b < cols / 32; b += 8) {
            const device uchar* block = row + b * 34;
            const device packed_char4* codes = reinterpret_cast<const device packed_char4*>(block + 2);
            float4 low = float4(codes[quarter]), high = float4(codes[quarter + 4]);
            acc += read_scale(block) * inkling_tile_dots(low, high, x4, offsets / 4, b * 8 + quarter, 4, count);
        }
    } else if (type == 40) { // NVFP4
        uint part = lane & 1u;
        for (uint group = lane / 2; group < cols / 16; group += 16) {
            const device uchar* block = row + (group / 4) * 36;
            uint subgroup = group & 3u;
            uchar4 codes = *reinterpret_cast<const device packed_uchar4*>(block + 4 + subgroup * 8 + part * 4);
            float4 low = nvfp4_lookup(codes & uchar4(15)), high = nvfp4_lookup(codes >> uchar4(4));
            acc += read_nvfp4_scale(block[subgroup]) * inkling_tile_dots(low, high, x4, offsets / 4, group * 4 + part, 2, count);
        }
    } else if (type == 17 || type == 18 || type == 21 || type == 22) {
        uint stride = type == 17 ? 74 : type == 18 ? 98 : type == 21 ? 110 : 82;
        uint part = lane & 3u;
        for (uint group = lane / 4; group < cols / 32; group += 8) {
            const device uchar* block = row + (group / 8) * stride;
            float4 low, high;
            float scale = iq2_iq3_tile(block, table, type, group & 7u, part, low, high);
            acc += scale * inkling_tile_dots(low, high, x4, offsets / 4, group * 8 + 2 * part, 1, count);
        }
    } else {
        uint stride = type == 10 ? 84 : type == 11 ? 110 : type == 12 ? 144 : type == 13 ? 176 : 210;
        for (uint i = lane; i < cols; i += 32) {
            float weight = k_quant_value(row + (i / 256) * stride, type, i % 256);
            uint4 at = offsets + i;
            float4 x(input[at.x], input[at.y], count > 2 ? input[at.z] : 0.0f, count > 3 ? input[at.w] : 0.0f);
            acc += weight * x;
        }
    }
    return float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
}

template<bool NV, uint Count>
static inline void inkling_group_row_pair(const device uchar* first, const device uchar* second,
    const device float4* x, uint4 offsets, uint cols, uint lane,
    thread float4& first_dot, thread float4& second_dot) {
    const uint segment = NV ? 16 : 32;
    const uint part = NV ? lane % 2 : lane % 4;
    const uint width = NV ? 2 : 4;
    float4 sum_a = 0.0f, sum_b = 0.0f;
    for (uint b = lane / width; b < cols / segment; b += 32 / width) {
        uint block = NV ? (b / 4) * 36 : b * 18;
        uint sub = b & 3u;
        uint byte = NV ? 4 + sub * 8 + part * 4 : 2 + part * 4;
        uchar4 qa = *reinterpret_cast<const device packed_uchar4*>(first + block + byte);
        uchar4 qb = *reinterpret_cast<const device packed_uchar4*>(second + block + byte);
        float4 alo = NV ? nvfp4_lookup(qa & uchar4(15)) : iq4_nl_lookup(qa & uchar4(15));
        float4 ahi = NV ? nvfp4_lookup(qa >> uchar4(4)) : iq4_nl_lookup(qa >> uchar4(4));
        float4 blo = NV ? nvfp4_lookup(qb & uchar4(15)) : iq4_nl_lookup(qb & uchar4(15));
        float4 bhi = NV ? nvfp4_lookup(qb >> uchar4(4)) : iq4_nl_lookup(qb >> uchar4(4));
        float scale_a = NV ? read_nvfp4_scale(first[block + sub]) : read_scale(first + block);
        float scale_b = NV ? read_nvfp4_scale(second[block + sub]) : read_scale(second + block);
        uint col = b * (segment / 4) + part;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < Count; ++t) {
            float4 a = x[offsets[t] + col], z = x[offsets[t] + col + width];
            sum_a[t] += scale_a * (dot(alo, a) + dot(ahi, z));
            sum_b[t] += scale_b * (dot(blo, a) + dot(bhi, z));
        }
    }
    first_dot = float4(simd_sum(sum_a.x), simd_sum(sum_a.y), simd_sum(sum_a.z), simd_sum(sum_a.w));
    second_dot = float4(simd_sum(sum_b.x), simd_sum(sum_b.y), simd_sum(sum_b.z), simd_sum(sum_b.w));
}

template<bool NV>
static inline void inkling_group_row_pair_tile(const device uchar* first, const device uchar* second,
    const device float4* x, uint4 offsets, uint cols, uint lane, uint count,
    thread float4& first_dot, thread float4& second_dot) {
    // All lanes handle the same tile. Keep bounds checks out of the block loop.
    if (count == 2) {
        inkling_group_row_pair<NV, 2>(first, second, x, offsets, cols, lane, first_dot, second_dot);
    } else if (count == 3) {
        inkling_group_row_pair<NV, 3>(first, second, x, offsets, cols, lane, first_dot, second_dot);
    } else {
        inkling_group_row_pair<NV, 4>(first, second, x, offsets, cols, lane, first_dot, second_dot);
    }
}

kernel void inkling_group_gate_up(const device uchar* weights [[buffer(0)]], const device float* x [[buffer(1)]],
    device float* hidden [[buffer(2)]], constant InklingExpertsParams& p [[buffer(3)]],
    const device InklingExpertChoice* choices [[buffer(4)]], const device uchar* table [[buffer(5)]],
    const device InklingExpertGroup* groups [[buffer(6)]], const device uchar* up_bank [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + simd;
    if (row >= p.hidden) return;
    InklingExpertGroup work = groups[group.y];
    choices += work.first;
    ulong expert_row = ulong(choices[0].expert) * p.hidden * (p.minicpm5 ? 1 : 2) + row;
    const device uchar* gate_row = weights + expert_row * p.gate_up_row_bytes;
    const device uchar* up_row = p.minicpm5 ? up_bank + expert_row * p.gate_up_row_bytes
                                              : gate_row + ulong(p.hidden) * p.gate_up_row_bytes;
    uint4 offsets = 0;
    for (uint i = 0; i < work.count; ++i) offsets[i] = (choices[i].slot / p.count) * p.dim;
    uint type = inkling_expert_type == 0 ? p.gate_up_type : inkling_expert_type;
    float4 gate, up;
    if (p.shared_gate_up && work.count > 1 && type == 20) {
        inkling_group_row_pair_tile<false>(gate_row, up_row, reinterpret_cast<const device float4*>(x),
            offsets / 4, p.dim, lane, work.count, gate, up);
    } else if (p.shared_gate_up && work.count > 1 && type == 40) {
        inkling_group_row_pair_tile<true>(gate_row, up_row, reinterpret_cast<const device float4*>(x),
            offsets / 4, p.dim, lane, work.count, gate, up);
    } else {
        gate = inkling_group_dots(gate_row, x, table, p.dim, type, lane, offsets, work.count);
        up = inkling_group_dots(up_row, x, table, p.dim, type, lane, offsets, work.count);
    }
    if (lane == 0) {
        for (uint i = 0; i < work.count; ++i) {
            float g = gate[i] * choices[i].gate_up_scale, u = up[i] * choices[i].gate_up_scale;
            float e = precise::exp(-abs(g));
            float sigmoid = (g >= 0.0f ? 1.0f : e) / (1.0f + e);
            float clipped_g = p.minicpm5 ? g : p.gate_cap * tanh(g / p.gate_cap);
            float clipped_u = p.minicpm5 ? u : p.up_cap * tanh(u / p.up_cap);
            hidden[(work.first + i) * p.hidden + row] = clipped_g * sigmoid * clipped_u;
        }
    }
}

kernel void inkling_group_down(const device uchar* weights [[buffer(0)]], const device float* hidden [[buffer(1)]],
    device float* down [[buffer(2)]], constant InklingExpertsParams& p [[buffer(3)]],
    const device InklingExpertChoice* choices [[buffer(4)]], const device uchar* table [[buffer(5)]],
    const device InklingExpertGroup* groups [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = (group.x * 4 + simd) * (p.paired_down ? 2 : 1);
    if (row >= p.dim) return;
    InklingExpertGroup work = groups[group.y];
    choices += work.first;
    ulong expert_row = ulong(choices[0].expert) * p.dim + row;
    const device uchar* data = weights + expert_row * p.down_row_bytes;
    uint4 offsets = (work.first + uint4(0, 1, 2, 3)) * p.hidden;
    uint type = inkling_expert_type == 0 ? p.down_type : inkling_expert_type;
    float4 sums, next = 0.0f;
    // The grouped dispatch has an even output width when rows are paired.
    // Reuse each activation load across adjacent rows of the same expert.
    if (p.paired_down && work.count > 1) {
        const device float4* input = reinterpret_cast<const device float4*>(hidden);
        if (type == 20) inkling_group_row_pair_tile<false>(data, data + p.down_row_bytes, input, offsets / 4,
            p.hidden, lane, work.count, sums, next);
        else inkling_group_row_pair_tile<true>(data, data + p.down_row_bytes, input, offsets / 4,
            p.hidden, lane, work.count, sums, next);
    } else {
        sums = inkling_group_dots(data, hidden, table, p.hidden, type, lane, offsets, work.count);
        if (p.paired_down) next = inkling_group_dots(data + p.down_row_bytes, hidden, table, p.hidden, type, lane, offsets, work.count);
    }
    if (lane == 0) {
        for (uint i = 0; i < work.count; ++i) {
            down[choices[i].slot * p.dim + row] = choices[i].weight * (choices[i].down_scale * sums[i]);
            if (p.paired_down) down[choices[i].slot * p.dim + row + 1] = choices[i].weight * (choices[i].down_scale * next[i]);
        }
    }
}
