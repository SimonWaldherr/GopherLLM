// Layer-major execution of a prompt chunk. Each position keeps its own
// residual banks and loop-message boundary. Within a visit, packed matrix
// rows are shared across positions, while causal cache operations stay in
// position order. Decode retains the single-token schedule.
static void gllm_ig_batch_projection(id<MTLComputeCommandEncoder> e, GLLMMetalWeight *w, uint32_t type,
    id<MTLBuffer> x, id<MTLBuffer> out, uint32_t count) {
    if (type == 8 && gllm_metal_encode_matrix(e, w, x, out, count, 8)) return;
    if (type == 12) {
        gllm_metal_encode_q4k_to(e, w, x, out, count, 4);
        return;
    }
    if (type == 14) {
        gllm_metal_encode_q6k_to(e, w, x, out, count, 4);
        return;
    }
    if (type == 13 || type == 30) {
        // These projections have no multi-token pipeline. Run their existing
        // row kernel on each slab slice without staging any extra copies.
        uint32_t group_rows = type == 13 ? gllm_metal_rows_per_group(w->rows, 4) : 32;
        uint32_t threads = type == 13 ? 32 * (group_rows / 2) : 128;
        if (type == 13) {
            GLLMMetalParams p = {(uint32_t)w->rows, (uint32_t)w->cols, (uint32_t)w->row_bytes,
                (uint32_t)w->cols / 256, group_rows, 1};
            [e setComputePipelineState:gllm_q5k_pipeline];
            [e setBytes:&p length:sizeof(p) atIndex:3];
        } else {
            uint32_t shape[] = {(uint32_t)w->rows, (uint32_t)w->cols};
            [e setComputePipelineState:gllm_bf16_head_pipeline];
            [e setBytes:shape length:sizeof(shape) atIndex:3];
        }
        [e setBuffer:w->weights offset:w->weight_offset atIndex:0];
        for (uint32_t i = 0; i < count; ++i) {
            [e setBuffer:x offset:(NSUInteger)i * w->cols * sizeof(float) atIndex:1];
            [e setBuffer:out offset:(NSUInteger)i * w->rows * sizeof(float) atIndex:2];
            gllm_ig_groups(e, ((NSUInteger)w->rows + group_rows - 1) / group_rows, threads);
        }
        return;
    }
    uint32_t shape[] = {(uint32_t)w->rows, (uint32_t)w->cols, count, (uint32_t)w->row_bytes};
    [e setComputePipelineState:gllm_ig_pipe[type == 8 ? IG_Q8_BATCH : IG_F32_BATCH]];
    [e setBytes:shape length:sizeof(shape) atIndex:3];
    [e setBuffer:w->weights offset:w->weight_offset atIndex:0];
    [e setBuffer:x offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(((NSUInteger)w->rows+3)/4, (count+3)/4, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gllm_ig_batch_control(id<MTLComputeCommandEncoder> e, GLLMInklingGraphBatch *batch,
    GLLMInklingGraphLayer *l, uint32_t slot, uint32_t dim, uint32_t count) {
    GLLMMetalWeight *down = l->control[3*slot], *gain = l->control[3*slot+1], *forget = l->control[3*slot+2];
    id<MTLBuffer> x = batch->inputs[slot], message = batch->control_message;
    // The attention projection consumes this slab later in the same visit.
    id<MTLBuffer> latent = batch->attention;
    [e setComputePipelineState:gllm_ig_pipe[IG_CONTROL_PAIR]];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:message offset:0 atIndex:1];
    [e setBuffer:batch->control_pair offset:0 atIndex:2];
    [e setBytes:&dim length:sizeof(dim) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(2, count, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    gllm_ig_barrier(e);
    gllm_ig_batch_projection(e, down, 0, batch->control_pair, latent, count);
    gllm_ig_barrier(e);

    uint32_t shape[] = {dim, (uint32_t)down->rows, count};
    [e setComputePipelineState:gllm_ig_pipe[IG_CONTROL_BATCH]];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:message offset:0 atIndex:1];
    [e setBuffer:latent offset:0 atIndex:2];
    [e setBuffer:gain->weights offset:gain->weight_offset atIndex:3];
    [e setBuffer:forget->weights offset:forget->weight_offset atIndex:4];
    [e setBytes:shape length:sizeof(shape) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((dim+3)/4, (count+3)/4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    gllm_ig_barrier(e);
}

static bool gllm_ig_batch_prepare_attention(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *slots,
    GLLMInklingGraphLayer *l, uint32_t bank, uint32_t blocks, uint32_t count, bool controlled,
    uint32_t prior_first, uint32_t prior_count) {
    GLLMInklingGraphBatch *batch = slots[0].batch;
    uint32_t dim = slots[0].cfg.dim;
    uint32_t projections = l->local && !controlled ? 1 : 3;
    if (controlled) {
        if (batch->control_message == nil || batch->control_pair == nil) return false;
        NSUInteger max_rank = [batch->attention length] / (sizeof(float) * count);
        for (uint32_t j = 0; j < projections; ++j) {
            if ((NSUInteger)l->control[3*j]->rows > max_rank) return false;
        }
    }

    bool mix = l->offset[IG_ATTN_QUERY] != UINT32_MAX;
    uint32_t source_rows = l->local ? 1 : projections;
    for (uint32_t i = 0; i < count; ++i) {
        GLLMInklingGraph *slot = &slots[i];
        NSUInteger offset = (NSUInteger)i * dim * sizeof(float);
        for (uint32_t j = 0; j < source_rows; ++j) {
            GLLMInklingView out = {batch->inputs[j], offset};
            if (mix) {
                gllm_ig_mix_to(e, slot->blocks[bank], 0, blocks, slot->cur,
                    l->vectors, l->offset[IG_ATTN_QUERY] + j * dim, out, dim, true);
            } else {
                gllm_ig_vec_between(e, out, (GLLMInklingView){slot->cur, 0}, dim, false);
            }
        }
        if (controlled) {
            gllm_ig_mix(e, slot->blocks[1-bank], prior_count == 0 ? 0 : prior_first, prior_count, slot->prior,
                l->vectors, l->offset[IG_LOOP_QUERY] + 3 * dim, slot->messages[3], dim, false);
        }
    }
    gllm_ig_barrier(e);
    if (source_rows != projections) {
        for (uint32_t j = 1; j < projections; ++j) gllm_ig_vec(e, batch->inputs[j], batch->inputs[0], count * dim, false);
        gllm_ig_barrier(e);
    }

    for (uint32_t j = 0; j < projections; ++j) {
        if (controlled) {
            for (uint32_t i = 0; i < count; ++i) {
                GLLMInklingGraph *slot = &slots[i];
                gllm_ig_mix_to(e, slot->blocks[1-bank], prior_count == 0 ? 0 : prior_first, prior_count, slot->prior,
                    l->vectors, l->offset[IG_LOOP_QUERY] + j * dim,
                    (GLLMInklingView){batch->control_message, (NSUInteger)i * dim * sizeof(float)}, dim, false);
            }
            // Message, pair and latent slabs can be reused after this control.
            gllm_ig_barrier(e);
            gllm_ig_batch_control(e, batch, l, j, dim, count);
        }
        gllm_ig_rms_rows(e, batch->inputs[j], l->vectors, l->offset[IG_QNORM+j],
            batch->inputs[j], 0, dim, slots[0].cfg.epsilon, count);
    }
    gllm_ig_barrier(e);
    return true;
}

static bool gllm_ig_batch_visit(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *slots,
    GLLMInklingGraphState *s, uint32_t physical, uint32_t visit, uint32_t pos, uint32_t count, const float *taus,
    uint32_t bank, uint32_t *blocks, bool controlled, uint32_t prior_first, uint32_t prior_count, bool group_moe) {
    GLLMInklingGraph *g = &slots[0];
    GLLMInklingGraphLayer *l = &g->layer[physical];
    GLLMInklingGraphBatch *batch = g->batch;
    uint32_t dim = g->cfg.dim;
    bool shared = l->local && !controlled;
    if (!s->batch_control ||
            !gllm_ig_batch_prepare_attention(e, slots, l, bank, *blocks, count, controlled, prior_first, prior_count)) {
        for (uint32_t i = 0; i < count; ++i) {
            GLLMInklingGraph *slot = &slots[i];
            gllm_ig_prepare_attention(e, slot, l, slot->blocks[bank], *blocks,
                controlled ? slot->blocks[1-bank] : nil, prior_first, prior_count, batch->inputs, (NSUInteger)i * dim);
        }
    }
    id<MTLBuffer> q = batch->inputs[0], k = shared ? q : batch->inputs[1], v = shared ? q : batch->inputs[2];
    id<MTLBuffer> inputs[IG_MATRIX_COUNT] = {q, k, v, q, q, q, nil, k, v};
    for (uint32_t j = 0; j < IG_MATRIX_COUNT; ++j) {
        if (j == IG_WO || l->matrix[j] == NULL) continue;
        gllm_ig_batch_projection(e, l->matrix[j], l->type[j], inputs[j], batch->output[j], count);
    }
    gllm_ig_barrier(e);

    const GLLMInklingGraphVisit state = s->visits[visit];
    GLLMInklingView projected[IG_MATRIX_COUNT] = {0};
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = 0; j < IG_MATRIX_COUNT; ++j) {
            if (j == IG_WO || l->matrix[j] == NULL) continue;
            projected[j] = (GLLMInklingView){batch->output[j], (NSUInteger)i * l->matrix[j]->rows * sizeof(float)};
        }
        gllm_ig_conv_kv(e, g, l, s, state, pos+i, projected);
    }
    for (uint32_t j = 0; j < IG_MATRIX_COUNT; ++j) projected[j].offset = 0;
    gllm_ig_attention_rows(e, g, l, s, state, pos, count, taus, projected, (GLLMInklingView){batch->attention, 0});
    gllm_ig_batch_projection(e, l->matrix[IG_WO], l->type[IG_WO], batch->attention, batch->output[IG_WO], count);
    gllm_ig_barrier(e);

    uint32_t prev_blocks = *blocks;
    for (uint32_t i = 0; i < count; ++i) {
        GLLMInklingGraph *slot = &slots[i];
        *blocks = prev_blocks;
        NSUInteger offset = (NSUInteger)i * dim * sizeof(float);
        GLLMInklingView post = {batch->output[IG_WO], offset};
        if (group_moe) {
            gllm_ig_prepare_ffn(e, slot, l, s, state, physical, pos+i, slot->blocks[bank], blocks, controlled, post,
                (GLLMInklingView){batch->inputs[0], offset});
        } else if (!gllm_ig_finish_visit(e, slot, l, s, state, physical, pos+i, slot->blocks[bank], blocks, controlled, post)) {
            return false;
        }
    }
    if (group_moe) {
        // Attention no longer needs the staged inputs. Reuse two of those
        // slabs for normalized MoE input and the per-token reduction.
        if (!gllm_inkling_graph_moe_encode_rows(e, l->moe, batch->moe, batch->inputs[0], 0, batch->inputs[1], 0, count)) return false;
        for (uint32_t i = 0; i < count; ++i) {
            GLLMInklingView ffn = {batch->inputs[1], (NSUInteger)i * dim * sizeof(float)};
            gllm_ig_apply_ffn(e, &slots[i], l, s, state, pos+i, ffn);
        }
    }
    return true;
}

static bool gllm_ig_encode_prefill_batch(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphState *s,
    uint32_t pos, uint32_t count, const float *taus, bool finish, bool head, bool group_moe) {
    GLLMInklingGraphConfig c = g->cfg;
    GLLMInklingGraph slots[GLLM_INKLING_PREFILL_CHUNK];
    for (uint32_t i = 0; i < count; ++i) {
        const GLLMInklingPromptSlot *scratch = &g->batch->slot[i];
        slots[i] = *g;
        slots[i].cur = scratch->cur;
        slots[i].prelude = scratch->prelude;
        slots[i].prior = scratch->prior;
        slots[i].messages[3] = scratch->ffn_message;
        slots[i].blocks[0] = scratch->blocks[0];
        slots[i].blocks[1] = scratch->blocks[1];
        gllm_ig_vec_from(e, slots[i].cur, g->prompt, (NSUInteger)i*c.dim*sizeof(float), c.dim, false);
    }
    gllm_ig_barrier(e);

    uint32_t visit = 0, blocks = 0, bank = 0;
    for (uint32_t i = 0; i < c.loop_start; ++i) {
        if (!gllm_ig_batch_visit(e, slots, s, i, visit++, pos, count, taus, bank, &blocks, false, 0, 0, group_moe)) return false;
    }
    for (uint32_t i = 0; i < count; ++i) gllm_ig_vec(e, slots[i].prelude, slots[i].cur, c.dim, false);
    gllm_ig_barrier(e);
    const uint32_t prelude_count = blocks, first = prelude_count+1;
    for (uint32_t pass = 0; pass < c.loop_count; ++pass) {
        uint32_t previous_count = 0;
        if (pass > 0) {
            previous_count = blocks - first;
            bank = 1-bank;
            for (uint32_t i = 0; i < count; ++i) {
                GLLMInklingGraph *slot = &slots[i];
                gllm_ig_rms(e, slot->cur, nil, 0, slot->prior, 0, c.dim, 1e-6f);
                if (prelude_count != 0) gllm_ig_vec(e, slot->blocks[bank], slot->blocks[1-bank], prelude_count*c.dim, false);
            }
            gllm_ig_barrier(e);
            for (uint32_t i = 0; i < count; ++i) gllm_ig_vec(e, slots[i].cur, slots[i].prelude, c.dim, false);
            gllm_ig_barrier(e);
            blocks = prelude_count;
        }
        for (uint32_t i = c.loop_start; i < c.loop_end; ++i) {
            if (!gllm_ig_batch_visit(e, slots, s, i, visit++, pos, count, taus, bank, &blocks, pass > 0, first, previous_count, group_moe)) return false;
        }
    }
    for (uint32_t i = c.loop_end; i < c.layers; ++i) {
        if (!gllm_ig_batch_visit(e, slots, s, i, visit++, pos, count, taus, bank, &blocks, false, 0, 0, group_moe)) return false;
    }
    return !finish || gllm_ig_finish(e, &slots[count-1], bank, blocks, head);
}
