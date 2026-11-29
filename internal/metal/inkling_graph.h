// Inkling's recurrent state is indexed by logical visits. Physical layers,
// including all packed weight buffers, are shared across loop passes.
enum {
    IG_QCLIP, IG_RELCLIP, IG_BIAS, IG_KCONV, IG_VCONV, IG_POSTCONV, IG_FFNCONV,
    IG_QNORM, IG_KNORM, IG_VNORM, IG_ATTN_QUERY, IG_FFN_NORM, IG_FFN_QUERY, IG_LOOP_QUERY,
    IG_VECTOR_COUNT,
};
enum { IG_Q, IG_K, IG_V, IG_REL, IG_SINK, IG_GATE, IG_WO, IG_KPROJ, IG_VPROJ, IG_MATRIX_COUNT };
enum { IG_F32, IG_RMS, IG_MIX, IG_CONTROL, IG_VECTOR, IG_CONV, IG_QKV, IG_ATTN, IG_PIPE_COUNT };
enum { GLLM_INKLING_PREFILL_CHUNK = 4 };

typedef struct {
    uint32_t dim, heads, kv_heads, head_dim, rel_dim, conv_width, window;
    uint32_t layers, loop_start, loop_end, loop_count, block_size, hidden, experts, top_k, vocab;
    float epsilon, qk_clip, rel_clip;
} GLLMInklingGraphConfig;

typedef struct {
    GLLMMetalWeight *matrix[IG_MATRIX_COUNT], *control[12];
    uint32_t type[IG_MATRIX_COUNT], offset[IG_VECTOR_COUNT], extent;
    bool local;
    id<MTLBuffer> vectors;
    GLLMInklingGraphMoE *moe;
} GLLMInklingGraphLayer;

typedef struct {
    GLLMInklingGraphConfig cfg;
    GLLMInklingGraphLayer *layer;
    uint32_t count, block_count;
    GLLMMetalWeight *head;
    uint32_t head_type;
    id<MTLBuffer> final_weights;
    id<MTLBuffer> cur, norm, prelude, prior, blocks[2], inputs[3], messages[4], pair, attn, ffn, hidden, prompt;
    GLLMInklingGraphMoEScratch *moe;
} GLLMInklingGraph;

typedef struct {
    uint32_t rows;
    NSUInteger kv, conv;
} GLLMInklingGraphVisit;

typedef struct {
    id<MTLBuffer> key, value, conv;
    uint32_t next, length, kv_width, history;
    GLLMInklingGraphVisit *visits;
} GLLMInklingGraphState;

static id<MTLComputePipelineState> gllm_ig_pipe[IG_PIPE_COUNT];

static bool gllm_ig_init(const char *source) {
    @autoreleasepool {
        if (!gllm_metal_init()) return false;
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [options setFastMathEnabled:NO];
        #pragma clang diagnostic pop
        id<MTLLibrary> lib = [gllm_device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        [options release];
        if (lib == nil) {
            gllm_set_error(@"failed to compile resident Inkling graph", error);
            return false;
        }
        NSString *names[] = {@"inkling_graph_f32", @"inkling_graph_rms", @"inkling_graph_mix",
            @"inkling_graph_control_update", @"inkling_graph_vector", @"inkling_graph_conv",
            @"inkling_graph_qkv", @"inkling_graph_attention"};
        for (int i = 0; i < IG_PIPE_COUNT; i++) {
            id<MTLFunction> function = [lib newFunctionWithName:names[i]];
            if (function != nil) gllm_ig_pipe[i] = [gllm_device newComputePipelineStateWithFunction:function error:&error];
            [function release];
            if ([gllm_ig_pipe[i] threadExecutionWidth] != 32 || [gllm_ig_pipe[i] maxTotalThreadsPerThreadgroup] < 128) {
                for (int j = 0; j <= i; ++j) {
                    [gllm_ig_pipe[j] release];
                    gllm_ig_pipe[j] = nil;
                }
                [lib release];
                gllm_set_error(@"failed to initialize resident Inkling graph", error);
                return false;
            }
        }
        [lib release];
        return true;
    }
}

static id<MTLBuffer> gllm_ig_buffer(NSUInteger count) {
    return [gllm_device newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
}

static void gllm_ig_release(void *handle) {
    GLLMInklingGraph *g = handle;
    if (g == NULL) return;
    if (g->layer != NULL) {
        for (uint32_t i = 0; i < g->cfg.layers; i++) {
            [g->layer[i].vectors release];
            gllm_inkling_graph_moe_release(g->layer[i].moe);
        }
    }
    free(g->layer);
    [g->final_weights release];
    [g->cur release]; [g->norm release]; [g->prelude release]; [g->prior release];
    [g->blocks[0] release]; [g->blocks[1] release];
    for (int i = 0; i < 3; i++) [g->inputs[i] release];
    for (int i = 0; i < 4; i++) [g->messages[i] release];
    [g->pair release]; [g->attn release]; [g->ffn release]; [g->hidden release];
    [g->prompt release];
    gllm_inkling_graph_moe_scratch_release(g->moe);
    free(g);
}

static void *gllm_ig_new(const GLLMInklingGraphConfig *cfg, void *head,
    uint32_t head_type, const float *final_weights) {
    @autoreleasepool {
        GLLMInklingGraph *g = calloc(1, sizeof(*g));
        if (g == NULL) return NULL;
        g->cfg = *cfg;
        g->head = head;
        g->head_type = head_type;
        uint32_t dim = cfg->dim;
        g->count = cfg->layers + (cfg->loop_count - 1) * (cfg->loop_end - cfg->loop_start);
        g->block_count = (cfg->layers + cfg->block_size - 1) / cfg->block_size;
        g->layer = calloc(cfg->layers, sizeof(*g->layer));
        g->final_weights = [gllm_device newBufferWithBytes:final_weights length:2 * (NSUInteger)dim * sizeof(float)
            options:MTLResourceStorageModeShared];
        g->cur = gllm_ig_buffer(dim); g->norm = gllm_ig_buffer(dim);
        g->prelude = gllm_ig_buffer(dim); g->prior = gllm_ig_buffer(dim);
        for (int i = 0; i < 2; i++) g->blocks[i] = gllm_ig_buffer((NSUInteger)dim * g->block_count);
        for (int i = 0; i < 3; i++) g->inputs[i] = gllm_ig_buffer(dim);
        for (int i = 0; i < 4; i++) g->messages[i] = gllm_ig_buffer(dim);
        g->pair = gllm_ig_buffer(2 * dim);
        g->attn = gllm_ig_buffer(cfg->heads * cfg->head_dim);
        g->ffn = gllm_ig_buffer(dim);
        g->hidden = gllm_ig_buffer(dim);
        g->prompt = gllm_ig_buffer((NSUInteger)dim * GLLM_INKLING_PREFILL_CHUNK);
        g->moe = gllm_inkling_graph_moe_scratch_new(dim, cfg->hidden, cfg->experts, cfg->top_k);
        id<MTLBuffer> buffers[] = {g->final_weights, g->cur, g->norm, g->prelude, g->prior,
            g->blocks[0], g->blocks[1], g->inputs[0], g->inputs[1], g->inputs[2],
            g->messages[0], g->messages[1], g->messages[2], g->messages[3],
            g->pair, g->attn, g->ffn, g->hidden, g->prompt};
        bool ok = g->layer != NULL && g->moe != NULL;
        for (NSUInteger i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++) ok &= buffers[i] != nil;
        if (!ok) {
            gllm_ig_release(g);
            return NULL;
        }
        return g;
    }
}

static bool gllm_ig_layer(void *handle, uint32_t index, const void *const *matrix,
    const uint32_t *types, const void *const *control, bool local, uint32_t extent,
    const float *vectors, size_t vector_count, const uint32_t *offset,
    void *experts, const float *router, const float *correction, const float *gate_scale,
    const float *down_scale, float scale) {
    @autoreleasepool {
        GLLMInklingGraph *g = handle;
        GLLMInklingGraphLayer *l = &g->layer[index];
        id<MTLBuffer> constants = [gllm_device newBufferWithBytes:vectors length:vector_count * sizeof(float)
            options:MTLResourceStorageModeShared];
        GLLMInklingGraphMoE *moe = gllm_inkling_graph_moe_new(experts, router, correction, gate_scale, down_scale, g->cfg.top_k, scale);
        if (constants == nil || moe == NULL) {
            [constants release];
            gllm_inkling_graph_moe_release(moe);
            return false;
        }
        memcpy(l->matrix, matrix, sizeof(l->matrix));
        memcpy(l->control, control, sizeof(l->control));
        memcpy(l->type, types, sizeof(l->type));
        memcpy(l->offset, offset, sizeof(l->offset));
        l->local = local;
        l->extent = extent;
        l->vectors = constants;
        l->moe = moe;
        return true;
    }
}

static void *gllm_ig_f32_weight(const void *data, size_t length, uint32_t rows, uint32_t cols, bool borrow) {
    @autoreleasepool {
        GLLMMetalWeight *w = calloc(1, sizeof(*w));
        if (w == NULL) return NULL;
        w->rows = rows;
        w->cols = cols;
        w->row_bytes = cols * sizeof(float);
        w->weights = gllm_metal_new_weight_buffer(data, length, borrow, &w->weight_offset);
        w->out = gllm_ig_buffer(rows);
        if (w->weights == nil || w->out == nil) {
            gllm_metal_release_weight(w);
            return NULL;
        }
        return w;
    }
}

static void gllm_ig_state_release(void *handle) {
    GLLMInklingGraphState *s = handle;
    if (s == NULL) return;
    [s->key release]; [s->value release]; [s->conv release];
    free(s->visits);
    free(s);
}

static void *gllm_ig_state_new(void *handle, uint32_t length, uint32_t next) {
    @autoreleasepool {
        GLLMInklingGraph *g = handle;
        GLLMInklingGraphState *s = calloc(1, sizeof(*s));
        if (s == NULL) return NULL;
        s->visits = calloc(g->count, sizeof(*s->visits));
        if (s->visits == NULL) {
            gllm_ig_state_release(s);
            return NULL;
        }
        GLLMInklingGraphConfig c = g->cfg;
        s->next = next;
        s->length = length;
        s->kv_width = c.kv_heads * c.head_dim;
        s->history = 2 * (s->kv_width + c.dim) * (c.conv_width - 1);
        uint32_t loop_visits = c.loop_count * (c.loop_end - c.loop_start);
        NSUInteger total = 0;
        for (uint32_t i = 0; i < g->count; i++) {
            uint32_t layer = i < c.loop_start ? i : i < c.loop_start + loop_visits ?
                c.loop_start + (i - c.loop_start) % (c.loop_end - c.loop_start) : c.loop_end + i - c.loop_start - loop_visits;
            uint32_t rows = g->layer[layer].local ? MIN(length, c.window) : length;
            s->visits[i] = (GLLMInklingGraphVisit){rows, total, (NSUInteger)i * s->history};
            total += (NSUInteger)rows * s->kv_width;
        }
        NSUInteger history = (NSUInteger)s->history * g->count;
        // Bound duplicate request storage on unified memory. Larger requests
        // keep the existing demand-grown cache on the CPU.
        if (2 * total + history <= (768u << 20) / sizeof(float)) {
            s->key = gllm_ig_buffer(total);
            s->value = gllm_ig_buffer(total);
            s->conv = gllm_ig_buffer(history);
        }
        if (s->key == nil || s->value == nil || s->conv == nil) {
            gllm_ig_state_release(s);
            return NULL;
        }
        return s;
    }
}

static bool gllm_ig_upload(void *handle, uint32_t visit, const float *key, const float *value,
    uint32_t source_rows, const float *conv, uint32_t history) {
    GLLMInklingGraphState *s = handle;
    GLLMInklingGraphVisit v = s->visits[visit];
    uint32_t count = MIN(s->next, v.rows), width = s->kv_width;
    if (source_rows < count || history != s->history) return false;
    float *k = (float *)[s->key contents] + v.kv;
    float *values = (float *)[s->value contents] + v.kv;
    for (uint32_t pos = s->next - count; pos < s->next; pos++) {
        NSUInteger from = (NSUInteger)(pos % source_rows) * width, to = (NSUInteger)(pos % v.rows) * width;
        memcpy(k + to, key + from, width * sizeof(float));
        memcpy(values + to, value + from, width * sizeof(float));
    }
    memcpy((float *)[s->conv contents] + v.conv, conv, history * sizeof(float));
    return true;
}

static void gllm_ig_barrier(id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void gllm_ig_groups(id<MTLComputeCommandEncoder> enc, NSUInteger groups, NSUInteger width) {
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

static void gllm_ig_vec_from(id<MTLComputeCommandEncoder> e, id<MTLBuffer> dst, id<MTLBuffer> src,
        NSUInteger source_offset, uint32_t n, bool add) {
    uint32_t p[] = {n, add};
    [e setComputePipelineState:gllm_ig_pipe[IG_VECTOR]];
    [e setBuffer:dst offset:0 atIndex:0]; [e setBuffer:src offset:source_offset atIndex:1];
    [e setBytes:p length:sizeof(p) atIndex:2];
    gllm_ig_groups(e, (n+127)/128, 128);
}

static void gllm_ig_vec(id<MTLComputeCommandEncoder> e, id<MTLBuffer> dst, id<MTLBuffer> src, uint32_t n, bool add) {
    gllm_ig_vec_from(e, dst, src, 0, n, add);
}

static void gllm_ig_rms(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> weights, uint32_t weight_offset,
    id<MTLBuffer> out, NSUInteger out_offset, uint32_t dim, float epsilon) {
    struct { uint32_t width, weighted; float epsilon; } p = {dim, weights != nil, epsilon};
    [e setComputePipelineState:gllm_ig_pipe[IG_RMS]];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:weights ?: x offset:weight_offset * sizeof(float) atIndex:1];
    [e setBuffer:out offset:out_offset * sizeof(float) atIndex:2];
    [e setBytes:&p length:sizeof(p) atIndex:3];
    gllm_ig_groups(e, 1, 128);
}

static void gllm_ig_mix(id<MTLComputeCommandEncoder> e, id<MTLBuffer> blocks, uint32_t first, uint32_t count,
    id<MTLBuffer> cur, id<MTLBuffer> vectors, uint32_t query, id<MTLBuffer> out, uint32_t dim) {
    uint32_t p[] = {dim, count};
    [e setComputePipelineState:gllm_ig_pipe[IG_MIX]];
    [e setBuffer:blocks offset:(NSUInteger)first * dim * sizeof(float) atIndex:0];
    [e setBuffer:cur offset:0 atIndex:1];
    [e setBuffer:vectors offset:query * sizeof(float) atIndex:2];
    [e setBuffer:out offset:0 atIndex:3];
    [e setBytes:p length:sizeof(p) atIndex:4];
    gllm_ig_groups(e, 1, 128);
}

static bool gllm_ig_project(id<MTLComputeCommandEncoder> e, GLLMMetalWeight *w, uint32_t type, id<MTLBuffer> x) {
    switch (type) {
    case 0: {
        uint32_t p[] = {w->rows, w->cols};
        [e setComputePipelineState:gllm_ig_pipe[IG_F32]];
        [e setBuffer:w->weights offset:w->weight_offset atIndex:0];
        [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:w->out offset:0 atIndex:2];
        [e setBytes:p length:sizeof(p) atIndex:3];
        gllm_ig_groups(e, (w->rows+3)/4, 128);
        return true;
    }
    case 8: gllm_metal_encode_q8_0_to(e, w, x, w->out, 1); return true;
    case 12: gllm_metal_encode_q4k(e, w, x, 4); return true;
    case 13: gllm_metal_encode_q5k(e, w, x); return true;
    case 14: gllm_metal_encode_q6k(e, w, x, 4); return true;
    case 30: return gllm_metal_encode_bf16_head(e, w, x, w->out);
    default: return false;
    }
}

static void gllm_ig_control(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    uint32_t slot, id<MTLBuffer> x) {
    uint32_t dim = g->cfg.dim;
    GLLMMetalWeight *down = l->control[3*slot], *gain = l->control[3*slot+1], *forget = l->control[3*slot+2];
    id<MTLBuffer> msg = g->messages[slot];
    gllm_ig_rms(e, x, nil, 0, g->pair, 0, dim, 1e-6f);
    gllm_ig_rms(e, msg, nil, 0, g->pair, dim, dim, 1e-6f);
    gllm_ig_barrier(e);
    gllm_ig_project(e, down, 0, g->pair);
    gllm_ig_barrier(e);
    uint32_t p[] = {dim, down->rows};
    [e setComputePipelineState:gllm_ig_pipe[IG_CONTROL]];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:msg offset:0 atIndex:1];
    [e setBuffer:down->out offset:0 atIndex:2];
    [e setBuffer:gain->weights offset:gain->weight_offset atIndex:3];
    [e setBuffer:forget->weights offset:forget->weight_offset atIndex:4];
    [e setBytes:p length:sizeof(p) atIndex:5];
    gllm_ig_groups(e, (dim+3)/4, 128);
    gllm_ig_barrier(e);
}

static void gllm_ig_conv(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    id<MTLBuffer> x, uint32_t weights, id<MTLBuffer> dynamic, id<MTLBuffer> history,
    NSUInteger offset, uint32_t width, uint32_t pos) {
    uint32_t p[] = {width, g->cfg.conv_width, g->cfg.head_dim, pos, dynamic != nil};
    [e setComputePipelineState:gllm_ig_pipe[IG_CONV]];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:l->vectors offset:l->offset[weights]*sizeof(float) atIndex:1];
    [e setBuffer:dynamic ?: x offset:0 atIndex:2];
    [e setBuffer:history offset:offset*sizeof(float) atIndex:3];
    [e setBytes:p length:sizeof(p) atIndex:4];
    gllm_ig_groups(e, (width+127)/128, 128);
}

typedef struct {
    uint32_t heads, kv_heads, head_dim, rel_dim, pos, rows, window, extent;
    float qk_clip, rel_clip, tau, epsilon;
} GLLMInklingGraphAttentionParams;

static bool gllm_ig_attention(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingGraphState *s, GLLMInklingGraphVisit v, uint32_t pos, float tau, bool shared) {
    id<MTLBuffer> query = g->inputs[0], key = shared ? query : g->inputs[1], value = shared ? query : g->inputs[2];
    id<MTLBuffer> inputs[] = {query, key, value, query, query, query};
    for (uint32_t i = 0; i <= IG_GATE; ++i) {
        if (!gllm_ig_project(e, l->matrix[i], l->type[i], inputs[i])) return false;
    }
    id<MTLBuffer> taps_k = nil, taps_v = nil;
    if (!l->local) {
        if (!gllm_ig_project(e, l->matrix[IG_KPROJ], l->type[IG_KPROJ], key) ||
            !gllm_ig_project(e, l->matrix[IG_VPROJ], l->type[IG_VPROJ], value)) return false;
        taps_k = l->matrix[IG_KPROJ]->out;
        taps_v = l->matrix[IG_VPROJ]->out;
    }
    gllm_ig_barrier(e);

    GLLMInklingGraphConfig c = g->cfg;
    id<MTLBuffer> q = l->matrix[IG_Q]->out, k = l->matrix[IG_K]->out, vv = l->matrix[IG_V]->out;
    id<MTLBuffer> rel = l->matrix[IG_REL]->out;
    gllm_ig_conv(e, g, l, k, IG_KCONV, taps_k, s->conv, v.conv, s->kv_width, pos);
    gllm_ig_conv(e, g, l, vv, IG_VCONV, taps_v, s->conv, v.conv + s->kv_width*(c.conv_width-1), s->kv_width, pos);
    gllm_ig_barrier(e);

    GLLMInklingGraphAttentionParams p = {c.heads, c.kv_heads, c.head_dim, c.rel_dim, pos, v.rows, v.rows, l->extent,
        c.qk_clip, c.rel_clip, l->local ? 1.0f : tau, c.epsilon};
    [e setComputePipelineState:gllm_ig_pipe[IG_QKV]];
    [e setBuffer:q offset:0 atIndex:0]; [e setBuffer:k offset:0 atIndex:1]; [e setBuffer:vv offset:0 atIndex:2];
    [e setBuffer:rel offset:0 atIndex:3];
    [e setBuffer:l->vectors offset:l->offset[IG_QCLIP]*sizeof(float) atIndex:4];
    [e setBuffer:l->vectors offset:l->offset[IG_RELCLIP]*sizeof(float) atIndex:5];
    [e setBuffer:s->key offset:v.kv*sizeof(float) atIndex:6]; [e setBuffer:s->value offset:v.kv*sizeof(float) atIndex:7];
    [e setBytes:&p length:sizeof(p) atIndex:8];
    gllm_ig_groups(e, 2*(c.heads+c.kv_heads), 32);
    gllm_ig_barrier(e);

    [e setComputePipelineState:gllm_ig_pipe[IG_ATTN]];
    [e setBuffer:q offset:0 atIndex:0]; [e setBuffer:rel offset:0 atIndex:1];
    [e setBuffer:l->vectors offset:l->offset[IG_BIAS]*sizeof(float) atIndex:2];
    [e setBuffer:l->matrix[IG_SINK]->out offset:0 atIndex:3];
    [e setBuffer:l->matrix[IG_GATE]->out offset:0 atIndex:4];
    [e setBuffer:s->key offset:v.kv*sizeof(float) atIndex:5]; [e setBuffer:s->value offset:v.kv*sizeof(float) atIndex:6];
    [e setBuffer:g->attn offset:0 atIndex:7];
    [e setBytes:&p length:sizeof(p) atIndex:8];
    gllm_ig_groups(e, c.heads, 32);
    gllm_ig_barrier(e);
    return gllm_ig_project(e, l->matrix[IG_WO], l->type[IG_WO], g->attn);
}

static bool gllm_ig_visit(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphState *s,
    uint32_t physical, uint32_t visit, uint32_t pos, float tau, id<MTLBuffer> blocks, uint32_t *count,
    id<MTLBuffer> prior_blocks, uint32_t prior_first, uint32_t prior_count) {
    GLLMInklingGraphLayer *l = &g->layer[physical];
    GLLMInklingGraphConfig c = g->cfg;
    uint32_t dim = c.dim;
    bool controlled = prior_blocks != nil;
    bool shared = l->local && !controlled;
    if (controlled) {
        for (uint32_t i = 0; i < 4; i++) {
            gllm_ig_mix(e, prior_blocks, prior_count == 0 ? 0 : prior_first, prior_count,
                g->prior, l->vectors, l->offset[IG_LOOP_QUERY]+i*dim, g->messages[i], dim);
        }
    }
    if (l->offset[IG_ATTN_QUERY] != UINT32_MAX) {
        gllm_ig_rms(e, g->cur, nil, 0, g->norm, 0, dim, 1e-6f);
        gllm_ig_barrier(e);
        for (uint32_t i = 0; i < (l->local ? 1u : 3u); i++) {
            gllm_ig_mix(e, blocks, 0, *count, g->norm, l->vectors, l->offset[IG_ATTN_QUERY]+i*dim, g->inputs[i], dim);
        }
        if (l->local && controlled) {
            gllm_ig_barrier(e);
            for (int i = 1; i < 3; i++) gllm_ig_vec(e, g->inputs[i], g->inputs[0], dim, false);
        }
    } else {
        for (int i = 0; i < (shared ? 1 : 3); i++) gllm_ig_vec(e, g->inputs[i], g->cur, dim, false);
    }
    gllm_ig_barrier(e);
    for (uint32_t i = 0; i < (shared ? 1u : 3u); i++) {
        if (controlled) gllm_ig_control(e, g, l, i, g->inputs[i]);
        gllm_ig_rms(e, g->inputs[i], l->vectors, l->offset[IG_QNORM+i], g->inputs[i], 0, dim, c.epsilon);
    }
    gllm_ig_barrier(e);

    GLLMInklingGraphVisit v = s->visits[visit];
    if (!gllm_ig_attention(e, g, l, s, v, pos, tau, shared)) return false;
    gllm_ig_barrier(e);
    id<MTLBuffer> post = l->matrix[IG_WO]->out;
    NSUInteger post_history = v.conv + 2*s->kv_width*(c.conv_width-1);
    gllm_ig_conv(e, g, l, post, IG_POSTCONV, nil, s->conv, post_history, dim, pos);
    bool new_block = physical % c.block_size == 0;
    if (new_block) gllm_ig_rms(e, g->cur, nil, 0, blocks, (*count)++ * (NSUInteger)dim, dim, 1e-6f);
    gllm_ig_barrier(e);
    gllm_ig_vec(e, g->cur, post, dim, !new_block);
    gllm_ig_barrier(e);

    gllm_ig_rms(e, g->cur, nil, 0, g->norm, 0, dim, 1e-6f);
    gllm_ig_barrier(e);
    id<MTLBuffer> ffn = g->inputs[0];
    gllm_ig_mix(e, blocks, 0, *count, g->norm, l->vectors, l->offset[IG_FFN_QUERY], ffn, dim);
    gllm_ig_barrier(e);
    if (controlled) gllm_ig_control(e, g, l, 3, ffn);
    gllm_ig_rms(e, ffn, l->vectors, l->offset[IG_FFN_NORM], ffn, 0, dim, c.epsilon);
    gllm_ig_barrier(e);
    if (!gllm_inkling_graph_moe_encode(e, l->moe, g->moe, ffn, 0, g->ffn, 0)) return false;
    gllm_ig_conv(e, g, l, g->ffn, IG_FFNCONV, nil, s->conv, post_history+dim*(c.conv_width-1), dim, pos);
    gllm_ig_barrier(e);
    gllm_ig_vec(e, g->cur, g->ffn, dim, true);
    gllm_ig_barrier(e);
    return true;
}

static bool gllm_ig_encode(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphState *s,
    uint32_t pos, float tau, bool finish, bool head) {
    GLLMInklingGraphConfig c = g->cfg;
    uint32_t visit = 0, count = 0, bank = 0;
    for (uint32_t i = 0; i < c.loop_start; i++) {
        if (!gllm_ig_visit(e, g, s, i, visit++, pos, tau, g->blocks[bank], &count, nil, 0, 0)) return false;
    }
    gllm_ig_vec(e, g->prelude, g->cur, c.dim, false);
    gllm_ig_barrier(e);
    uint32_t prelude_count = count;
    for (uint32_t pass = 0; pass < c.loop_count; pass++) {
        id<MTLBuffer> prev = nil;
        uint32_t previous_count = 0, first = prelude_count+1;
        if (pass > 0) {
            previous_count = count - first;
            prev = g->blocks[bank];
            bank = 1-bank;
            gllm_ig_rms(e, g->cur, nil, 0, g->prior, 0, c.dim, 1e-6f);
            if (prelude_count != 0) gllm_ig_vec(e, g->blocks[bank], prev, prelude_count*c.dim, false);
            gllm_ig_barrier(e);
            gllm_ig_vec(e, g->cur, g->prelude, c.dim, false);
            gllm_ig_barrier(e);
            count = prelude_count;
        }
        for (uint32_t i = c.loop_start; i < c.loop_end; i++) {
            if (!gllm_ig_visit(e, g, s, i, visit++, pos, tau, g->blocks[bank], &count, prev, first, previous_count)) return false;
        }
    }
    for (uint32_t i = c.loop_end; i < c.layers; i++) {
        if (!gllm_ig_visit(e, g, s, i, visit++, pos, tau, g->blocks[bank], &count, nil, 0, 0)) return false;
    }
    if (!finish) return true;
    gllm_ig_rms(e, g->cur, nil, 0, g->norm, 0, c.dim, 1e-6f);
    gllm_ig_barrier(e);
    gllm_ig_mix(e, g->blocks[bank], 0, count, g->norm, g->final_weights, c.dim, g->inputs[0], c.dim);
    gllm_ig_barrier(e);
    gllm_ig_rms(e, g->inputs[0], g->final_weights, 0, g->hidden, 0, c.dim, c.epsilon);
    gllm_ig_barrier(e);
    return !head || gllm_ig_project(e, g->head, g->head_type, g->hidden);
}

static bool gllm_ig_step(void *graph, void *state, uint32_t pos, float tau, const float *embedding, float *logits) {
    @autoreleasepool {
        GLLMInklingGraph *g = graph;
        GLLMInklingGraphState *s = state;
        if (pos != s->next || pos >= s->length) return false;
        @synchronized(gllm_queue) {
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            // Independent projections between explicit buffer barriers can
            // occupy the device together.
            id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (encoder == nil) return false;
            memcpy([g->cur contents], embedding, g->cfg.dim * sizeof(float));
            bool encoded = gllm_ig_encode(encoder, g, s, pos, tau, true, true);
            [encoder endEncoding];
            if (!encoded) return false;
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                gllm_set_error(@"resident Inkling decode failed", [cb error]);
                return false;
            }
            memcpy(logits, [g->head->out contents], g->cfg.vocab * sizeof(float));
            s->next++;
            return true;
        }
    }
}

static bool gllm_ig_prefill(void *graph, void *state, uint32_t pos, uint32_t count,
        const float *taus, const float *embeddings, float *logits, float *hidden) {
    @autoreleasepool {
        GLLMInklingGraph *g = graph;
        GLLMInklingGraphState *s = state;
        @synchronized(gllm_queue) {
            if (pos != s->next || pos >= s->length || count == 0 || count > GLLM_INKLING_PREFILL_CHUNK || count > s->length - pos) return false;
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (encoder == nil) return false;
            NSUInteger row = (NSUInteger)g->cfg.dim * sizeof(float);
            memcpy([g->prompt contents], embeddings, count * row);
            bool encoded = true;
            for (uint32_t i = 0; i < count && encoded; ++i) {
                gllm_ig_vec_from(encoder, g->cur, g->prompt, i * row, g->cfg.dim, false);
                gllm_ig_barrier(encoder);
                bool finish = i + 1 == count && (logits != NULL || hidden != NULL);
                encoded = gllm_ig_encode(encoder, g, s, pos + i, taus[i], finish, finish && logits != NULL);
            }
            [encoder endEncoding];
            if (!encoded) return false;
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                gllm_set_error(@"resident Inkling prefill failed", [cb error]);
                return false;
            }
            if (logits != NULL) memcpy(logits, [g->head->out contents], g->cfg.vocab * sizeof(float));
            if (hidden != NULL) memcpy(hidden, [g->hidden contents], row);
            s->next += count;
            return true;
        }
    }
}
