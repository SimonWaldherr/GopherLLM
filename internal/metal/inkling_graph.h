// Inkling's recurrent state is indexed by logical visits. Physical layers,
// including all packed weight buffers, are shared across loop passes.
enum {
    IG_QCLIP, IG_RELCLIP, IG_BIAS, IG_KCONV, IG_VCONV, IG_POSTCONV, IG_FFNCONV,
    IG_QNORM, IG_KNORM, IG_VNORM, IG_ATTN_QUERY, IG_FFN_NORM, IG_FFN_QUERY, IG_LOOP_QUERY,
    IG_VECTOR_COUNT,
};
enum { IG_Q, IG_K, IG_V, IG_REL, IG_SINK, IG_GATE, IG_WO, IG_KPROJ, IG_VPROJ, IG_MATRIX_COUNT };
enum {
    IG_F32, IG_F32_BATCH, IG_Q8_BATCH, IG_RMS, IG_MIX,
    IG_CONTROL, IG_CONTROL_PAIR, IG_CONTROL_BATCH, IG_VECTOR, IG_CONV, IG_RESIDUAL_CONV, IG_QKV,
    IG_ATTN, IG_ATTN_DEFERRED, IG_ATTN_LONG, IG_ATTN_LONG_WIDE,
    IG_ATTN_PREFILL, IG_ATTN_PREFILL_DEFERRED, IG_PIPE_COUNT,
};
enum { GLLM_IG_ATTN_PARTS = 8, GLLM_IG_ATTN_WIDE_PARTS = 16, GLLM_IG_PREFILL_ATTN_PARTS = 4, GLLM_IG_ATTN_SPLIT_MIN = 128 };
enum { GLLM_INKLING_PREFILL_CHUNK = GLLM_INKLING_GROUP_BATCH };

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
    id<MTLBuffer> cur, prelude, prior, ffn_message, blocks[2];
} GLLMInklingPromptSlot;

typedef struct {
    GLLMInklingPromptSlot slot[GLLM_INKLING_PREFILL_CHUNK];
    id<MTLBuffer> inputs[3], output[IG_MATRIX_COUNT], attention, control_message, control_pair;
    GLLMInklingGraphMoEScratch *moe;
} GLLMInklingGraphBatch;

typedef struct {
    GLLMInklingGraphConfig cfg;
    GLLMInklingGraphLayer *layer;
    uint32_t count, block_count, prefill_chunk;
    GLLMMetalWeight *head;
    uint32_t head_type;
    id<MTLBuffer> final_weights;
    id<MTLBuffer> cur, prelude, prior, blocks[2], inputs[3], messages[4], pair, attn, ffn, hidden, prompt;
    GLLMInklingGraphMoEScratch *moe;
    GLLMInklingGraphBatch *batch;
    bool batch_supported;
} GLLMInklingGraph;

typedef struct {
    id<MTLBuffer> buffer;
    NSUInteger offset;
} GLLMInklingView;

typedef struct {
    uint32_t rows;
    NSUInteger kv, conv;
} GLLMInklingGraphVisit;

typedef struct {
    id<MTLBuffer> key, value, conv;
    uint32_t next, length, kv_width, history;
    uint32_t batched_tokens, moe_batched_tokens;
    bool split_attention, split_prefill_attention, wide_attention, fixed_attention;
    bool batch_control, batch_ffn_control, parallel_control, residual_conv, batch_residual_conv, shared_group_gate, paired_group_down;
    GLLMInklingGraphVisit *visits;
} GLLMInklingGraphState;

static id<MTLComputePipelineState> gllm_ig_pipe[IG_PIPE_COUNT];
static id<MTLComputePipelineState> gllm_ig_conv_rows, gllm_ig_conv_rows_publish;

static id<MTLComputePipelineState> gllm_ig_fixed_attention[IG_PIPE_COUNT - IG_ATTN];
enum { GLLM_IG_FIXED_HEAD_DIM = 128, GLLM_IG_FIXED_REL_DIM = 16 };

static uint32_t gllm_ig_attention_parts(uint32_t pipeline) {
    switch (pipeline) {
        case IG_ATTN_LONG: return GLLM_IG_ATTN_PARTS;
        case IG_ATTN_LONG_WIDE: return GLLM_IG_ATTN_WIDE_PARTS;
        case IG_ATTN_PREFILL:
        case IG_ATTN_PREFILL_DEFERRED: return GLLM_IG_PREFILL_ATTN_PARTS;
        default: return 1;
    }
}

static id<MTLComputePipelineState> gllm_ig_new_attention_pipeline(id<MTLLibrary> lib, uint32_t pipeline, bool fixed, NSError **error) {
    bool deferred = pipeline == IG_ATTN_DEFERRED || pipeline == IG_ATTN_PREFILL_DEFERRED;
    uint32_t parts = gllm_ig_attention_parts(pipeline);
    uint32_t head_dim = fixed ? GLLM_IG_FIXED_HEAD_DIM : 0, rel_dim = fixed ? GLLM_IG_FIXED_REL_DIM : 0;
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&deferred type:MTLDataTypeBool atIndex:0];
    [constants setConstantValue:&parts type:MTLDataTypeUInt atIndex:1];
    [constants setConstantValue:&head_dim type:MTLDataTypeUInt atIndex:2];
    [constants setConstantValue:&rel_dim type:MTLDataTypeUInt atIndex:3];
    id<MTLFunction> function = [lib newFunctionWithName:@"inkling_graph_attention" constantValues:constants error:error];
    [constants release];
    id<MTLComputePipelineState> state = function == nil ? nil : [gllm_device newComputePipelineStateWithFunction:function error:error];
    [function release];
    return state;
}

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
        NSString *names[] = {@"inkling_graph_f32", @"inkling_graph_f32_batch", @"inkling_graph_q8_batch", @"inkling_graph_rms", @"inkling_graph_mix",
            @"inkling_graph_control_update", @"inkling_graph_control_pair", @"inkling_graph_control_batch",
            @"inkling_graph_vector", @"inkling_graph_conv", @"inkling_graph_residual_conv", @"inkling_graph_qkv"};
        for (int i = 0; i < IG_PIPE_COUNT; i++) {
            uint32_t parts = gllm_ig_attention_parts(i);
            if (i >= IG_ATTN) {
                gllm_ig_pipe[i] = gllm_ig_new_attention_pipeline(lib, i, false, &error);
            } else {
                id<MTLFunction> function = [lib newFunctionWithName:names[i]];
                if (function != nil) gllm_ig_pipe[i] = [gllm_device newComputePipelineStateWithFunction:function error:&error];
                [function release];
            }
            if (parts > 1 && ([gllm_ig_pipe[i] threadExecutionWidth] != 32 || [gllm_ig_pipe[i] maxTotalThreadsPerThreadgroup] < 32 * parts)) {
                [gllm_ig_pipe[i] release];
                gllm_ig_pipe[i] = nil;
                continue;
            }
            if ([gllm_ig_pipe[i] threadExecutionWidth] != 32 || [gllm_ig_pipe[i] maxTotalThreadsPerThreadgroup] < 128) {
                if (i == IG_CONTROL_PAIR || i == IG_CONTROL_BATCH || i == IG_RESIDUAL_CONV) {
                    [gllm_ig_pipe[i] release];
                    gllm_ig_pipe[i] = nil;
                    continue;
                }
                for (int j = 0; j <= i; ++j) {
                    [gllm_ig_pipe[j] release];
                    gllm_ig_pipe[j] = nil;
                }
                [lib release];
                gllm_set_error(@"failed to initialize resident Inkling graph", error);
                return false;
            }
        }
        for (int i = IG_ATTN; i < IG_PIPE_COUNT; ++i) {
            if (gllm_ig_pipe[i] == nil) continue;
            id<MTLComputePipelineState> state = gllm_ig_new_attention_pipeline(lib, i, true, NULL);
            if ([state threadExecutionWidth] == 32 && [state maxTotalThreadsPerThreadgroup] >= 32 * gllm_ig_attention_parts(i)) {
                gllm_ig_fixed_attention[i - IG_ATTN] = state;
            } else {
                [state release];
            }
        }
        NSString *conv_names[] = {@"inkling_graph_conv_rows", @"inkling_graph_conv_rows_publish"};
        id<MTLComputePipelineState> *conv_pipes[] = {&gllm_ig_conv_rows, &gllm_ig_conv_rows_publish};
        for (int i = 0; i < 2; ++i) {
            id<MTLFunction> fn = [lib newFunctionWithName:conv_names[i]];
            id<MTLComputePipelineState> pipe = fn == nil ? nil : [gllm_device newComputePipelineStateWithFunction:fn error:NULL];
            [fn release];
            if ([pipe maxTotalThreadsPerThreadgroup] >= 128) *conv_pipes[i] = pipe;
            else [pipe release];
        }
        [lib release];
        return true;
    }
}

static id<MTLBuffer> gllm_ig_buffer(NSUInteger count) {
    return [gllm_device newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
}

static void gllm_ig_batch_release(GLLMInklingGraphBatch *batch) {
    if (batch == NULL) return;
    for (uint32_t i = 0; i < GLLM_INKLING_PREFILL_CHUNK; ++i) {
        GLLMInklingPromptSlot *slot = &batch->slot[i];
        [slot->cur release]; [slot->prelude release]; [slot->prior release]; [slot->ffn_message release];
        [slot->blocks[0] release]; [slot->blocks[1] release];
    }
    for (uint32_t i = 0; i < 3; ++i) [batch->inputs[i] release];
    for (uint32_t i = 0; i < IG_MATRIX_COUNT; ++i) [batch->output[i] release];
    [batch->attention release];
    [batch->control_message release]; [batch->control_pair release];
    gllm_inkling_graph_moe_scratch_release(batch->moe);
    free(batch);
}

static void gllm_ig_batch_rows(GLLMInklingGraphConfig c, uint32_t rows[IG_MATRIX_COUNT]) {
    uint32_t q = c.heads * c.head_dim, kv = c.kv_heads * c.head_dim, taps = c.kv_heads * c.conv_width;
    uint32_t widths[IG_MATRIX_COUNT] = {q, kv, kv, c.heads * c.rel_dim, c.heads, q, c.dim, taps, taps};
    memcpy(rows, widths, sizeof(widths));
}

static NSUInteger gllm_ig_prefill_row_bytes(const GLLMInklingGraph *g) {
    uint32_t rows[IG_MATRIX_COUNT];
    gllm_ig_batch_rows(g->cfg, rows);
    NSUInteger floats = (7 + 2 * (NSUInteger)g->block_count) * g->cfg.dim + rows[IG_Q];
    for (uint32_t i = 0; i < IG_MATRIX_COUNT; ++i) floats += rows[i];
    return floats * sizeof(float);
}

static uint32_t gllm_ig_prefill_capacity(const GLLMInklingGraph *g) {
    GLLMInklingGraphConfig c = g->cfg;
    NSUInteger row_bytes = gllm_ig_prefill_row_bytes(g);
    NSUInteger threads = [gllm_inkling_group_choices maxTotalThreadsPerThreadgroup];
    for (uint32_t count = GLLM_INKLING_PREFILL_CHUNK; count > 1; count /= 2) {
        NSUInteger moe_bytes = gllm_inkling_graph_moe_scratch_bytes(c.dim, c.hidden, c.experts, c.top_k, count);
        NSUInteger sort_threads = ((c.top_k * (NSUInteger)count + 31) / 32) * 32;
        if (sort_threads <= threads && moe_bytes <= GLLM_INKLING_SCRATCH &&
            row_bytes <= (GLLM_INKLING_SCRATCH - moe_bytes) / count) return count;
    }
    return 1;
}

static uint32_t gllm_ig_prefill_chunk(void *handle) {
    return ((GLLMInklingGraph *)handle)->prefill_chunk;
}

static GLLMInklingGraphBatch *gllm_ig_batch_new(GLLMInklingGraph *g) {
    GLLMInklingGraphConfig c = g->cfg;
    uint32_t count = g->prefill_chunk, rows[IG_MATRIX_COUNT];
    gllm_ig_batch_rows(c, rows);
    GLLMInklingGraphBatch *batch = calloc(1, sizeof(*batch));
    if (batch == NULL) return NULL;
    bool ok = true;
    for (uint32_t i = 0; i < count; ++i) {
        GLLMInklingPromptSlot *slot = &batch->slot[i];
        slot->cur = gllm_ig_buffer(c.dim);
        slot->prelude = gllm_ig_buffer(c.dim);
        slot->prior = gllm_ig_buffer(c.dim);
        slot->ffn_message = gllm_ig_buffer(c.dim);
        for (uint32_t bank = 0; bank < 2; ++bank) slot->blocks[bank] = gllm_ig_buffer((NSUInteger)c.dim * g->block_count);
        ok &= slot->cur != nil && slot->prelude != nil && slot->prior != nil && slot->ffn_message != nil &&
            slot->blocks[0] != nil && slot->blocks[1] != nil;
    }
    for (uint32_t i = 0; i < 3; ++i) {
        batch->inputs[i] = gllm_ig_buffer(count * c.dim);
        ok &= batch->inputs[i] != nil;
    }
    for (uint32_t i = 0; i < IG_MATRIX_COUNT; ++i) {
        batch->output[i] = gllm_ig_buffer(count * rows[i]);
        ok &= batch->output[i] != nil;
    }
    batch->attention = gllm_ig_buffer(count * rows[IG_Q]);
    if (!ok || batch->attention == nil) {
        gllm_ig_batch_release(batch);
        return NULL;
    }
    batch->moe = gllm_inkling_graph_moe_scratch_new(c.dim, c.hidden, c.experts, c.top_k, count);
    NSUInteger control_bytes = (NSUInteger)count * c.dim * sizeof(float);
    NSUInteger used = count * gllm_ig_prefill_row_bytes(g) +
        gllm_inkling_graph_moe_scratch_bytes(c.dim, c.hidden, c.experts, c.top_k, count);
    if (c.loop_count > 1 && gllm_ig_pipe[IG_CONTROL_PAIR] != nil && gllm_ig_pipe[IG_CONTROL_BATCH] != nil &&
            used + 3 * control_bytes <= GLLM_INKLING_SCRATCH) {
        batch->control_message = [gllm_device newBufferWithLength:control_bytes options:MTLResourceStorageModePrivate];
        batch->control_pair = [gllm_device newBufferWithLength:2 * control_bytes options:MTLResourceStorageModePrivate];
    }
    return batch;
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
    [g->cur release]; [g->prelude release]; [g->prior release];
    [g->blocks[0] release]; [g->blocks[1] release];
    for (int i = 0; i < 3; i++) [g->inputs[i] release];
    for (int i = 0; i < 4; i++) [g->messages[i] release];
    [g->pair release]; [g->attn release]; [g->ffn release]; [g->hidden release];
    [g->prompt release];
    gllm_inkling_graph_moe_scratch_release(g->moe);
    gllm_ig_batch_release(g->batch);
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
        g->cur = gllm_ig_buffer(dim);
        g->prelude = gllm_ig_buffer(dim); g->prior = gllm_ig_buffer(dim);
        for (int i = 0; i < 2; i++) g->blocks[i] = gllm_ig_buffer((NSUInteger)dim * g->block_count);
        for (int i = 0; i < 3; i++) g->inputs[i] = gllm_ig_buffer(dim);
        for (int i = 0; i < 4; i++) g->messages[i] = gllm_ig_buffer(dim);
        if (cfg->loop_count > 1 && gllm_ig_pipe[IG_CONTROL_PAIR] != nil) {
            g->pair = [gllm_device newBufferWithLength:6 * (NSUInteger)dim * sizeof(float)
                options:MTLResourceStorageModePrivate];
        }
        if (g->pair == nil) g->pair = gllm_ig_buffer(2 * dim);
        g->attn = gllm_ig_buffer(cfg->heads * cfg->head_dim);
        g->ffn = gllm_ig_buffer(dim);
        g->hidden = gllm_ig_buffer(dim);
        g->prefill_chunk = gllm_ig_prefill_capacity(g);
        g->prompt = gllm_ig_buffer((NSUInteger)dim * g->prefill_chunk);
        g->moe = gllm_inkling_graph_moe_scratch_new(dim, cfg->hidden, cfg->experts, cfg->top_k, 1);
        g->batch_supported = true;
        id<MTLBuffer> buffers[] = {g->final_weights, g->cur, g->prelude, g->prior,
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
        for (uint32_t i = 0; i < IG_MATRIX_COUNT; ++i) {
            uint32_t t = types[i];
            if (l->matrix[i] != NULL && t != 0 && t != 8 && t != 12 && t != 13 && t != 14 && t != 30) g->batch_supported = false;
        }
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
        const char *no_control = getenv("GOPHERLLM_NO_INKLING_BATCH_CONTROL");
        s->batch_control = no_control == NULL || strcmp(no_control, "1") != 0;
        const char *no_ffn_control = getenv("GOPHERLLM_NO_INKLING_BATCH_FFN_CONTROL");
        s->batch_ffn_control = no_ffn_control == NULL || strcmp(no_ffn_control, "1") != 0;
        const char *no_shared_gate = getenv("GOPHERLLM_NO_INKLING_SHARED_GROUP_GATE");
        s->shared_group_gate = no_shared_gate == NULL || strcmp(no_shared_gate, "1") != 0;
        const char *no_paired_down = getenv("GOPHERLLM_NO_INKLING_PAIRED_DOWN");
        s->paired_group_down = no_paired_down == NULL || strcmp(no_paired_down, "1") != 0;
        const char *no_parallel_control = getenv("GOPHERLLM_NO_INKLING_PARALLEL_CONTROL");
        s->parallel_control = [g->pair length] >= 6 * (NSUInteger)c.dim * sizeof(float) &&
            (no_parallel_control == NULL || strcmp(no_parallel_control, "1") != 0);
        const char *no_residual_conv = getenv("GOPHERLLM_NO_INKLING_RESIDUAL_CONV");
        s->residual_conv = gllm_ig_pipe[IG_RESIDUAL_CONV] != nil &&
            (no_residual_conv == NULL || strcmp(no_residual_conv, "1") != 0);
        const char *no_batch_residual_conv = getenv("GOPHERLLM_NO_INKLING_BATCH_RESIDUAL_CONV");
        s->batch_residual_conv = s->residual_conv && c.conv_width > 1 && gllm_ig_conv_rows != nil &&
            gllm_ig_conv_rows_publish != nil &&
            (no_batch_residual_conv == NULL || strcmp(no_batch_residual_conv, "1") != 0);
        const char *no_split = getenv("GOPHERLLM_NO_INKLING_SPLIT_ATTENTION");
        s->split_attention = no_split == NULL || strcmp(no_split, "1") != 0;
        const char *decode_parts = getenv("GOPHERLLM_INKLING_DECODE_ATTN_PARTS");
        s->wide_attention = gllm_ig_pipe[IG_ATTN_LONG_WIDE] != nil &&
            GLLM_IG_ATTN_WIDE_PARTS * ((NSUInteger)c.head_dim + 2) * sizeof(float) <= [gllm_device maxThreadgroupMemoryLength] &&
            (decode_parts == NULL || strcmp(decode_parts, "8") != 0);
        const char *no_prefill_split = getenv("GOPHERLLM_NO_INKLING_PREFILL_SPLIT_ATTENTION");
        s->split_prefill_attention = no_prefill_split == NULL || strcmp(no_prefill_split, "1") != 0;
        const char *no_fixed = getenv("GOPHERLLM_NO_INKLING_FIXED_ATTENTION");
        s->fixed_attention = c.head_dim == GLLM_IG_FIXED_HEAD_DIM && c.rel_dim == GLLM_IG_FIXED_REL_DIM &&
            (no_fixed == NULL || strcmp(no_fixed, "1") != 0);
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

static void gllm_ig_vec_between(id<MTLComputeCommandEncoder> e, GLLMInklingView dst, GLLMInklingView src, uint32_t n, bool add) {
    uint32_t p[] = {n, add};
    [e setComputePipelineState:gllm_ig_pipe[IG_VECTOR]];
    [e setBuffer:dst.buffer offset:dst.offset atIndex:0]; [e setBuffer:src.buffer offset:src.offset atIndex:1];
    [e setBytes:p length:sizeof(p) atIndex:2];
    gllm_ig_groups(e, (n+127)/128, 128);
}

static void gllm_ig_vec_from(id<MTLComputeCommandEncoder> e, id<MTLBuffer> dst, id<MTLBuffer> src,
        NSUInteger source_offset, uint32_t n, bool add) {
    gllm_ig_vec_between(e, (GLLMInklingView){dst, 0}, (GLLMInklingView){src, source_offset}, n, add);
}

static void gllm_ig_vec(id<MTLComputeCommandEncoder> e, id<MTLBuffer> dst, id<MTLBuffer> src, uint32_t n, bool add) {
    gllm_ig_vec_from(e, dst, src, 0, n, add);
}

static void gllm_ig_rms_rows(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> weights, uint32_t weight_offset,
    id<MTLBuffer> out, NSUInteger out_offset, uint32_t dim, float epsilon, uint32_t rows) {
    struct { uint32_t width, weighted; float epsilon; } p = {dim, weights != nil, epsilon};
    [e setComputePipelineState:gllm_ig_pipe[IG_RMS]];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:weights ?: x offset:weight_offset * sizeof(float) atIndex:1];
    [e setBuffer:out offset:out_offset * sizeof(float) atIndex:2];
    [e setBytes:&p length:sizeof(p) atIndex:3];
    gllm_ig_groups(e, rows, 128);
}

static void gllm_ig_rms(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> weights, uint32_t weight_offset,
    id<MTLBuffer> out, NSUInteger out_offset, uint32_t dim, float epsilon) {
    gllm_ig_rms_rows(e, x, weights, weight_offset, out, out_offset, dim, epsilon, 1);
}

static void gllm_ig_mix_to(id<MTLComputeCommandEncoder> e, id<MTLBuffer> blocks, uint32_t first, uint32_t count,
    id<MTLBuffer> cur, id<MTLBuffer> vectors, uint32_t query, GLLMInklingView out, uint32_t dim, bool normalize_current) {
    uint32_t p[] = {dim, count, normalize_current};
    [e setComputePipelineState:gllm_ig_pipe[IG_MIX]];
    [e setBuffer:blocks offset:(NSUInteger)first * dim * sizeof(float) atIndex:0];
    [e setBuffer:cur offset:0 atIndex:1];
    [e setBuffer:vectors offset:query * sizeof(float) atIndex:2];
    [e setBuffer:out.buffer offset:out.offset atIndex:3];
    [e setBytes:p length:sizeof(p) atIndex:4];
    gllm_ig_groups(e, 1, 128);
}

static void gllm_ig_mix(id<MTLComputeCommandEncoder> e, id<MTLBuffer> blocks, uint32_t first, uint32_t count,
    id<MTLBuffer> cur, id<MTLBuffer> vectors, uint32_t query, id<MTLBuffer> out, uint32_t dim, bool normalize_current) {
    gllm_ig_mix_to(e, blocks, first, count, cur, vectors, query, (GLLMInklingView){out, 0}, dim, normalize_current);
}

static void gllm_ig_f32_project(id<MTLComputeCommandEncoder> e, GLLMMetalWeight *w, GLLMInklingView x) {
    uint32_t p[] = {(uint32_t)w->rows, (uint32_t)w->cols};
    [e setComputePipelineState:gllm_ig_pipe[IG_F32]];
    [e setBuffer:w->weights offset:w->weight_offset atIndex:0];
    [e setBuffer:x.buffer offset:x.offset atIndex:1]; [e setBuffer:w->out offset:0 atIndex:2];
    [e setBytes:p length:sizeof(p) atIndex:3];
    gllm_ig_groups(e, (w->rows+3)/4, 128);
}

static bool gllm_ig_project(id<MTLComputeCommandEncoder> e, GLLMMetalWeight *w, uint32_t type, id<MTLBuffer> x) {
    switch (type) {
    case 0: gllm_ig_f32_project(e, w, (GLLMInklingView){x, 0}); return true;
    case 8: gllm_metal_encode_q8_0_to(e, w, x, w->out, 1); return true;
    case 12: gllm_metal_encode_q4k(e, w, x, 4); return true;
    case 13: gllm_metal_encode_q5k(e, w, x); return true;
    case 14: gllm_metal_encode_q6k(e, w, x, 4); return true;
    case 30: return gllm_metal_encode_bf16_head(e, w, x, w->out);
    default: return false;
    }
}

static void gllm_ig_control_pair(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> message,
    GLLMInklingView pair, uint32_t dim, uint32_t count) {
    [e setComputePipelineState:gllm_ig_pipe[IG_CONTROL_PAIR]];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:message offset:0 atIndex:1];
    [e setBuffer:pair.buffer offset:pair.offset atIndex:2];
    [e setBytes:&dim length:sizeof(dim) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(2, count, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gllm_ig_control_update(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    uint32_t slot, id<MTLBuffer> x) {
    uint32_t dim = g->cfg.dim;
    GLLMMetalWeight *down = l->control[3*slot], *gain = l->control[3*slot+1], *forget = l->control[3*slot+2];
    uint32_t p[] = {dim, (uint32_t)down->rows};
    [e setComputePipelineState:gllm_ig_pipe[IG_CONTROL]];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:g->messages[slot] offset:0 atIndex:1];
    [e setBuffer:down->out offset:0 atIndex:2];
    [e setBuffer:gain->weights offset:gain->weight_offset atIndex:3];
    [e setBuffer:forget->weights offset:forget->weight_offset atIndex:4];
    [e setBytes:p length:sizeof(p) atIndex:5];
    gllm_ig_groups(e, (dim+3)/4, 128);
}

static void gllm_ig_control(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    uint32_t slot, id<MTLBuffer> x) {
    uint32_t dim = g->cfg.dim;
    gllm_ig_rms(e, x, nil, 0, g->pair, 0, dim, 1e-6f);
    gllm_ig_rms(e, g->messages[slot], nil, 0, g->pair, dim, dim, 1e-6f);
    gllm_ig_barrier(e);
    gllm_ig_f32_project(e, l->control[3*slot], (GLLMInklingView){g->pair, 0});
    gllm_ig_barrier(e);
    gllm_ig_control_update(e, g, l, slot, x);
    gllm_ig_barrier(e);
}

static bool gllm_ig_parallel_qkv_control(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l) {
    id<MTLBuffer> q = l->control[0]->out, k = l->control[3]->out, v = l->control[6]->out;
    // SetLayer permits shared weights. Their projection outputs must be
    // distinct for the three down projections to run concurrently.
    if (q == k || q == v || k == v) return false;
    uint32_t dim = g->cfg.dim;
    NSUInteger stride = 2 * (NSUInteger)dim * sizeof(float);
    for (uint32_t i = 0; i < 3; ++i) {
        gllm_ig_control_pair(e, g->inputs[i], g->messages[i], (GLLMInklingView){g->pair, i * stride}, dim, 1);
    }
    gllm_ig_barrier(e);
    for (uint32_t i = 0; i < 3; ++i) {
        gllm_ig_f32_project(e, l->control[3*i], (GLLMInklingView){g->pair, i * stride});
    }
    gllm_ig_barrier(e);
    for (uint32_t i = 0; i < 3; ++i) gllm_ig_control_update(e, g, l, i, g->inputs[i]);
    gllm_ig_barrier(e);
    return true;
}

static void gllm_ig_conv_at(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingView x, uint32_t weights, GLLMInklingView dynamic, id<MTLBuffer> history,
    NSUInteger offset, uint32_t width, uint32_t pos) {
    uint32_t p[] = {width, g->cfg.conv_width, g->cfg.head_dim, pos, dynamic.buffer != nil};
    [e setComputePipelineState:gllm_ig_pipe[IG_CONV]];
    [e setBuffer:x.buffer offset:x.offset atIndex:0];
    [e setBuffer:l->vectors offset:l->offset[weights]*sizeof(float) atIndex:1];
    [e setBuffer:dynamic.buffer ?: x.buffer offset:dynamic.buffer != nil ? dynamic.offset : x.offset atIndex:2];
    [e setBuffer:history offset:offset*sizeof(float) atIndex:3];
    [e setBytes:p length:sizeof(p) atIndex:4];
    gllm_ig_groups(e, (width+127)/128, 128);
}

static void gllm_ig_residual_conv(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingView input, uint32_t weights, id<MTLBuffer> history, NSUInteger offset, uint32_t pos, bool add) {
    uint32_t dim = g->cfg.dim;
    uint32_t p[] = {dim, g->cfg.conv_width, pos, add};
    [e setComputePipelineState:gllm_ig_pipe[IG_RESIDUAL_CONV]];
    [e setBuffer:input.buffer offset:input.offset atIndex:0];
    [e setBuffer:l->vectors offset:l->offset[weights]*sizeof(float) atIndex:1];
    [e setBuffer:g->cur offset:0 atIndex:2];
    [e setBuffer:history offset:offset*sizeof(float) atIndex:3];
    [e setBytes:p length:sizeof(p) atIndex:4];
    gllm_ig_groups(e, (dim+127)/128, 128);
}

typedef struct {
    uint32_t heads, kv_heads, head_dim, rel_dim, pos, rows, window, extent, local, defer_kv;
    float qk_clip, rel_clip, epsilon;
} GLLMInklingGraphAttentionParams;

static void gllm_ig_conv_kv(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingGraphState *s, GLLMInklingGraphVisit v, uint32_t pos, const GLLMInklingView *projected) {
    gllm_ig_conv_at(e, g, l, projected[IG_K], IG_KCONV, projected[IG_KPROJ], s->conv, v.conv, s->kv_width, pos);
    gllm_ig_conv_at(e, g, l, projected[IG_V], IG_VCONV, projected[IG_VPROJ], s->conv,
        v.conv + s->kv_width*(g->cfg.conv_width-1), s->kv_width, pos);
    gllm_ig_barrier(e);
}

static void gllm_ig_publish_rows(id<MTLComputeCommandEncoder> e, GLLMInklingGraphState *s,
    GLLMInklingGraphVisit v, uint32_t pos, uint32_t count, GLLMInklingView k, GLLMInklingView value) {
    const NSUInteger row_bytes = (NSUInteger)s->kv_width * sizeof(float);
    // At most the newest ringful survives. Split at the physical end so
    // both copies can run together and never touch the same slot.
    for (uint32_t i = count - MIN(count, v.rows); i < count;) {
        uint32_t slot = (pos+i) % v.rows;
        uint32_t n = MIN(count-i, v.rows-slot);
        NSUInteger dst = v.kv * sizeof(float) + slot * row_bytes;
        gllm_ig_vec_between(e, (GLLMInklingView){s->key, dst},
            (GLLMInklingView){k.buffer, k.offset + i * row_bytes}, n * s->kv_width, false);
        gllm_ig_vec_between(e, (GLLMInklingView){s->value, dst},
            (GLLMInklingView){value.buffer, value.offset + i * row_bytes}, n * s->kv_width, false);
        i += n;
    }
    gllm_ig_barrier(e);
}

static void gllm_ig_attention_rows(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingGraphState *s, GLLMInklingGraphVisit v, uint32_t pos, uint32_t count, const float *taus,
    const GLLMInklingView *projected, GLLMInklingView out) {
    GLLMInklingGraphConfig c = g->cfg;
    GLLMInklingView q = projected[IG_Q], k = projected[IG_K], value = projected[IG_V], rel = projected[IG_REL];
    // A multi-token chunk can overwrite rows still needed by its earliest
    // query. Keep those projected K/V rows private until all reads finish.
    bool defer_kv = count > 1 && (count > v.rows || pos > v.rows - count);
    GLLMInklingGraphAttentionParams p = {c.heads, c.kv_heads, c.head_dim, c.rel_dim, pos, v.rows, v.rows, l->extent, l->local,
        defer_kv, c.qk_clip, c.rel_clip, c.epsilon};
    [e setComputePipelineState:gllm_ig_pipe[IG_QKV]];
    [e setBuffer:q.buffer offset:q.offset atIndex:0]; [e setBuffer:k.buffer offset:k.offset atIndex:1];
    [e setBuffer:value.buffer offset:value.offset atIndex:2]; [e setBuffer:rel.buffer offset:rel.offset atIndex:3];
    [e setBuffer:l->vectors offset:l->offset[IG_QCLIP]*sizeof(float) atIndex:4];
    [e setBuffer:l->vectors offset:l->offset[IG_RELCLIP]*sizeof(float) atIndex:5];
    [e setBuffer:s->key offset:v.kv*sizeof(float) atIndex:6]; [e setBuffer:s->value offset:v.kv*sizeof(float) atIndex:7];
    [e setBytes:&p length:sizeof(p) atIndex:8];
    [e setBytes:taus length:count*sizeof(*taus) atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(2*(c.heads+c.kv_heads), count, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    gllm_ig_barrier(e);

    uint32_t pipeline = defer_kv ? IG_ATTN_DEFERRED : IG_ATTN;
    uint32_t parts = 1;
    if (MIN(pos+1, v.rows) >= GLLM_IG_ATTN_SPLIT_MIN) {
        uint32_t decode_pipeline = s->wide_attention ? IG_ATTN_LONG_WIDE : IG_ATTN_LONG;
        uint32_t split_pipeline = count == 1 ? decode_pipeline : (defer_kv ? IG_ATTN_PREFILL_DEFERRED : IG_ATTN_PREFILL);
        bool split_enabled = count == 1 ? s->split_attention : s->split_prefill_attention;
        if (split_enabled && gllm_ig_pipe[split_pipeline] != nil) {
            pipeline = split_pipeline;
            parts = count == 1 ? (s->wide_attention ? GLLM_IG_ATTN_WIDE_PARTS : GLLM_IG_ATTN_PARTS) : GLLM_IG_PREFILL_ATTN_PARTS;
        }
    }
    id<MTLComputePipelineState> fixed = s->fixed_attention ? gllm_ig_fixed_attention[pipeline - IG_ATTN] : nil;
    [e setComputePipelineState:fixed ?: gllm_ig_pipe[pipeline]];
    if (parts > 1) [e setThreadgroupMemoryLength:parts * ((NSUInteger)c.head_dim + 2) * sizeof(float) atIndex:0];
    [e setBuffer:q.buffer offset:q.offset atIndex:0]; [e setBuffer:rel.buffer offset:rel.offset atIndex:1];
    [e setBuffer:l->vectors offset:l->offset[IG_BIAS]*sizeof(float) atIndex:2];
    [e setBuffer:projected[IG_SINK].buffer offset:projected[IG_SINK].offset atIndex:3];
    [e setBuffer:projected[IG_GATE].buffer offset:projected[IG_GATE].offset atIndex:4];
    [e setBuffer:s->key offset:v.kv*sizeof(float) atIndex:5]; [e setBuffer:s->value offset:v.kv*sizeof(float) atIndex:6];
    [e setBuffer:out.buffer offset:out.offset atIndex:7];
    [e setBytes:&p length:sizeof(p) atIndex:8];
    if (defer_kv) {
        [e setBuffer:k.buffer offset:k.offset atIndex:9]; [e setBuffer:value.buffer offset:value.offset atIndex:10];
    }
    [e dispatchThreadgroups:MTLSizeMake(c.heads, count, 1) threadsPerThreadgroup:MTLSizeMake(32 * parts, 1, 1)];
    gllm_ig_barrier(e);
    if (defer_kv) gllm_ig_publish_rows(e, s, v, pos, count, k, value);
}

static bool gllm_ig_attention(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingGraphState *s, GLLMInklingGraphVisit v, uint32_t pos, float tau, bool shared) {
    id<MTLBuffer> query = g->inputs[0], key = shared ? query : g->inputs[1], value = shared ? query : g->inputs[2];
    id<MTLBuffer> inputs[IG_MATRIX_COUNT] = {query, key, value, query, query, query, nil, key, value};
    GLLMInklingView projected[IG_MATRIX_COUNT] = {0};
    for (uint32_t i = 0; i < IG_MATRIX_COUNT; ++i) {
        if (i == IG_WO || l->matrix[i] == NULL) continue;
        if (!gllm_ig_project(e, l->matrix[i], l->type[i], inputs[i])) return false;
        projected[i] = (GLLMInklingView){l->matrix[i]->out, 0};
    }
    gllm_ig_barrier(e);
    gllm_ig_conv_kv(e, g, l, s, v, pos, projected);
    gllm_ig_attention_rows(e, g, l, s, v, pos, 1, &tau, projected, (GLLMInklingView){g->attn, 0});
    return gllm_ig_project(e, l->matrix[IG_WO], l->type[IG_WO], g->attn);
}

static void gllm_ig_prepare_attention(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    id<MTLBuffer> blocks, uint32_t count, id<MTLBuffer> prior_blocks, uint32_t prior_first, uint32_t prior_count,
    const id<MTLBuffer> *normalized, NSUInteger out_offset, bool parallel_control) {
    GLLMInklingGraphConfig c = g->cfg;
    uint32_t dim = c.dim;
    bool controlled = prior_blocks != nil;
    bool shared = l->local && !controlled;
    if (controlled) {
        for (uint32_t i = 0; i < 4; i++) {
            gllm_ig_mix(e, prior_blocks, prior_count == 0 ? 0 : prior_first, prior_count,
                g->prior, l->vectors, l->offset[IG_LOOP_QUERY]+i*dim, g->messages[i], dim, false);
        }
    }
    if (l->offset[IG_ATTN_QUERY] != UINT32_MAX) {
        for (uint32_t i = 0; i < (l->local ? 1u : 3u); i++) {
            gllm_ig_mix(e, blocks, 0, count, g->cur, l->vectors, l->offset[IG_ATTN_QUERY]+i*dim, g->inputs[i], dim, true);
        }
        if (l->local && controlled) {
            gllm_ig_barrier(e);
            for (int i = 1; i < 3; i++) gllm_ig_vec(e, g->inputs[i], g->inputs[0], dim, false);
        }
    } else {
        for (int i = 0; i < (shared ? 1 : 3); i++) gllm_ig_vec(e, g->inputs[i], g->cur, dim, false);
    }
    gllm_ig_barrier(e);
    bool controllers_ready = controlled && parallel_control && gllm_ig_parallel_qkv_control(e, g, l);
    for (uint32_t i = 0; i < (shared ? 1u : 3u); i++) {
        if (controlled && !controllers_ready) gllm_ig_control(e, g, l, i, g->inputs[i]);
        gllm_ig_rms(e, g->inputs[i], l->vectors, l->offset[IG_QNORM+i], normalized[i], out_offset, dim, c.epsilon);
    }
    gllm_ig_barrier(e);
}

static void gllm_ig_prepare_ffn(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingGraphState *s, GLLMInklingGraphVisit v, uint32_t physical, uint32_t pos, id<MTLBuffer> blocks,
    uint32_t *count, bool controlled, GLLMInklingView post, GLLMInklingView normalized) {
    GLLMInklingGraphConfig c = g->cfg;
    uint32_t dim = c.dim;
    NSUInteger post_history = v.conv + 2*s->kv_width*(c.conv_width-1);
    bool new_block = physical % c.block_size == 0;
    if (!s->residual_conv) {
        gllm_ig_conv_at(e, g, l, post, IG_POSTCONV, (GLLMInklingView){0}, s->conv, post_history, dim, pos);
    }
    // Publish the prior residual block before replacing the current row.
    if (new_block) gllm_ig_rms(e, g->cur, nil, 0, blocks, (*count)++ * (NSUInteger)dim, dim, 1e-6f);
    if (new_block || !s->residual_conv) gllm_ig_barrier(e);
    if (s->residual_conv) {
        gllm_ig_residual_conv(e, g, l, post, IG_POSTCONV, s->conv, post_history, pos, !new_block);
    } else {
        gllm_ig_vec_from(e, g->cur, post.buffer, post.offset, dim, !new_block);
    }
    gllm_ig_barrier(e);

    id<MTLBuffer> ffn = g->inputs[0];
    gllm_ig_mix(e, blocks, 0, *count, g->cur, l->vectors, l->offset[IG_FFN_QUERY], ffn, dim, true);
    gllm_ig_barrier(e);
    if (controlled) gllm_ig_control(e, g, l, 3, ffn);
    gllm_ig_rms(e, ffn, l->vectors, l->offset[IG_FFN_NORM], normalized.buffer, normalized.offset / sizeof(float), dim, c.epsilon);
    gllm_ig_barrier(e);
}

static void gllm_ig_apply_ffn(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingGraphState *s, GLLMInklingGraphVisit v, uint32_t pos, GLLMInklingView ffn) {
    const uint32_t dim = g->cfg.dim;
    const NSUInteger history = v.conv + (2*s->kv_width + dim) * (g->cfg.conv_width-1);
    if (s->residual_conv) {
        gllm_ig_residual_conv(e, g, l, ffn, IG_FFNCONV, s->conv, history, pos, true);
    } else {
        gllm_ig_conv_at(e, g, l, ffn, IG_FFNCONV, (GLLMInklingView){0}, s->conv, history, dim, pos);
        gllm_ig_barrier(e);
        gllm_ig_vec_from(e, g->cur, ffn.buffer, ffn.offset, dim, true);
    }
    gllm_ig_barrier(e);
}

static bool gllm_ig_finish_visit(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphLayer *l,
    GLLMInklingGraphState *s, GLLMInklingGraphVisit v, uint32_t physical, uint32_t pos, id<MTLBuffer> blocks,
    uint32_t *count, bool controlled, GLLMInklingView post) {
    gllm_ig_prepare_ffn(e, g, l, s, v, physical, pos, blocks, count, controlled, post, (GLLMInklingView){g->inputs[0], 0});
    if (!gllm_inkling_graph_moe_encode(e, l->moe, g->moe, g->inputs[0], 0, g->ffn, 0)) return false;
    gllm_ig_apply_ffn(e, g, l, s, v, pos, (GLLMInklingView){g->ffn, 0});
    return true;
}

static bool gllm_ig_visit(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, GLLMInklingGraphState *s,
    uint32_t physical, uint32_t visit, uint32_t pos, float tau, id<MTLBuffer> blocks, uint32_t *count,
    id<MTLBuffer> prior_blocks, uint32_t prior_first, uint32_t prior_count) {
    GLLMInklingGraphLayer *l = &g->layer[physical];
    bool controlled = prior_blocks != nil;
    gllm_ig_prepare_attention(e, g, l, blocks, *count, prior_blocks, prior_first, prior_count, g->inputs, 0, s->parallel_control);
    GLLMInklingGraphVisit v = s->visits[visit];
    if (!gllm_ig_attention(e, g, l, s, v, pos, tau, l->local && !controlled)) return false;
    gllm_ig_barrier(e);
    return gllm_ig_finish_visit(e, g, l, s, v, physical, pos, blocks, count, controlled,
        (GLLMInklingView){l->matrix[IG_WO]->out, 0});
}

static bool gllm_ig_finish(id<MTLComputeCommandEncoder> e, GLLMInklingGraph *g, uint32_t bank, uint32_t count, bool head) {
    GLLMInklingGraphConfig c = g->cfg;
    gllm_ig_mix(e, g->blocks[bank], 0, count, g->cur, g->final_weights, c.dim, g->inputs[0], c.dim, true);
    gllm_ig_barrier(e);
    gllm_ig_rms(e, g->inputs[0], g->final_weights, 0, g->hidden, 0, c.dim, c.epsilon);
    gllm_ig_barrier(e);
    return !head || gllm_ig_project(e, g->head, g->head_type, g->hidden);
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
    return !finish || gllm_ig_finish(e, g, bank, count, head);
}

#include "inkling_graph_prefill.h"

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
            if (pos != s->next || pos >= s->length || count == 0 || count > g->prefill_chunk || count > s->length - pos) return false;
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (encoder == nil) return false;
            NSUInteger row = (NSUInteger)g->cfg.dim * sizeof(float);
            memcpy([g->prompt contents], embeddings, count * row);
            const char *no_batch = getenv("GOPHERLLM_NO_INKLING_LAYER_BATCH");
            bool layerwise = count > 1 && g->batch_supported && (no_batch == NULL || strcmp(no_batch, "1") != 0);
            if (layerwise && g->batch == NULL) {
                g->batch = gllm_ig_batch_new(g);
                layerwise = g->batch_supported = g->batch != NULL;
            }
            const bool finish = logits != NULL || hidden != NULL;
            const char *no_moe_batch = getenv("GOPHERLLM_NO_INKLING_MOE_BATCH");
            const bool group_moe = layerwise && g->batch->moe != NULL && (no_moe_batch == NULL || strcmp(no_moe_batch, "1") != 0);
            bool encoded;
            if (layerwise) {
                encoded = gllm_ig_encode_prefill_batch(encoder, g, s, pos, count, taus, finish, logits != NULL, group_moe);
            } else {
                encoded = true;
                for (uint32_t i = 0; i < count && encoded; ++i) {
                    gllm_ig_vec_from(encoder, g->cur, g->prompt, i * row, g->cfg.dim, false);
                    gllm_ig_barrier(encoder);
                    bool last = i + 1 == count;
                    encoded = gllm_ig_encode(encoder, g, s, pos + i, taus[i], last && finish, last && logits != NULL);
                }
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
            if (layerwise) s->batched_tokens += count;
            if (group_moe) s->moe_batched_tokens += count;
            return true;
        }
    }
}

static uint32_t gllm_ig_batched_tokens(const void *state) {
    return ((const GLLMInklingGraphState *)state)->batched_tokens;
}

static uint32_t gllm_ig_moe_batched_tokens(const void *state) {
    return ((const GLLMInklingGraphState *)state)->moe_batched_tokens;
}
