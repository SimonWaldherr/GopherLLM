#include <time.h>

// The graph borrows the prepared matrices, expert banks, and Engram weights.
// Scratch is shared under the Metal queue lock; each request owns its history.
typedef struct {
    uint32_t dim, streams, rank, layers, recurrent_slots, attention_slots;
    uint32_t heads, kv_heads, head_dim, rope_pairs, delta_heads, delta_groups;
    float epsilon, qsa_scale;
    int32_t ple_layer;
} GLLMQwen4GraphConfig;

enum {
    Q4G_ATTN_DOWN, Q4G_ATTN_UP, Q4G_FFN_DOWN, Q4G_FFN_UP,
    Q4G_Q, Q4G_K, Q4G_V, Q4G_O,
    Q4G_SHARED_IN, Q4G_SHARED_GATE, Q4G_SHARED_UP, Q4G_SHARED_DOWN,
    Q4G_MATRICES,
    Q4G_MAX_CONTEXT = 2048
};

typedef struct {
    GLLMMetalWeight* matrix[Q4G_MATRICES];
    uint32_t type[Q4G_MATRICES];
    uint32_t slot;
    bool recurrent;
    id<MTLBuffer> normals, constants;
    GLLMInklingGraphMoE* moe;
} GLLMQwen4GraphLayer;

typedef struct {
    GLLMQwen4GraphConfig cfg;
    GLLMQwen4HCShape hc;
    GLLMMetalWeight *head_down, *head_up, *output;
    uint32_t head_down_type, head_up_type, output_type, ready;
    uint32_t channels, inner, query, kv_width;
    GLLMQwen4PLE* ple;
    GLLMQwen4GraphLayer* layers;
    GLLMInklingGraphMoEScratch* moe;
    id<MTLBuffer> residual, normalized, mixed, gamma, rope;
    id<MTLBuffer> convolved, delta_out, attention_out, scores, routed;
    id<MTLBuffer> ple_embedding, recent, argmax;
    id<MTLCommandQueue> queue;
} GLLMQwen4Graph;

typedef struct {
    double encode_ms, wait_ms, gpu_ms, residency_setup_ms;
    uint64_t residency_bytes;
    uint32_t steps;
} GLLMQwen4GraphStats;

typedef struct {
    const GLLMQwen4Graph* owner;
    uint32_t length, next;
    bool failed;
    id<MTLBuffer> conv, delta, kv, ple;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    id<MTLResidencySet> residency;
    id<MTLCommandQueue> residency_queue;
#endif
    GLLMQwen4GraphStats stats;
} GLLMQwen4GraphState;

static id<MTLComputePipelineState> gllm_qwen4_graph_add_shared;

static bool gllm_qwen4_graph_init(void) {
    if (!gllm_metal_init()) return false;
    @synchronized(gllm_queue) {
        if (gllm_qwen4_graph_add_shared != nil) return true;
        if (!gllm_metal_init_q4k() || !gllm_metal_init_q5k() ||
            !gllm_metal_init_q6k() || !gllm_metal_init_q8_0()) return false;
        NSString* source = @"#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void qwen4_add_shared(device float* routed [[buffer(0)]],\n"
            "const device float* shared_out [[buffer(1)]], const device float* gate [[buffer(2)]],\n"
            "constant uint2& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
            "  if (i < p.x) {\n"
            "    float scale = p.y != 0 ? 1.0f / (1.0f + precise::exp(-gate[0])) : 1.0f;\n"
            "    routed[i] = routed[i] + shared_out[i] * scale;\n"
            "  }\n"
            "}\n";
        NSError* error = nil;
        id<MTLLibrary> library = [gllm_device newLibraryWithSource:source options:nil error:&error];
        id<MTLFunction> fn = [library newFunctionWithName:@"qwen4_add_shared"];
        if (fn != nil) gllm_qwen4_graph_add_shared = [gllm_device newComputePipelineStateWithFunction:fn error:&error];
        [fn release];
        [library release];
        if (gllm_qwen4_graph_add_shared == nil) {
            gllm_set_error(@"failed to initialize Qwen4 shared expert", error);
            return false;
        }
        return true;
    }
}

static bool gllm_qwen4_graph_matrix(const GLLMMetalWeight* w, uint32_t type, uint32_t rows, uint32_t cols) {
    if (w == NULL || w->weights == nil || w->out == nil || w->rows != (int)rows || w->cols != (int)cols) return false;
    switch (type) {
        case 0: return gllm_ig_pipe[IG_F32] != nil && w->row_bytes == (int)cols * 4;
        case 8: case 12: case 14: return gllm_qwen4_hc_weight(w, type, rows, cols);
        case 13: return cols % 256 == 0 && w->row_bytes == (int)(cols / 256 * 176);
        case 30: return cols % 16 == 0 && w->row_bytes == (int)cols * 2;
        default: return false;
    }
}

static bool gllm_qwen4_graph_hc(const GLLMQwen4GraphConfig* c,
        const GLLMMetalWeight* down, const GLLMMetalWeight* up, uint32_t down_type, uint32_t up_type, bool inject) {
    uint32_t wide = c->dim * c->streams;
    return gllm_qwen4_hc_weight(down, down_type, c->rank + (inject ? c->streams : 0), wide) &&
        gllm_qwen4_hc_weight(up, up_type, wide, c->rank);
}

static id<MTLBuffer> gllm_qwen4_graph_buffer(NSUInteger floats, MTLResourceOptions mode) {
    if (floats == 0 || floats > [gllm_device maxBufferLength] / sizeof(float)) return nil;
    return [gllm_device newBufferWithLength:floats * sizeof(float) options:mode];
}

static void gllm_qwen4_graph_release(void* handle) {
    GLLMQwen4Graph* g = handle;
    if (g == NULL) return;
    [g->queue release];
    for (uint32_t i = 0; g->layers != NULL && i < g->cfg.layers; i++) {
        [g->layers[i].normals release];
        [g->layers[i].constants release];
        gllm_inkling_graph_moe_release(g->layers[i].moe);
    }
    free(g->layers);
    gllm_inkling_graph_moe_scratch_release(g->moe);
    [g->residual release]; [g->normalized release]; [g->mixed release]; [g->gamma release]; [g->rope release];
    [g->convolved release]; [g->delta_out release]; [g->attention_out release]; [g->scores release]; [g->routed release];
    [g->ple_embedding release]; [g->recent release]; [g->argmax release];
    free(g);
}

static void* gllm_qwen4_graph_new(const GLLMQwen4GraphConfig* c, void* head_down, void* head_up,
        uint32_t head_down_type, uint32_t head_up_type, const float* gamma, void* output, uint32_t output_type, void* ple_handle) {
    @autoreleasepool {
        GLLMMetalWeight* head = output;
        GLLMQwen4PLE* ple = ple_handle;
        if (c == NULL || gamma == NULL || head == NULL || head->rows <= 0 ||
            c->dim == 0 || c->dim > 16384 || c->streams == 0 || c->streams > 16 ||
            c->rank == 0 || c->rank > 4096 || c->layers == 0 || c->layers > 128 ||
            c->recurrent_slots > c->layers || c->attention_slots != c->layers - c->recurrent_slots ||
            c->heads == 0 || c->heads > 256 || c->kv_heads == 0 || c->heads % c->kv_heads != 0 ||
            c->head_dim == 0 || c->head_dim > 512 || c->head_dim % 4 != 0 || c->rope_pairs > c->head_dim / 2 ||
            c->delta_heads == 0 || c->delta_heads > 256 || c->delta_groups == 0 || c->delta_heads % c->delta_groups != 0 ||
            !isfinite(c->epsilon) || c->epsilon <= 0 || !isfinite(c->qsa_scale) || c->qsa_scale <= 0 ||
            (ple == NULL ? c->ple_layer != -1 : (c->ple_layer < 0 || c->ple_layer >= (int32_t)c->layers ||
                ple->params.dim != c->dim || ple->params.streams != c->streams)) ||
            gllm_qwen4_hc_norm_pipe == nil || gllm_qwen4_delta_recurrent_pipeline == nil ||
            gllm_qwen4_attention_pipeline[GLLM_QWEN4_ATTN_PREPARE] == nil ||
            !gllm_qwen4_graph_hc(c, head_down, head_up, head_down_type, head_up_type, false) ||
            !gllm_qwen4_graph_matrix(head, output_type, (uint32_t)head->rows, c->dim) ||
            !gllm_qwen4_graph_init()) return NULL;

        GLLMQwen4Graph* g = calloc(1, sizeof(*g));
        if (g == NULL) return NULL;
        g->cfg = *c;
        g->hc = (GLLMQwen4HCShape){c->dim, c->streams, c->rank, c->epsilon};
        g->head_down = head_down; g->head_up = head_up; g->output = output;
        g->head_down_type = head_down_type; g->head_up_type = head_up_type; g->output_type = output_type;
        g->channels = GLLM_QWEN4_DELTA_WIDTH * (c->delta_heads + 2 * c->delta_groups);
        g->inner = GLLM_QWEN4_DELTA_WIDTH * c->delta_heads;
        g->query = c->heads * c->head_dim;
        g->kv_width = c->kv_heads * c->head_dim;
        g->ple = ple;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            g->queue = [gllm_device newCommandQueue];
            g->queue.label = @"GopherLLM Qwen4 decode";
        }
#endif
        if (g->queue == nil) { gllm_qwen4_graph_release(g); return NULL; }
        g->layers = calloc(c->layers, sizeof(*g->layers));
        const NSUInteger wide = c->dim * c->streams;
        g->gamma = [gllm_device newBufferWithBytes:gamma length:wide * sizeof(float) options:MTLResourceStorageModeShared];
        g->residual = gllm_qwen4_graph_buffer(wide, MTLResourceStorageModeShared);
        g->normalized = gllm_qwen4_graph_buffer(wide, MTLResourceStorageModePrivate);
        g->mixed = gllm_qwen4_graph_buffer(c->dim, MTLResourceStorageModePrivate);
        g->rope = gllm_qwen4_graph_buffer(2 * MAX(1U, c->rope_pairs), MTLResourceStorageModeShared);
        g->convolved = gllm_qwen4_graph_buffer(g->channels, MTLResourceStorageModePrivate);
        g->delta_out = gllm_qwen4_graph_buffer(g->inner, MTLResourceStorageModePrivate);
        g->attention_out = gllm_qwen4_graph_buffer(g->query, MTLResourceStorageModePrivate);
        g->scores = gllm_qwen4_graph_buffer((NSUInteger)c->heads * Q4G_MAX_CONTEXT, MTLResourceStorageModePrivate);
        g->routed = gllm_qwen4_graph_buffer(c->dim, MTLResourceStorageModePrivate);
        if (ple != NULL) g->ple_embedding = gllm_qwen4_graph_buffer(c->dim, MTLResourceStorageModeShared);
        g->recent = [gllm_device newBufferWithLength:GLLM_REPEAT_WINDOW * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        g->argmax = [gllm_device newBufferWithLength:sizeof(GLLMArgmaxResult) options:MTLResourceStorageModeShared];
        if (g->layers == NULL || g->gamma == nil || g->residual == nil || g->normalized == nil ||
            g->mixed == nil || g->rope == nil || g->convolved == nil || g->delta_out == nil ||
            g->attention_out == nil || g->scores == nil || g->routed == nil || g->recent == nil ||
            g->argmax == nil || (ple != NULL && g->ple_embedding == nil)) {
            gllm_set_error(@"failed to allocate Qwen4 graph scratch", nil);
            gllm_qwen4_graph_release(g);
            return NULL;
        }
        return g;
    }
}

static bool gllm_qwen4_graph_layer(void* handle, uint32_t index, bool recurrent, uint32_t slot,
        const void** matrices, const uint32_t* types, const float* normals, const float* constants,
        void* bank_handle, const float* router, bool router_borrow, uint32_t top_k, float route_scale) {
    @autoreleasepool {
        GLLMQwen4Graph* g = handle;
        const GLLMInklingExperts* bank = bank_handle;
        if (g == NULL || index != g->ready || index >= g->cfg.layers ||
            matrices == NULL || types == NULL || normals == NULL || constants == NULL ||
            bank == NULL || bank->params.dim != g->cfg.dim || slot >=
                (recurrent ? g->cfg.recurrent_slots : g->cfg.attention_slots) ||
            ((int32_t)index == g->cfg.ple_layer && !recurrent)) return false;
        for (uint32_t i = 0; i < index; i++) {
            if (g->layers[i].recurrent == recurrent && g->layers[i].slot == slot) return false;
        }
        GLLMQwen4GraphLayer* l = &g->layers[index];
        for (uint32_t i = 0; i < Q4G_MATRICES; i++) {
            l->matrix[i] = (GLLMMetalWeight*)matrices[i];
            l->type[i] = types[i];
        }
        uint32_t dim = g->cfg.dim;
        GLLMMetalWeight** m = l->matrix;
        const uint32_t* t = l->type;
        if (!gllm_qwen4_graph_hc(&g->cfg, m[Q4G_ATTN_DOWN], m[Q4G_ATTN_UP], t[Q4G_ATTN_DOWN], t[Q4G_ATTN_UP], true) ||
            !gllm_qwen4_graph_hc(&g->cfg, m[Q4G_FFN_DOWN], m[Q4G_FFN_UP], t[Q4G_FFN_DOWN], t[Q4G_FFN_UP], true)) return false;
        if (recurrent) {
            if (!gllm_qwen4_graph_matrix(m[Q4G_Q], t[Q4G_Q], g->channels + g->inner, dim) ||
                !gllm_qwen4_graph_matrix(m[Q4G_K], t[Q4G_K], 2 * g->cfg.delta_heads, dim) ||
                !gllm_qwen4_graph_matrix(m[Q4G_V], t[Q4G_V], dim, g->inner)) return false;
        } else {
            if (!gllm_qwen4_graph_matrix(m[Q4G_Q], t[Q4G_Q], 2 * g->query, dim) ||
                !gllm_qwen4_graph_matrix(m[Q4G_K], t[Q4G_K], g->kv_width, dim) ||
                !gllm_qwen4_graph_matrix(m[Q4G_V], t[Q4G_V], g->kv_width, dim) ||
                !gllm_qwen4_graph_matrix(m[Q4G_O], t[Q4G_O], dim, g->query)) return false;
        }
        if (m[Q4G_SHARED_IN] != NULL || m[Q4G_SHARED_GATE] != NULL ||
            m[Q4G_SHARED_UP] != NULL || m[Q4G_SHARED_DOWN] != NULL) {
            if (m[Q4G_SHARED_GATE] == NULL || m[Q4G_SHARED_GATE]->rows <= 0) return false;
            uint32_t hidden = (uint32_t)m[Q4G_SHARED_GATE]->rows;
            if (!gllm_qwen4_graph_matrix(m[Q4G_SHARED_GATE], t[Q4G_SHARED_GATE], hidden, dim) ||
                !gllm_qwen4_graph_matrix(m[Q4G_SHARED_UP], t[Q4G_SHARED_UP], hidden, dim) ||
                !gllm_qwen4_graph_matrix(m[Q4G_SHARED_DOWN], t[Q4G_SHARED_DOWN], dim, hidden) ||
                (m[Q4G_SHARED_IN] != NULL && !gllm_qwen4_graph_matrix(m[Q4G_SHARED_IN], t[Q4G_SHARED_IN], 1, dim))) return false;
        }
        if (g->moe == NULL) {
            g->moe = gllm_inkling_graph_moe_scratch_new(dim, bank->params.hidden, bank->experts, top_k, 1);
        }
        if (g->moe == NULL || g->moe->hidden_width < bank->params.hidden ||
            g->moe->experts < bank->experts || g->moe->count < top_k) return false;

        GLLMInklingGraphMoE* moe = gllm_qwen4_graph_moe_new(bank, router, router_borrow, top_k, route_scale);
        NSUInteger normal_count = 2 * (NSUInteger)dim * g->cfg.streams;
        NSUInteger constant_count = recurrent ? 4 * (NSUInteger)g->channels + 2 * g->cfg.delta_heads + GLLM_QWEN4_DELTA_WIDTH
            : 2 * g->cfg.head_dim;
        id<MTLBuffer> norm = [gllm_device newBufferWithBytes:normals length:normal_count * sizeof(float)
            options:MTLResourceStorageModeShared];
        id<MTLBuffer> data = [gllm_device newBufferWithBytes:constants length:constant_count * sizeof(float)
            options:MTLResourceStorageModeShared];
        if (moe == NULL || norm == nil || data == nil) {
            gllm_inkling_graph_moe_release(moe);
            [norm release]; [data release];
            return false;
        }
        l->moe = moe; l->normals = norm; l->constants = data;
        l->slot = slot; l->recurrent = recurrent;
        g->ready++;
        return true;
    }
}

static uint64_t gllm_qwen4_graph_now(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
API_AVAILABLE(macos(15.0))
static void gllm_qwen4_graph_resident_buffers(id<MTLResidencySet> set, const id<MTLBuffer>* buffers, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (buffers[i] != nil) [set addAllocation:buffers[i]];
    }
}

API_AVAILABLE(macos(15.0))
static void gllm_qwen4_graph_resident_weight(id<MTLResidencySet> set, const GLLMMetalWeight* w) {
    if (w == NULL) return;
    id<MTLBuffer> buffers[] = {w->weights, w->out};
    gllm_qwen4_graph_resident_buffers(set, buffers, sizeof(buffers) / sizeof(*buffers));
}

// Form the model's set before allocating request state. Engram table pages
// remain host-only and are fetched by the embedding lookup.
API_AVAILABLE(macos(15.0))
static id<MTLResidencySet> gllm_qwen4_graph_make_residency(const GLLMQwen4Graph* g) {
    MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
    desc.label = @"GopherLLM Qwen4 decode";
    desc.initialCapacity = 32 + 32 * (NSUInteger)g->cfg.layers;
    id<MTLResidencySet> set = [gllm_device newResidencySetWithDescriptor:desc error:NULL];
    [desc release];
    if (set == nil) return nil;
    id<MTLBuffer> common[] = {
        g->residual, g->normalized, g->mixed, g->gamma, g->rope, g->convolved, g->delta_out,
        g->attention_out, g->scores, g->routed, g->ple_embedding, g->recent, g->argmax,
        g->moe->scores, g->moe->choices, g->moe->hidden, g->moe->down
    };
    gllm_qwen4_graph_resident_buffers(set, common, sizeof(common) / sizeof(*common));
    gllm_qwen4_graph_resident_weight(set, g->head_down);
    gllm_qwen4_graph_resident_weight(set, g->head_up);
    gllm_qwen4_graph_resident_weight(set, g->output);
    if (g->ple != NULL) {
        id<MTLBuffer> engram[] = {g->ple->key->weights, g->ple->value->weights, g->ple->weights, g->ple->key_out, g->ple->value_out};
        gllm_qwen4_graph_resident_buffers(set, engram, sizeof(engram) / sizeof(*engram));
    }
    for (uint32_t i = 0; i < g->cfg.layers; i++) {
        const GLLMQwen4GraphLayer* l = &g->layers[i];
        const GLLMInklingExperts* bank = l->moe->bank;
        id<MTLBuffer> constants[] = {l->normals, l->constants, l->moe->routing, bank->gate_up,
            bank->separate_up, bank->down, bank->gate_up_table, bank->down_table};
        gllm_qwen4_graph_resident_buffers(set, constants, sizeof(constants) / sizeof(*constants));
        for (size_t j = 0; j < Q4G_MATRICES; j++) gllm_qwen4_graph_resident_weight(set, l->matrix[j]);
    }
    [set commit];
    return set;
}

API_AVAILABLE(macos(15.0))
static bool gllm_qwen4_graph_residency_fits(id<MTLResidencySet> set, uint64_t extra) {
    uint64_t used = [set allocatedSize], limit = [gllm_device recommendedMaxWorkingSetSize];
    return used != 0 && used <= limit && extra <= limit - used;
}

API_AVAILABLE(macos(15.0))
static void gllm_qwen4_graph_end_residency(GLLMQwen4GraphState* s) {
    if (s->residency_queue == nil) return;
    [s->residency_queue removeResidencySet:s->residency];
    [s->residency endResidency];
    [s->residency_queue release];
    s->residency_queue = nil;
}
#endif

static void gllm_qwen4_graph_state_release(void* handle) {
    GLLMQwen4GraphState* s = handle;
    if (s == NULL) return;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        gllm_qwen4_graph_end_residency(s);
        [s->residency release];
    }
#endif
    [s->conv release]; [s->delta release]; [s->kv release]; [s->ple release];
    free(s);
}

static void* gllm_qwen4_graph_state_new(void* handle, uint32_t capacity) {
    @autoreleasepool {
        GLLMQwen4Graph* g = handle;
        if (g == NULL || g->ready != g->cfg.layers || capacity == 0 || capacity > Q4G_MAX_CONTEXT) return NULL;
        GLLMQwen4GraphState* s = calloc(1, sizeof(*s));
        if (s == NULL) return NULL;
        s->owner = g;
        s->length = capacity;
        NSUInteger conv = 3 * (NSUInteger)g->channels * g->cfg.recurrent_slots;
        NSUInteger delta = (NSUInteger)g->inner * GLLM_QWEN4_DELTA_WIDTH * g->cfg.recurrent_slots;
        NSUInteger kv = 2 * (NSUInteger)g->kv_width * capacity * g->cfg.attention_slots;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            const char* setting = getenv("GOPHERLLM_QWEN4_RESIDENCY");
            if (setting == NULL || strcmp(setting, "0") != 0) {
                uint64_t started = gllm_qwen4_graph_now();
                s->residency = gllm_qwen4_graph_make_residency(g);
                // Reserve the four page-rounded state allocations before
                // allocating or touching them. The finished set is checked
                // again using Metal's actual allocation sizes.
                NSUInteger bytes[] = {conv * sizeof(float), delta * sizeof(float), kv * sizeof(float),
                    g->ple != NULL ? g->ple->ring_bytes : 0};
                NSUInteger page = (NSUInteger)getpagesize();
                uint64_t extra = 0;
                for (size_t i = 0; i < sizeof(bytes) / sizeof(*bytes); i++) {
                    extra += (bytes[i] + page - 1) & ~(page - 1);
                }
                if (!gllm_qwen4_graph_residency_fits(s->residency, extra)) {
                    gllm_set_error(@"Qwen4 decode exceeds the Metal working-set budget", nil);
                    gllm_qwen4_graph_state_release(s);
                    return NULL;
                }
                s->stats.residency_setup_ms = (gllm_qwen4_graph_now() - started) / 1e6;
            }
        }
#endif
        s->conv = gllm_qwen4_graph_buffer(conv, MTLResourceStorageModeShared);
        s->delta = gllm_qwen4_graph_buffer(delta, MTLResourceStorageModeShared);
        s->kv = gllm_qwen4_graph_buffer(kv, MTLResourceStorageModeShared);
        s->ple = gllm_qwen4_ple_new_ring(g->ple);
        if ((conv != 0 && s->conv == nil) || (delta != 0 && s->delta == nil) ||
            (kv != 0 && s->kv == nil) || (g->ple != NULL && s->ple == nil)) {
            gllm_set_error(@"failed to allocate Qwen4 graph state", nil);
            gllm_qwen4_graph_state_release(s);
            return NULL;
        }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            if (s->residency != nil) {
                uint64_t started = gllm_qwen4_graph_now();
                id<MTLBuffer> state[] = {s->conv, s->delta, s->kv, s->ple};
                gllm_qwen4_graph_resident_buffers(s->residency, state, sizeof(state) / sizeof(*state));
                [s->residency commit];
                if (!gllm_qwen4_graph_residency_fits(s->residency, 0)) {
                    gllm_set_error(@"Qwen4 decode exceeds the Metal working-set budget", nil);
                    gllm_qwen4_graph_state_release(s);
                    return NULL;
                }
                s->stats.residency_bytes = [s->residency allocatedSize];
                s->stats.residency_setup_ms += (gllm_qwen4_graph_now() - started) / 1e6;
            }
        }
#endif
        return s;
    }
}

static bool gllm_qwen4_graph_upload_delta(void* handle, const float* conv, const float* state) {
    GLLMQwen4GraphState* s = handle;
    if (s == NULL || s->next != 0 || s->conv == nil || s->delta == nil || conv == NULL || state == NULL) return false;
    memcpy([s->conv contents], conv, [s->conv length]);
    memcpy([s->delta contents], state, [s->delta length]);
    return true;
}

static bool gllm_qwen4_graph_upload_attention(void* handle, uint32_t slot, uint32_t position,
        uint32_t row_count, const float* kv) {
    GLLMQwen4GraphState* s = handle;
    if (s == NULL || s->next != 0 || kv == NULL || slot >= s->owner->cfg.attention_slots ||
        position >= s->length || row_count == 0 || row_count > s->length - position) return false;
    NSUInteger row_bytes = 2 * (NSUInteger)s->owner->kv_width * sizeof(float);
    NSUInteger offset = ((NSUInteger)slot * s->length + position) * row_bytes;
    memcpy((uint8_t*)[s->kv contents] + offset, kv, (NSUInteger)row_count * row_bytes);
    return true;
}

static bool gllm_qwen4_graph_upload_ple(void* handle, const float* conv) {
    @autoreleasepool {
        GLLMQwen4GraphState* s = handle;
        if (s == NULL || s->next != 0 || s->ple == nil || conv == NULL) return false;
        NSUInteger bytes = [s->ple length];
        id<MTLBuffer> staging = [gllm_device newBufferWithBytes:conv length:bytes options:MTLResourceStorageModeShared];
        if (staging == nil) return false;
        id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        if (e != nil) {
            [e copyFromBuffer:staging sourceOffset:0 toBuffer:s->ple destinationOffset:0 size:bytes];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        [staging release];
        return e != nil && [cb status] == MTLCommandBufferStatusCompleted;
    }
}

static bool gllm_qwen4_graph_position(void* handle, uint32_t position) {
    GLLMQwen4GraphState* s = handle;
    if (s == NULL || s->failed || s->next != 0 || position >= s->length) return false;
    if (position == 0) {
        // Attention and Engram overwrite each frame before reading it.
        if (s->conv != nil) memset([s->conv contents], 0, [s->conv length]);
        if (s->delta != nil) memset([s->delta contents], 0, [s->delta length]);
    }
    s->next = position;
    return true;
}

// Reuse the allocated buffers. The caller uploads history when continuing
// a CPU prefix, or starts an empty history with position zero.
static bool gllm_qwen4_graph_state_rewind(void* handle, bool keep_residency) {
    GLLMQwen4GraphState* s = handle;
    if (s == NULL) return false;
    @synchronized(gllm_queue) {
        if (s->failed) return false;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            if (!keep_residency) gllm_qwen4_graph_end_residency(s);
        }
#endif
        s->next = 0;
        s->stats = (GLLMQwen4GraphStats){.residency_bytes = s->stats.residency_bytes};
        return true;
    }
}

// Attach only after uploading the new CPU prefix. The model pages can still
// be reclaimed during CPU prefill and history transfer.
static bool gllm_qwen4_graph_refresh_residency(void* handle) {
    GLLMQwen4GraphState* s = handle;
    if (s == NULL) return false;
    @synchronized(gllm_queue) {
        if (s->failed) return false;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            if (s->residency != nil && s->residency_queue == nil) {
                uint64_t started = gllm_qwen4_graph_now();
                if (!gllm_qwen4_graph_residency_fits(s->residency, 0)) return false;
                // Use the graph's dedicated queue, leaving other model
                // backends on the ordinary shared queue.
                s->residency_queue = [s->owner->queue retain];
                [s->residency_queue addResidencySet:s->residency];
                [s->residency requestResidency];
                s->stats.residency_setup_ms += (gllm_qwen4_graph_now() - started) / 1e6;
            }
        }
#endif
        return true;
    }
}

static bool gllm_qwen4_graph_stats(void* handle, GLLMQwen4GraphStats* out) {
    const GLLMQwen4GraphState* s = handle;
    if (s == NULL || out == NULL) return false;
    @synchronized(gllm_queue) {
        *out = s->stats;
    }
    return true;
}

static bool gllm_qwen4_graph_project(id<MTLComputeCommandEncoder> e, const GLLMQwen4GraphLayer* l,
        uint32_t index, id<MTLBuffer> input) {
    return gllm_qwen4_project(e, l->matrix[index], l->type[index], input);
}

static bool gllm_qwen4_graph_attention(id<MTLComputeCommandEncoder> e, GLLMQwen4Graph* g,
        const GLLMQwen4GraphLayer* l, GLLMQwen4GraphState* s, uint32_t position, id<MTLBuffer>* output) {
    GLLMMetalWeight* const* m = l->matrix;
    if (((l->recurrent || output != NULL) && !gllm_qwen4_graph_project(e, l, Q4G_Q, g->mixed)) ||
        !gllm_qwen4_graph_project(e, l, Q4G_K, g->mixed)) return false;
    if (l->recurrent) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const NSUInteger channels = g->channels, inner = g->inner, heads = g->cfg.delta_heads;
        const NSUInteger tapped = 4 * channels;
        const NSUInteger slot = l->slot, f = sizeof(float);
        const GLLMQwen4DeltaArgs d = {
            .params = {g->cfg.delta_heads, g->cfg.delta_groups, g->cfg.epsilon},
            .qkv = {m[Q4G_Q]->out, 0}, .gate = {m[Q4G_Q]->out, channels * f},
            .alpha = {m[Q4G_K]->out, heads * f}, .beta = {m[Q4G_K]->out, 0},
            .taps = {l->constants, 0}, .a = {l->constants, tapped * f},
            .dt = {l->constants, (tapped + heads) * f}, .norm = {l->constants, (tapped + 2 * heads) * f},
            .history = {s->conv, slot * channels * 3 * f},
            .state = {s->delta, slot * inner * GLLM_QWEN4_DELTA_WIDTH * f},
            .convolved = {g->convolved, 0}, .out = {g->delta_out, 0}
        };
        if (!gllm_qwen4_delta_encode(e, &d)) return false;
        if (output == NULL) return true;
        if (!gllm_qwen4_graph_project(e, l, Q4G_V, g->delta_out)) return false;
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        *output = m[Q4G_V]->out;
        return true;
    }

    if (!gllm_qwen4_graph_project(e, l, Q4G_V, g->mixed)) return false;
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    const GLLMQwen4Attention p = {
        output != NULL ? g->cfg.heads : 0, g->cfg.kv_heads, g->cfg.head_dim, position + 1, g->cfg.rope_pairs,
        g->cfg.epsilon, g->cfg.qsa_scale
    };
    const NSUInteger offset = 2 * (NSUInteger)s->length * l->slot * g->kv_width * sizeof(float);
    if (output == NULL) {
        // Zero query heads dispatches only the key/value groups.
        gllm_qwen4_attention_prepare(e, &p, m[Q4G_Q]->out, m[Q4G_K]->out, m[Q4G_V]->out,
            s->kv, offset, l->constants, g->rope);
        return true;
    }
    gllm_qwen4_attention_encode(e, &p, m[Q4G_Q]->out, m[Q4G_K]->out, m[Q4G_V]->out,
        s->kv, offset, l->constants, g->rope, g->scores, g->attention_out);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (!gllm_qwen4_graph_project(e, l, Q4G_O, g->attention_out)) return false;
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    *output = m[Q4G_O]->out;
    return true;
}

static bool gllm_qwen4_graph_ffn(id<MTLComputeCommandEncoder> e, GLLMQwen4Graph* g, const GLLMQwen4GraphLayer* l) {
    GLLMMetalWeight* const* m = l->matrix;
    if (m[Q4G_SHARED_GATE] != NULL) {
        if (!gllm_qwen4_graph_project(e, l, Q4G_SHARED_GATE, g->mixed) ||
            !gllm_qwen4_graph_project(e, l, Q4G_SHARED_UP, g->mixed) ||
            (m[Q4G_SHARED_IN] != NULL && !gllm_qwen4_graph_project(e, l, Q4G_SHARED_IN, g->mixed))) return false;
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        gllm_metal_encode_silu(e, m[Q4G_SHARED_GATE]->out, m[Q4G_SHARED_UP]->out,
            m[Q4G_SHARED_GATE]->out, (uint32_t)m[Q4G_SHARED_GATE]->rows);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (!gllm_qwen4_graph_project(e, l, Q4G_SHARED_DOWN, m[Q4G_SHARED_GATE]->out)) return false;
    }
    if (!gllm_inkling_graph_moe_encode(e, l->moe, g->moe, g->mixed, 0, g->routed, 0)) return false;
    if (m[Q4G_SHARED_GATE] != NULL) {
        const uint32_t p[] = {g->cfg.dim, m[Q4G_SHARED_IN] != NULL};
        [e setComputePipelineState:gllm_qwen4_graph_add_shared];
        [e setBuffer:g->routed offset:0 atIndex:0];
        [e setBuffer:m[Q4G_SHARED_DOWN]->out offset:0 atIndex:1];
        [e setBuffer:m[Q4G_SHARED_IN] != NULL ? m[Q4G_SHARED_IN]->out : m[Q4G_SHARED_DOWN]->out offset:0 atIndex:2];
        [e setBytes:p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((g->cfg.dim + 127) / 128, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    return true;
}

static bool gllm_qwen4_graph_encode(id<MTLComputeCommandEncoder> e, GLLMQwen4Graph* g,
        GLLMQwen4GraphState* s, uint32_t position, bool project, bool select, uint32_t recent_count, float penalty) {
    const NSUInteger wide_bytes = (NSUInteger)g->cfg.dim * g->cfg.streams * sizeof(float);
    for (uint32_t i = 0; i < g->cfg.layers; i++) {
        const GLLMQwen4GraphLayer* l = &g->layers[i];
        if ((int32_t)i == g->cfg.ple_layer &&
            !gllm_qwen4_ple_encode(e, g->ple, g->ple_embedding, g->residual, s->ple, position)) return false;
        if (!gllm_qwen4_hc_encode_mix(e, &g->hc, g->residual, l->normals, 0,
            l->matrix[Q4G_ATTN_DOWN], l->matrix[Q4G_ATTN_UP],
            l->type[Q4G_ATTN_DOWN], l->type[Q4G_ATTN_UP], g->normalized, g->mixed)) return false;
        // Intermediate prompt tokens only need the final layer's attention history.
        const bool cache_only = !project && i + 1 == g->cfg.layers;
        id<MTLBuffer> attention;
        if (!gllm_qwen4_graph_attention(e, g, l, s, position, cache_only ? NULL : &attention)) return false;
        if (cache_only) return true;
        gllm_qwen4_hc_encode_scatter(e, &g->hc, g->residual, attention, l->matrix[Q4G_ATTN_DOWN]->out);
        if (!gllm_qwen4_hc_encode_mix(e, &g->hc, g->residual, l->normals, wide_bytes,
            l->matrix[Q4G_FFN_DOWN], l->matrix[Q4G_FFN_UP],
            l->type[Q4G_FFN_DOWN], l->type[Q4G_FFN_UP], g->normalized, g->mixed)) return false;
        if (!gllm_qwen4_graph_ffn(e, g, l)) return false;
        gllm_qwen4_hc_encode_scatter(e, &g->hc, g->residual, g->routed, l->matrix[Q4G_FFN_DOWN]->out);
    }
    if (!gllm_qwen4_hc_encode_mix(e, &g->hc, g->residual, g->gamma, 0,
        g->head_down, g->head_up, g->head_down_type, g->head_up_type, g->normalized, g->mixed)) return false;
    bool projected = g->output_type == 14 && gllm_qwen4_encode_head(e, g->output, g->mixed, g->output->out);
    if (!projected && !gllm_qwen4_project(e, g->output, g->output_type, g->mixed)) return false;
    if (select) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Attention scores are dead after the last layer. Reuse that private
        // buffer for one winner per 4096 vocabulary entries.
        uint32_t rows = g->output->rows;
        if (gllm_qwen4_dense_available && rows >= 16384 &&
            [g->scores length] >= ((rows + 4095) / 4096) * sizeof(GLLMArgmaxResult)) {
            gllm_parallel_argmax(e, g->output->out, g->scores, g->argmax, g->recent,
                rows, recent_count, penalty, true);
        } else {
            gllm_metal_encode_argmax_recent_to(e, g->output, g->output->out, 0, g->argmax, 0,
                g->recent, 0, recent_count, penalty);
        }
    }
    return true;
}

static bool gllm_qwen4_graph_step(void* handle, void* state, uint32_t position,
        const float* embedding, const float* ple_embedding, const float* rope,
        const uint32_t* recent, uint32_t recent_count, float repeat_penalty, bool project, uint32_t* token_id, float* logits) {
    @autoreleasepool {
        GLLMQwen4Graph* g = handle;
        GLLMQwen4GraphState* s = state;
        if (g == NULL || s == NULL || s->owner != g || embedding == NULL ||
            (g->cfg.rope_pairs != 0 && rope == NULL) || (g->ple != NULL && ple_embedding == NULL) ||
            (project && token_id == NULL && logits == NULL) || recent_count > GLLM_REPEAT_WINDOW ||
            (recent_count != 0 && recent == NULL) || !isfinite(repeat_penalty) || repeat_penalty <= 0) return false;
        @synchronized(gllm_queue) {
            if (s->failed || position != s->next || position >= s->length) return false;
            uint64_t start = gllm_qwen4_graph_now();
            id<MTLCommandBuffer> cb = [g->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (e == nil) return false;
            const NSUInteger dim_bytes = (NSUInteger)g->cfg.dim * sizeof(float);
            uint8_t* residual = [g->residual contents];
            for (uint32_t i = 0; i < g->cfg.streams; i++) memcpy(residual + i * dim_bytes, embedding, dim_bytes);
            if (g->ple != NULL) memcpy([g->ple_embedding contents], ple_embedding, dim_bytes);
            if (g->cfg.rope_pairs != 0) memcpy([g->rope contents], rope, 2 * g->cfg.rope_pairs * sizeof(float));
            if (recent_count != 0) memcpy([g->recent contents], recent, recent_count * sizeof(uint32_t));
            bool encoded = gllm_qwen4_graph_encode(e, g, s, position, project, project && token_id != NULL, recent_count, repeat_penalty);
            [e endEncoding];
            if (!encoded) return false;
            uint64_t encoded_at = gllm_qwen4_graph_now();
            [cb commit];
            [cb waitUntilCompleted];
            uint64_t completed_at = gllm_qwen4_graph_now();
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                s->failed = true;
                gllm_set_error(@"resident Qwen4 decode failed", [cb error]);
                return false;
            }
            if (token_id != NULL) *token_id = ((const GLLMArgmaxResult*)[g->argmax contents])->index;
            if (logits != NULL) memcpy(logits, [g->output->out contents], (NSUInteger)g->output->rows * sizeof(float));
            s->stats.encode_ms += (encoded_at - start) / 1e6;
            s->stats.wait_ms += (completed_at - encoded_at) / 1e6;
            CFTimeInterval gpu_start = [cb GPUStartTime], gpu_end = [cb GPUEndTime];
            if (gpu_start > 0 && gpu_end > gpu_start) s->stats.gpu_ms += (gpu_end - gpu_start) * 1e3;
            s->stats.steps++;
            s->next++;
            return true;
        }
    }
}
