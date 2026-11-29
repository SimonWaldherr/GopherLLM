// One sparse Inkling FFN encoded entirely against GPU buffers. The graph
// owns one scratch allocation and reuses it after each layer barrier.
typedef struct {
    uint32_t dim, experts, count;
    float scale;
} GLLMInklingRouterParams;

typedef struct {
    const GLLMInklingExperts* bank;
    id<MTLBuffer> routing;
    GLLMInklingRouterParams params;
} GLLMInklingGraphMoE;

typedef struct {
    id<MTLBuffer> scores, choices, hidden, down;
    uint32_t dim, hidden_width, experts, count;
} GLLMInklingGraphMoEScratch;

static GLLMInklingGraphMoE* gllm_inkling_graph_moe_new(const GLLMInklingExperts* bank,
        const float* router, const float* correction, const float* gate_scales,
        const float* down_scales, uint32_t top_k, float scale) {
    @autoreleasepool {
        if (bank == NULL || router == NULL || top_k == 0 || top_k > bank->experts ||
            top_k > GLLM_INKLING_MAX_EXPERTS || !isfinite(scale)) return NULL;
        const NSUInteger router_elems = (NSUInteger)bank->params.dim * bank->experts;
        const NSUInteger elems = router_elems + 3 * (NSUInteger)bank->experts;
        if (elems > [gllm_device maxBufferLength] / sizeof(float)) return NULL;
        GLLMInklingGraphMoE* moe = calloc(1, sizeof(*moe));
        if (moe == NULL) return NULL;
        moe->routing = [gllm_device newBufferWithLength:elems * sizeof(float) options:MTLResourceStorageModeShared];
        if (moe->routing == nil) { free(moe); return NULL; }
        moe->bank = bank;
        moe->params = (GLLMInklingRouterParams){bank->params.dim, bank->experts, top_k, scale};
        float* packed = [moe->routing contents];
        memcpy(packed, router, router_elems * sizeof(float));
        float* corr = packed + router_elems;
        float* gate = corr + bank->experts;
        float* down = gate + bank->experts;
        for (uint32_t i = 0; i < bank->experts; ++i) {
            corr[i] = correction != NULL ? correction[i] : 0.0f;
            gate[i] = gate_scales != NULL ? gate_scales[i] : 1.0f;
            down[i] = down_scales != NULL ? down_scales[i] : 1.0f;
        }
        return moe;
    }
}

static void gllm_inkling_graph_moe_release(GLLMInklingGraphMoE* moe) {
    if (moe == NULL) return;
    [moe->routing release];
    free(moe);
}

static void gllm_inkling_graph_moe_scratch_release(GLLMInklingGraphMoEScratch* s) {
    if (s == NULL) return;
    [s->scores release];
    [s->choices release];
    [s->hidden release];
    [s->down release];
    free(s);
}

static GLLMInklingGraphMoEScratch* gllm_inkling_graph_moe_scratch_new(
        uint32_t dim, uint32_t hidden, uint32_t experts, uint32_t top_k) {
    @autoreleasepool {
        if (dim == 0 || hidden == 0 || experts == 0 || top_k == 0 || top_k > experts ||
            top_k > GLLM_INKLING_MAX_EXPERTS) return NULL;
        NSUInteger scores_bytes = (NSUInteger)experts * sizeof(float);
        NSUInteger choices_bytes = (NSUInteger)top_k * sizeof(GLLMInklingChoice);
        NSUInteger hidden_bytes = (NSUInteger)hidden * top_k * sizeof(float);
        NSUInteger down_bytes = (NSUInteger)dim * top_k * sizeof(float);
        if (scores_bytes + choices_bytes + hidden_bytes + down_bytes > GLLM_INKLING_SCRATCH) return NULL;
        GLLMInklingGraphMoEScratch* s = calloc(1, sizeof(*s));
        if (s == NULL) return NULL;
        s->dim = dim;
        s->hidden_width = hidden;
        s->experts = experts;
        s->count = top_k;
        s->scores = [gllm_device newBufferWithLength:scores_bytes options:MTLResourceStorageModePrivate];
        s->choices = [gllm_device newBufferWithLength:choices_bytes options:MTLResourceStorageModePrivate];
        s->hidden = [gllm_device newBufferWithLength:hidden_bytes options:MTLResourceStorageModePrivate];
        s->down = [gllm_device newBufferWithLength:down_bytes options:MTLResourceStorageModePrivate];
        if (s->scores == nil || s->choices == nil || s->hidden == nil || s->down == nil) {
            gllm_inkling_graph_moe_scratch_release(s);
            return NULL;
        }
        return s;
    }
}

static bool gllm_inkling_graph_moe_encode(id<MTLComputeCommandEncoder> enc,
        const GLLMInklingGraphMoE* moe, const GLLMInklingGraphMoEScratch* s,
        id<MTLBuffer> input, NSUInteger input_offset, id<MTLBuffer> output, NSUInteger output_offset) {
    if (enc == nil || moe == NULL || s == NULL || input == nil || output == nil ||
        gllm_inkling_router_scores == nil || gllm_inkling_router_choices == nil) return false;
    GLLMInklingRouterParams route = moe->params;
    GLLMInklingParams experts = moe->bank->params;
    NSUInteger bytes = (NSUInteger)route.dim * sizeof(float);
    if (route.dim > s->dim || route.experts > s->experts || route.count > s->count || experts.hidden > s->hidden_width ||
        input_offset % sizeof(float) != 0 || input_offset > [input length] || bytes > [input length] - input_offset ||
        output_offset % sizeof(float) != 0 || output_offset > [output length] || bytes > [output length] - output_offset) return false;
    [enc setComputePipelineState:gllm_inkling_router_scores];
    [enc setBuffer:moe->routing offset:0 atIndex:0];
    [enc setBuffer:input offset:input_offset atIndex:1];
    [enc setBuffer:s->scores offset:0 atIndex:2];
    [enc setBytes:&route length:sizeof(route) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((route.experts + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:gllm_inkling_router_choices];
    [enc setBuffer:moe->routing offset:0 atIndex:0];
    [enc setBuffer:s->scores offset:0 atIndex:1];
    [enc setBuffer:s->choices offset:0 atIndex:2];
    [enc setBytes:&route length:sizeof(route) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    experts.count = route.count;
    experts.batch = 1;
    gllm_inkling_encode_packed_experts(enc, moe->bank, &experts, input, input_offset, s->choices, s->hidden,
        s->down, output, output_offset);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}
