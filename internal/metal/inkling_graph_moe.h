// A sparse FFN encoded entirely against GPU buffers. The graph
// owns one scratch allocation and reuses it after each layer barrier.
typedef struct {
    uint32_t dim, experts, count;
    float scale;
    uint32_t batch, raw_logits;
    float min_sum;
} GLLMInklingRouterParams;

typedef struct {
    const GLLMInklingExperts* bank;
    id<MTLBuffer> routing;
    NSUInteger routing_offset;
    id<MTLComputePipelineState> group_gate_up, group_down; // Borrowed from the expert pipeline cache.
    GLLMInklingRouterParams params;
    bool minicpm5;
} GLLMInklingGraphMoE;

typedef struct {
    id<MTLBuffer> scores, choices, hidden, down, sorted, groups, dispatch;
    uint32_t dim, hidden_width, experts, count, batch;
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
        moe->group_gate_up = gllm_inkling_expert_pipeline(bank->params.gate_up_type, false, true);
        moe->group_down = gllm_inkling_expert_pipeline(bank->params.down_type, true, true);
        moe->params = (GLLMInklingRouterParams){bank->params.dim, bank->experts, top_k, scale, 1, 0, 0};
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

// The published Qwen4 router has no correction, expert bias or separate
// quantization scales. Its F32 router matrix can alias the original GGUF.
static GLLMInklingGraphMoE* gllm_qwen4_graph_moe_new(const GLLMInklingExperts* bank,
        const float* router, bool borrow, uint32_t top_k, float scale) {
    @autoreleasepool {
        if (bank == NULL || bank->separate_up == nil || router == NULL || top_k == 0 || top_k > bank->experts ||
            top_k > GLLM_INKLING_MAX_EXPERTS || !isfinite(scale)) return NULL;
        GLLMInklingGraphMoE* moe = calloc(1, sizeof(*moe));
        if (moe == NULL) return NULL;
        NSUInteger bytes = (NSUInteger)bank->params.dim * bank->experts * sizeof(float);
        moe->routing = gllm_metal_new_weight_buffer(router, bytes, borrow, &moe->routing_offset);
        if (moe->routing == nil) { free(moe); return NULL; }
        moe->bank = bank;
        moe->params = (GLLMInklingRouterParams){bank->params.dim, bank->experts, top_k, scale, 1, 1, 0};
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
    [s->sorted release];
    [s->groups release];
    [s->dispatch release];
    free(s);
}

static NSUInteger gllm_inkling_graph_moe_scratch_bytes(uint32_t dim, uint32_t hidden, uint32_t experts,
        uint32_t top_k, uint32_t batch) {
    NSUInteger pairs = (NSUInteger)top_k * batch;
    NSUInteger bytes = (NSUInteger)experts * batch * sizeof(float) + pairs * sizeof(GLLMInklingChoice) +
        pairs * ((NSUInteger)hidden + dim) * sizeof(float);
    if (batch > 1) {
        bytes += pairs * (sizeof(GLLMInklingChoice) + 2 * sizeof(uint32_t)) + 2 * sizeof(MTLDispatchThreadgroupsIndirectArguments);
    }
    return bytes;
}

static GLLMInklingGraphMoEScratch* gllm_inkling_graph_moe_scratch_new(
        uint32_t dim, uint32_t hidden, uint32_t experts, uint32_t top_k, uint32_t batch) {
    @autoreleasepool {
        if (dim == 0 || hidden == 0 || experts == 0 || top_k == 0 || top_k > experts ||
            top_k > GLLM_INKLING_MAX_EXPERTS || batch == 0 || batch > GLLM_INKLING_GROUP_BATCH ||
            gllm_inkling_graph_moe_scratch_bytes(dim, hidden, experts, top_k, batch) > GLLM_INKLING_SCRATCH) return NULL;
        NSUInteger pairs = (NSUInteger)top_k * batch;
        if (batch > 1 && ((pairs+31)/32)*32 > [gllm_inkling_group_choices maxTotalThreadsPerThreadgroup]) return NULL;
        NSUInteger choice_bytes = pairs * sizeof(GLLMInklingChoice);
        GLLMInklingGraphMoEScratch* s = calloc(1, sizeof(*s));
        if (s == NULL) return NULL;
        s->dim = dim;
        s->hidden_width = hidden;
        s->experts = experts;
        s->count = top_k;
        s->batch = batch;
        s->scores = [gllm_device newBufferWithLength:(NSUInteger)experts * batch * sizeof(float) options:MTLResourceStorageModePrivate];
        s->choices = [gllm_device newBufferWithLength:choice_bytes options:MTLResourceStorageModePrivate];
        s->hidden = [gllm_device newBufferWithLength:pairs * hidden * sizeof(float) options:MTLResourceStorageModePrivate];
        s->down = [gllm_device newBufferWithLength:pairs * dim * sizeof(float) options:MTLResourceStorageModePrivate];
        if (batch > 1) {
            s->sorted = [gllm_device newBufferWithLength:choice_bytes options:MTLResourceStorageModePrivate];
            s->groups = [gllm_device newBufferWithLength:2 * pairs * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
            s->dispatch = [gllm_device newBufferWithLength:2 * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                options:MTLResourceStorageModePrivate];
        }
        if (s->scores == nil || s->choices == nil || s->hidden == nil || s->down == nil ||
            (batch > 1 && (s->sorted == nil || s->groups == nil || s->dispatch == nil))) {
            gllm_inkling_graph_moe_scratch_release(s);
            return NULL;
        }
        return s;
    }
}

static void gllm_inkling_encode_grouped_projection(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline,
        const GLLMInklingGraphMoEScratch* s, id<MTLBuffer> weights, NSUInteger weight_offset,
        id<MTLBuffer> input, NSUInteger input_offset, id<MTLBuffer> out, id<MTLBuffer> table,
        const GLLMInklingParams* p, NSUInteger dispatch_offset) {
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:weights offset:weight_offset atIndex:0];
    [enc setBuffer:input offset:input_offset atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    [enc setBuffer:s->sorted offset:0 atIndex:4];
    [enc setBuffer:table ?: input offset:0 atIndex:5];
    [enc setBuffer:s->groups offset:0 atIndex:6];
    [enc dispatchThreadgroupsWithIndirectBuffer:s->dispatch indirectBufferOffset:dispatch_offset threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void gllm_inkling_encode_grouped_experts(id<MTLComputeCommandEncoder> enc, const GLLMInklingGraphMoE* moe,
        const GLLMInklingGraphMoEScratch* s, const GLLMInklingParams* p, id<MTLBuffer> input, NSUInteger input_offset,
        id<MTLBuffer> out, NSUInteger out_offset) {
    const GLLMInklingExperts* w = moe->bank;
    [enc setComputePipelineState:gllm_inkling_group_choices];
    [enc setBuffer:s->choices offset:0 atIndex:0];
    [enc setBuffer:s->sorted offset:0 atIndex:1];
    [enc setBuffer:s->groups offset:0 atIndex:2];
    [enc setBuffer:s->dispatch offset:0 atIndex:3];
    [enc setBytes:p length:sizeof(*p) atIndex:4];
    uint32_t threads = ((p->count * p->batch + 31) / 32) * 32;
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setBuffer:w->separate_up ?: input offset:w->separate_up_offset atIndex:7];
    gllm_inkling_encode_grouped_projection(enc, moe->group_gate_up, s, w->gate_up, w->gate_up_offset,
        input, input_offset, s->hidden, w->gate_up_table, p, 0);
    gllm_inkling_encode_grouped_projection(enc, moe->group_down, s, w->down, w->down_offset,
        s->hidden, 0, s->down, w->down_table, p, sizeof(MTLDispatchThreadgroupsIndirectArguments));
    gllm_inkling_encode_expert_reduction(enc, p, s->down, out, out_offset);
}

static bool gllm_inkling_graph_moe_encode_rows(id<MTLComputeCommandEncoder> enc,
        const GLLMInklingGraphMoE* moe, const GLLMInklingGraphMoEScratch* s,
        id<MTLBuffer> input, NSUInteger input_offset, id<MTLBuffer> output, NSUInteger output_offset,
        uint32_t batch, bool shared_gate_up, bool paired_down) {
    if (enc == nil || moe == NULL || s == NULL || input == nil || output == nil ||
        gllm_inkling_router_scores == nil || gllm_inkling_router_choices == nil) return false;
    GLLMInklingRouterParams route = moe->params;
    GLLMInklingParams experts = moe->bank->params;
    NSUInteger bytes = (NSUInteger)route.dim * batch * sizeof(float);
    if (batch == 0 || batch > s->batch || route.dim > s->dim || route.experts > s->experts || route.count > s->count ||
        experts.hidden > s->hidden_width ||
        input_offset % sizeof(float) != 0 || input_offset > [input length] || bytes > [input length] - input_offset ||
        output_offset % sizeof(float) != 0 || output_offset > [output length] || bytes > [output length] - output_offset) return false;
    route.batch = batch;
    [enc setComputePipelineState:batch == 1 ? gllm_inkling_router_scores : gllm_inkling_router_scores_batch];
    [enc setBuffer:moe->routing offset:moe->routing_offset atIndex:0];
    [enc setBuffer:input offset:input_offset atIndex:1];
    [enc setBuffer:s->scores offset:0 atIndex:2];
    [enc setBytes:&route length:sizeof(route) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((route.experts + 3) / 4, (batch+3)/4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:moe->minicpm5 ? gllm_minicpm5_router_choices : gllm_inkling_router_choices];
    [enc setBuffer:moe->routing offset:moe->routing_offset atIndex:0];
    [enc setBuffer:s->scores offset:0 atIndex:1];
    [enc setBuffer:s->choices offset:0 atIndex:2];
    [enc setBytes:&route length:sizeof(route) atIndex:3];
    if (moe->minicpm5) {
        [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(batch, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    experts.count = route.count;
    experts.minicpm5 = moe->minicpm5;
    experts.batch = batch;
    experts.shared_gate_up = shared_gate_up;
    experts.paired_down = paired_down && batch > 1 && experts.dim % 2 == 0 &&
        (experts.down_type == 20 || experts.down_type == 40);
    // MiniCPM5 amortizes packed weight loads across tokens sharing an
    // expert. Very short tails cost less without the grouping dispatch.
    if (batch == 1 || route.raw_logits != 0 || (moe->minicpm5 && batch < 8)) {
        gllm_inkling_encode_packed_experts(enc, moe->bank, &experts, input, input_offset, s->choices, s->hidden,
            s->down, output, output_offset);
    } else {
        gllm_inkling_encode_grouped_experts(enc, moe, s, &experts, input, input_offset, output, output_offset);
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

static bool gllm_inkling_graph_moe_encode(id<MTLComputeCommandEncoder> enc,
        const GLLMInklingGraphMoE* moe, const GLLMInklingGraphMoEScratch* s,
        id<MTLBuffer> input, NSUInteger input_offset, id<MTLBuffer> output, NSUInteger output_offset) {
    return gllm_inkling_graph_moe_encode_rows(enc, moe, s, input, input_offset, output, output_offset, 1, false, false);
}

// Small standalone entry point for parity tests. Resident callers own and
// reuse their encoder, router handle and scratch across the graph instead.
static bool gllm_qwen4_routed_expert_matvec(const void* handle, const float* router,
        uint32_t top_k, float scale, const float* x, uint32_t batch, float* out) {
    @autoreleasepool {
        const GLLMInklingExperts* bank = handle;
        if (bank == NULL || router == NULL || x == NULL || out == NULL || batch == 0) return false;
        GLLMInklingGraphMoE* moe = gllm_qwen4_graph_moe_new(bank, router, false, top_k, scale);
        if (moe == NULL) return false;
        GLLMInklingGraphMoEScratch* s = gllm_inkling_graph_moe_scratch_new(bank->params.dim,
            bank->params.hidden, bank->experts, top_k, batch);
        const NSUInteger bytes = (NSUInteger)bank->params.dim * batch * sizeof(float);
        // Include nonzero offsets to exercise the views used by a graph.
        const NSUInteger in_offset = 256, out_offset = in_offset + bytes;
        id<MTLBuffer> io = s != NULL ? [gllm_device newBufferWithLength:out_offset + bytes
            options:MTLResourceStorageModeShared] : nil;
        bool ok = false;
        if (io != nil) {
            memcpy((char*)[io contents] + in_offset, x, bytes);
            @synchronized(gllm_queue) {
                id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (enc != nil) {
                    ok = gllm_inkling_graph_moe_encode_rows(enc, moe, s, io, in_offset, io, out_offset, batch, false, false);
                    [enc endEncoding];
                    if (ok) {
                        [cb commit];
                        [cb waitUntilCompleted];
                        ok = [cb status] == MTLCommandBufferStatusCompleted;
                        if (!ok) gllm_set_error(@"Qwen4 resident expert dispatch failed", [cb error]);
                    }
                }
            }
            if (ok) memcpy(out, (char*)[io contents] + out_offset, bytes);
            [io release];
        }
        gllm_inkling_graph_moe_scratch_release(s);
        gllm_inkling_graph_moe_release(moe);
        return ok;
    }
}
