// This backend borrows packed expert banks from the GGUF file mapping. Only
// routed activations and the reduced projection cross the command boundary.
enum { GLLM_INKLING_MAX_EXPERTS = 32, GLLM_INKLING_BATCH = 32, GLLM_INKLING_GROUP_BATCH = 32, GLLM_INKLING_SCRATCH = 16 << 20 };

typedef struct {
    uint32_t dim, hidden, gate_up_row_bytes, down_row_bytes;
    uint32_t gate_up_type, down_type, count, batch;
    float gate_cap, up_cap;
    uint32_t shared_gate_up;
    uint32_t paired_down;
    uint32_t minicpm5; // Separate up projection, unclipped SwiGLU, add to shared output.
} GLLMInklingParams;

typedef struct {
    uint32_t expert, slot;
    float weight, gate_up_scale, down_scale;
} GLLMInklingChoice;

typedef struct {
    id<MTLBuffer> gate_up, down, separate_up;
    id<MTLBuffer> gate_up_table, down_table;
    id<MTLComputePipelineState> gate_up_pipeline, down_pipeline; // Borrowed from the process-wide cache.
    NSUInteger gate_up_offset, down_offset, separate_up_offset;
    GLLMInklingParams params;
    uint32_t experts;
} GLLMInklingExperts;

static id<MTLComputePipelineState> gllm_inkling_gate_up = nil;
static id<MTLComputePipelineState> gllm_inkling_down = nil;
static id<MTLComputePipelineState> gllm_qwen4_gate_up[2] = {nil};
static id<MTLComputePipelineState> gllm_qwen4_down[2] = {nil};
static id<MTLLibrary> gllm_inkling_library = nil;
static id<MTLComputePipelineState> gllm_inkling_specialized[2][2][41];
static id<MTLComputePipelineState> gllm_inkling_reduce = nil;
static id<MTLComputePipelineState> gllm_inkling_router_scores = nil;
static id<MTLComputePipelineState> gllm_inkling_router_choices = nil;
static id<MTLComputePipelineState> gllm_minicpm5_router_choices = nil;
static id<MTLComputePipelineState> gllm_inkling_router_scores_batch = nil;
static id<MTLComputePipelineState> gllm_inkling_group_choices = nil;
static id<MTLComputePipelineState> gllm_inkling_group_gate_up = nil;
static id<MTLComputePipelineState> gllm_inkling_group_down = nil;
static id<MTLBuffer> gllm_inkling_x = nil;
static id<MTLBuffer> gllm_inkling_hidden = nil;
static id<MTLBuffer> gllm_inkling_down_out = nil;
static id<MTLBuffer> gllm_inkling_out = nil;
static id<MTLBuffer> gllm_inkling_choices = nil;

static id<MTLFunction> gllm_inkling_new_expert_function(id<MTLLibrary> lib, NSString* name, uint32_t type, NSError** error) {
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    [values setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:values error:error];
    [values release];
    return fn;
}

static bool gllm_metal_init_inkling(const char* source) {
    @autoreleasepool {
        if (!gllm_metal_init() || source == NULL) return false;
        NSError* error = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        // Also selects accurate math functions for saturated SiTU inputs.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [options setFastMathEnabled:NO];
#pragma clang diagnostic pop
        id<MTLLibrary> lib = [gllm_device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        [options release];
        if (lib == nil) { gllm_set_error(@"failed to compile Inkling Metal kernels", error); return false; }
        NSString* names[] = {@"inkling_gate_up", @"inkling_down", @"inkling_reduce", @"inkling_router_scores", @"inkling_router_choices",
            @"inkling_router_scores_batch", @"inkling_group_choices", @"minicpm5_router_choices", @"inkling_group_gate_up", @"inkling_group_down"};
        id<MTLComputePipelineState> states[sizeof(names) / sizeof(names[0])] = {nil};
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            id<MTLFunction> function = i < 2 || i >= 8 ? gllm_inkling_new_expert_function(lib, names[i], 0, &error)
                                             : [lib newFunctionWithName:names[i]];
            if (function != nil) states[i] = [gllm_device newComputePipelineStateWithFunction:function error:&error];
            [function release];
            if (states[i] == nil || [states[i] threadExecutionWidth] != 32 || [states[i] maxTotalThreadsPerThreadgroup] < 128) {
                for (size_t j = 0; j <= i; ++j) [states[j] release];
                [lib release];
                gllm_set_error(@"failed to create Inkling Metal pipeline", error);
                return false;
            }
        }
        gllm_inkling_library = lib;
        gllm_inkling_gate_up = states[0];
        gllm_inkling_down = states[1];
        gllm_inkling_reduce = states[2];
        gllm_inkling_router_scores = states[3];
        gllm_inkling_router_choices = states[4];
        gllm_inkling_router_scores_batch = states[5];
        gllm_inkling_group_choices = states[6];
        gllm_minicpm5_router_choices = states[7];
        gllm_inkling_group_gate_up = states[8];
        gllm_inkling_group_down = states[9];
        return true;
    }
}

static id<MTLComputePipelineState> gllm_inkling_expert_pipeline(uint32_t type, bool down, bool grouped) {
    id<MTLComputePipelineState> generic = grouped
        ? (down ? gllm_inkling_group_down : gllm_inkling_group_gate_up)
        : (down ? gllm_inkling_down : gllm_inkling_gate_up);
    switch (type) {
        case 12: // Q4_K
        case 14: // Q6_K
            if (!grouped) return generic;
            break;
        case 8: // Q8_0
        case 17: // IQ2_XS
        case 18: // IQ3_XXS
        case 20: // IQ4_NL
        case 21: // IQ3_S
        case 22: // IQ2_S
        case 40: // NVFP4
            break;
        default:
            return generic;
    }
    @synchronized(gllm_inkling_library) {
        id<MTLComputePipelineState>* entry = &gllm_inkling_specialized[grouped][down][type];
        if (*entry == nil) {
            NSString* name = grouped
                ? (down ? @"inkling_group_down" : @"inkling_group_gate_up")
                : (down ? @"inkling_down" : @"inkling_gate_up");
            NSError* error = nil;
            id<MTLFunction> fn = gllm_inkling_new_expert_function(gllm_inkling_library, name, type, &error);
            id<MTLComputePipelineState> state = fn != nil ? [gllm_device newComputePipelineStateWithFunction:fn error:&error] : nil;
            [fn release];
            if ([state threadExecutionWidth] == 32 && [state maxTotalThreadsPerThreadgroup] >= 128) {
                *entry = state;
            } else {
                [state release];
                *entry = generic;
            }
        }
        return *entry;
    }
    return generic;
}

static void gllm_metal_release_inkling(void* handle) {
    GLLMInklingExperts* w = (GLLMInklingExperts*)handle;
    if (w == NULL) return;
    [w->gate_up release];
    [w->down release];
    [w->separate_up release];
    [w->gate_up_table release];
    [w->down_table release];
    free(w);
}

static void* gllm_metal_new_inkling(const void* gate_up, long gate_up_len, const void* down, long down_len,
        const void* gate_up_table, long gate_up_table_len, const void* down_table, long down_table_len,
        uint32_t experts, const GLLMInklingParams* params, bool no_copy) {
    @autoreleasepool {
        if (gllm_inkling_gate_up == nil || gate_up == NULL || down == NULL || params == NULL) return NULL;
        GLLMInklingExperts* w = calloc(1, sizeof(*w));
        if (w == NULL) return NULL;
        w->experts = experts;
        w->params = *params;
        w->gate_up = gllm_metal_new_weight_buffer(gate_up, gate_up_len, no_copy, &w->gate_up_offset);
        if (w->gate_up != nil) w->down = gllm_metal_new_weight_buffer(down, down_len, no_copy, &w->down_offset);
        if (gate_up_table_len > 0) w->gate_up_table = [gllm_device newBufferWithBytes:gate_up_table length:gate_up_table_len options:MTLResourceStorageModeShared];
        if (down_table_len > 0) w->down_table = [gllm_device newBufferWithBytes:down_table length:down_table_len options:MTLResourceStorageModeShared];
        if (w->gate_up == nil || w->down == nil || (gate_up_table_len > 0 && w->gate_up_table == nil) ||
            (down_table_len > 0 && w->down_table == nil)) {
            gllm_metal_release_inkling(w);
            return NULL;
        }
        w->gate_up_pipeline = gllm_inkling_expert_pipeline(params->gate_up_type, false, false);
        w->down_pipeline = gllm_inkling_expert_pipeline(params->down_type, true, false);
        return w;
    }
}

static id<MTLComputePipelineState> gllm_qwen4_expert_pipeline(NSString* name, uint32_t type,
        id<MTLComputePipelineState>* entry) {
    @synchronized(gllm_inkling_library) {
        if (*entry == nil) {
            NSError* error = nil;
            id<MTLFunction> fn = gllm_inkling_new_expert_function(gllm_inkling_library, name, type, &error);
            id<MTLComputePipelineState> state = fn != nil ? [gllm_device newComputePipelineStateWithFunction:fn error:&error] : nil;
            [fn release];
            if ([state threadExecutionWidth] != 32 || [state maxTotalThreadsPerThreadgroup] < 128) {
                [state release];
                gllm_set_error(@"failed to create Qwen4 expert pipeline", error);
                return nil;
            }
            *entry = state;
        }
        return *entry;
    }
}

static void* gllm_metal_new_qwen4_experts(const void* gate, const void* up, long gate_len,
        const void* down, long down_len, uint32_t experts, const GLLMInklingParams* params, bool no_copy) {
    @autoreleasepool {
        if (gllm_inkling_library == nil || up == NULL || params == NULL) return NULL;
        uint32_t gate_type = params->gate_up_type, down_type = params->down_type;
        id<MTLComputePipelineState> gate_pipeline = gllm_qwen4_expert_pipeline(@"qwen4_gate_up", gate_type,
            &gllm_qwen4_gate_up[gate_type == 12]);
        id<MTLComputePipelineState> down_pipeline = gllm_qwen4_expert_pipeline(@"qwen4_down", down_type,
            &gllm_qwen4_down[down_type == 14]);
        if (gate_pipeline == nil || down_pipeline == nil) return NULL;
        GLLMInklingExperts* w = gllm_metal_new_inkling(gate, gate_len, down, down_len,
            NULL, 0, NULL, 0, experts, params, no_copy);
        if (w == NULL) return NULL;
        w->separate_up = gllm_metal_new_weight_buffer(up, gate_len, no_copy, &w->separate_up_offset);
        if (w->separate_up == nil) { gllm_metal_release_inkling(w); return NULL; }
        w->gate_up_pipeline = gate_pipeline;
        w->down_pipeline = down_pipeline;
        return w;
    }
}

static bool gllm_inkling_buffer(id<MTLBuffer>* slot, NSUInteger length) {
    if (*slot != nil && [*slot length] >= length) return true;
    id<MTLBuffer> next = [gllm_device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (next == nil) return false;
    [*slot release];
    *slot = next;
    return true;
}

static void gllm_inkling_encode_projection(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline,
        id<MTLBuffer> weights, NSUInteger offset, id<MTLBuffer> in, NSUInteger in_offset, id<MTLBuffer> out,
        id<MTLBuffer> choices, id<MTLBuffer> table, const GLLMInklingParams* p, uint32_t rows) {
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:weights offset:offset atIndex:0];
    [enc setBuffer:in offset:in_offset atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    [enc setBuffer:choices offset:0 atIndex:4];
    // All function parameters need a Metal binding. Non-IQ kernels never
    // read from this address.
    [enc setBuffer:table != nil ? table : in offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, p->count * p->batch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gllm_inkling_encode_expert_reduction(id<MTLComputeCommandEncoder> enc, const GLLMInklingParams* p,
        id<MTLBuffer> down, id<MTLBuffer> out, NSUInteger out_offset) {
    [enc setComputePipelineState:gllm_inkling_reduce];
    [enc setBuffer:down offset:0 atIndex:0];
    [enc setBuffer:out offset:out_offset atIndex:1];
    [enc setBytes:p length:sizeof(*p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((p->dim + 127) / 128, p->batch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gllm_inkling_encode_packed_experts(id<MTLComputeCommandEncoder> enc, const GLLMInklingExperts* w,
        const GLLMInklingParams* p, id<MTLBuffer> x, NSUInteger x_offset, id<MTLBuffer> choices,
        id<MTLBuffer> hidden, id<MTLBuffer> down, id<MTLBuffer> out, NSUInteger out_offset) {
    if (w->separate_up != nil) [enc setBuffer:w->separate_up offset:w->separate_up_offset atIndex:6];
    gllm_inkling_encode_projection(enc, w->gate_up_pipeline, w->gate_up, w->gate_up_offset,
        x, x_offset, hidden, choices, w->gate_up_table, p, p->hidden);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    gllm_inkling_encode_projection(enc, w->down_pipeline, w->down, w->down_offset,
        hidden, 0, down, choices, w->down_table, p, p->dim);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    gllm_inkling_encode_expert_reduction(enc, p, down, out, out_offset);
}

static bool gllm_metal_inkling_experts(void* handle, const float* x, const GLLMInklingChoice* choices,
        uint32_t count, uint32_t batch, float* out) {
    @autoreleasepool {
        GLLMInklingExperts* w = (GLLMInklingExperts*)handle;
        if (w == NULL || x == NULL || choices == NULL || out == NULL || count == 0 || count > GLLM_INKLING_MAX_EXPERTS ||
            batch == 0 || batch > GLLM_INKLING_BATCH) return false;
        uint32_t pairs = count * batch;
        for (uint32_t i = 0; i < pairs; ++i) if (choices[i].expert >= w->experts || choices[i].slot >= pairs) return false;
        GLLMInklingParams p = w->params;
        p.count = count;
        p.batch = batch;
        NSUInteger xy = (NSUInteger)p.dim * batch * sizeof(float);
        NSUInteger hidden = (NSUInteger)p.hidden * pairs * sizeof(float);
        NSUInteger down = (NSUInteger)p.dim * pairs * sizeof(float);
        NSUInteger choice_bytes = (NSUInteger)pairs * sizeof(*choices);
        if (2 * xy + hidden + down + choice_bytes > GLLM_INKLING_SCRATCH) return false;
        @synchronized(gllm_queue) {
            if (MAX([gllm_inkling_x length], xy) + MAX([gllm_inkling_out length], xy) +
                MAX([gllm_inkling_hidden length], hidden) + MAX([gllm_inkling_down_out length], down) +
                MAX([gllm_inkling_choices length], choice_bytes) > GLLM_INKLING_SCRATCH) {
                [gllm_inkling_x release]; gllm_inkling_x = nil;
                [gllm_inkling_hidden release]; gllm_inkling_hidden = nil;
                [gllm_inkling_down_out release]; gllm_inkling_down_out = nil;
                [gllm_inkling_out release]; gllm_inkling_out = nil;
                [gllm_inkling_choices release]; gllm_inkling_choices = nil;
            }
            if (!gllm_inkling_buffer(&gllm_inkling_x, xy) || !gllm_inkling_buffer(&gllm_inkling_hidden, hidden) ||
                !gllm_inkling_buffer(&gllm_inkling_down_out, down) || !gllm_inkling_buffer(&gllm_inkling_out, xy) ||
                !gllm_inkling_buffer(&gllm_inkling_choices, choice_bytes)) return false;
            memcpy([gllm_inkling_x contents], x, xy);
            memcpy([gllm_inkling_choices contents], choices, choice_bytes);
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return false;
            gllm_inkling_encode_packed_experts(enc, w, &p, gllm_inkling_x, 0, gllm_inkling_choices,
                gllm_inkling_hidden, gllm_inkling_down_out, gllm_inkling_out, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                gllm_set_error(@"Inkling Metal expert dispatch failed", [cb error]);
                return false;
            }
            memcpy(out, [gllm_inkling_out contents], xy);
            return true;
        }
    }
}
