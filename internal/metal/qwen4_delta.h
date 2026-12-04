// Qwen4's projected Q|K|V, gate, and decay controls are available as
// independent GPU views. The caller owns their storage and the per-slot state.
typedef struct {
    uint32_t heads, groups;
    float epsilon;
} GLLMQwen4DeltaParams;

typedef struct {
    id<MTLBuffer> buffer;
    NSUInteger offset;
} GLLMQwen4DeltaView;

typedef struct {
    GLLMQwen4DeltaParams params;
    GLLMQwen4DeltaView qkv, gate, alpha, beta;
    GLLMQwen4DeltaView taps, a, dt, norm;
    GLLMQwen4DeltaView history, state, convolved, out;
} GLLMQwen4DeltaArgs;

enum { GLLM_QWEN4_DELTA_WIDTH = 128 };
static id<MTLComputePipelineState> gllm_qwen4_delta_conv_pipeline;
static id<MTLComputePipelineState> gllm_qwen4_delta_recurrent_pipeline;

static bool gllm_qwen4_delta_init(const char* source) {
    @autoreleasepool {
        if (!gllm_metal_init()) return false;
        if (gllm_qwen4_delta_recurrent_pipeline != nil) return true;
        NSError* error = nil;
        id<MTLLibrary> library = [gllm_device newLibraryWithSource:[NSString stringWithUTF8String:source]
            options:nil error:&error];
        if (library == nil) {
            gllm_set_error(@"failed to compile Qwen4 DeltaNet", error);
            return false;
        }
        id<MTLFunction> conv_fn = [library newFunctionWithName:@"gllm_qwen4_delta_conv"];
        id<MTLFunction> recurrent_fn = [library newFunctionWithName:@"gllm_qwen4_delta_recurrent"];
        id<MTLComputePipelineState> conv = conv_fn == nil ? nil
            : [gllm_device newComputePipelineStateWithFunction:conv_fn error:&error];
        id<MTLComputePipelineState> recurrent = conv == nil || recurrent_fn == nil ? nil
            : [gllm_device newComputePipelineStateWithFunction:recurrent_fn error:&error];
        [conv_fn release];
        [recurrent_fn release];
        [library release];
        if ([conv threadExecutionWidth] != 32 || [recurrent threadExecutionWidth] != 32 ||
            [conv maxTotalThreadsPerThreadgroup] < GLLM_QWEN4_DELTA_WIDTH ||
            [recurrent maxTotalThreadsPerThreadgroup] < GLLM_QWEN4_DELTA_WIDTH) {
            [conv release];
            [recurrent release];
            gllm_set_error(@"Qwen4 DeltaNet requires 32-lane SIMDs and 128-thread groups", error);
            return false;
        }
        gllm_qwen4_delta_conv_pipeline = conv;
        gllm_qwen4_delta_recurrent_pipeline = recurrent;
        return true;
    }
}

static bool gllm_qwen4_delta_view_fits(GLLMQwen4DeltaView v, NSUInteger count, NSUInteger alignment) {
    return v.buffer != nil && v.offset % alignment == 0 &&
        v.offset <= [v.buffer length] && count * sizeof(float) <= [v.buffer length] - v.offset;
}

static bool gllm_qwen4_delta_valid(GLLMQwen4DeltaParams p) {
    return p.groups > 0 && p.heads > 0 && p.heads <= 256 && p.heads % p.groups == 0 &&
        p.epsilon > 0 && isfinite(p.epsilon);
}

static void gllm_qwen4_delta_bind(id<MTLComputeCommandEncoder> enc, GLLMQwen4DeltaView v, NSUInteger index) {
    [enc setBuffer:v.buffer offset:v.offset atIndex:index];
}

// Encode one chronological token, without allocation or a CPU/GPU wait.
// The mutable views must not overlap any other view. Convolved is reusable
// scratch; history and state belong to this recurrent layer and request.
static bool gllm_qwen4_delta_encode(id<MTLComputeCommandEncoder> enc, const GLLMQwen4DeltaArgs* d) {
    if (enc == nil || d == NULL || gllm_qwen4_delta_recurrent_pipeline == nil ||
        !gllm_qwen4_delta_valid(d->params)) return false;
    const NSUInteger width = GLLM_QWEN4_DELTA_WIDTH;
    const NSUInteger heads = d->params.heads;
    const NSUInteger vectors = heads + 2 * d->params.groups;
    const NSUInteger channels = width * vectors;
    if (!gllm_qwen4_delta_view_fits(d->qkv, channels, 4) ||
        !gllm_qwen4_delta_view_fits(d->gate, heads * width, 4) ||
        !gllm_qwen4_delta_view_fits(d->alpha, heads, 4) ||
        !gllm_qwen4_delta_view_fits(d->beta, heads, 4) ||
        !gllm_qwen4_delta_view_fits(d->taps, 4 * channels, 16) ||
        !gllm_qwen4_delta_view_fits(d->a, heads, 4) ||
        !gllm_qwen4_delta_view_fits(d->dt, heads, 4) ||
        !gllm_qwen4_delta_view_fits(d->norm, width, 4) ||
        !gllm_qwen4_delta_view_fits(d->history, 3 * channels, 4) ||
        !gllm_qwen4_delta_view_fits(d->state, heads * width * width, 16) ||
        !gllm_qwen4_delta_view_fits(d->convolved, channels, 16) ||
        !gllm_qwen4_delta_view_fits(d->out, heads * width, 4)) return false;

    MTLSize threads = MTLSizeMake(width, 1, 1);
    [enc setComputePipelineState:gllm_qwen4_delta_conv_pipeline];
    gllm_qwen4_delta_bind(enc, d->qkv, 0);
    gllm_qwen4_delta_bind(enc, d->taps, 1);
    gllm_qwen4_delta_bind(enc, d->history, 2);
    gllm_qwen4_delta_bind(enc, d->convolved, 3);
    [enc setBytes:&d->params length:sizeof(d->params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(vectors, 1, 1) threadsPerThreadgroup:threads];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:gllm_qwen4_delta_recurrent_pipeline];
    gllm_qwen4_delta_bind(enc, d->convolved, 0);
    gllm_qwen4_delta_bind(enc, d->gate, 1);
    gllm_qwen4_delta_bind(enc, d->alpha, 2);
    gllm_qwen4_delta_bind(enc, d->beta, 3);
    gllm_qwen4_delta_bind(enc, d->a, 4);
    gllm_qwen4_delta_bind(enc, d->dt, 5);
    gllm_qwen4_delta_bind(enc, d->norm, 6);
    gllm_qwen4_delta_bind(enc, d->state, 7);
    gllm_qwen4_delta_bind(enc, d->out, 8);
    [enc setBytes:&d->params length:sizeof(d->params) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1) threadsPerThreadgroup:threads];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

// The standalone harness exercises the same encoder as a resident graph.
typedef struct {
    GLLMQwen4DeltaArgs args;
    id<MTLBuffer> backing;
} GLLMQwen4DeltaHarness;

static GLLMQwen4DeltaView gllm_qwen4_delta_region(NSUInteger* bytes, NSUInteger count) {
    NSUInteger offset = (*bytes + 15) & ~(NSUInteger)15;
    *bytes = offset + count * sizeof(float);
    return (GLLMQwen4DeltaView){nil, offset};
}

static void* gllm_qwen4_delta_contents(GLLMQwen4DeltaView v) {
    return (uint8_t*)[v.buffer contents] + v.offset;
}

static void* gllm_qwen4_delta_new(const float* taps, const float* a, const float* dt, const float* norm,
        uint32_t heads, uint32_t groups, float eps) {
    @autoreleasepool {
        const NSUInteger width = GLLM_QWEN4_DELTA_WIDTH;
        const GLLMQwen4DeltaParams p = {heads, groups, eps};
        if (!gllm_qwen4_delta_valid(p) || gllm_qwen4_delta_recurrent_pipeline == nil) return NULL;
        const NSUInteger channels = width * (heads + 2 * groups);
        GLLMQwen4DeltaHarness* h = calloc(1, sizeof(*h));
        if (h == NULL) return NULL;
        GLLMQwen4DeltaArgs* d = &h->args;
        d->params = p;
        NSUInteger bytes = 0;
        d->qkv = gllm_qwen4_delta_region(&bytes, channels);
        d->gate = gllm_qwen4_delta_region(&bytes, heads * width);
        d->alpha = gllm_qwen4_delta_region(&bytes, heads);
        d->beta = gllm_qwen4_delta_region(&bytes, heads);
        d->taps = gllm_qwen4_delta_region(&bytes, 4 * channels);
        d->a = gllm_qwen4_delta_region(&bytes, heads);
        d->dt = gllm_qwen4_delta_region(&bytes, heads);
        d->norm = gllm_qwen4_delta_region(&bytes, width);
        d->history = gllm_qwen4_delta_region(&bytes, 3 * channels);
        d->state = gllm_qwen4_delta_region(&bytes, heads * width * width);
        d->convolved = gllm_qwen4_delta_region(&bytes, channels);
        d->out = gllm_qwen4_delta_region(&bytes, heads * width);
        h->backing = [gllm_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (h->backing == nil) {
            gllm_set_error(@"failed to allocate Qwen4 DeltaNet state and workspace", nil);
            free(h);
            return NULL;
        }
        GLLMQwen4DeltaView* views[] = {&d->qkv, &d->gate, &d->alpha, &d->beta, &d->taps, &d->a,
            &d->dt, &d->norm, &d->history, &d->state, &d->convolved, &d->out};
        for (size_t i = 0; i < sizeof(views) / sizeof(*views); ++i) views[i]->buffer = h->backing;
        memset(gllm_qwen4_delta_contents(d->state), 0, heads * width * width * sizeof(float));
        memset(gllm_qwen4_delta_contents(d->history), 0, 3 * channels * sizeof(float));
        memcpy(gllm_qwen4_delta_contents(d->taps), taps, 4 * channels * sizeof(float));
        memcpy(gllm_qwen4_delta_contents(d->a), a, heads * sizeof(float));
        memcpy(gllm_qwen4_delta_contents(d->dt), dt, heads * sizeof(float));
        memcpy(gllm_qwen4_delta_contents(d->norm), norm, width * sizeof(float));
        return h;
    }
}

static void gllm_qwen4_delta_release(void* handle) {
    GLLMQwen4DeltaHarness* h = (GLLMQwen4DeltaHarness*)handle;
    if (h == NULL) return;
    [h->backing release];
    free(h);
}

static bool gllm_qwen4_delta_step(void* handle, const float* qkv, const float* gate,
        const float* alpha, const float* beta, float* out, double* seconds) {
    @autoreleasepool {
        GLLMQwen4DeltaHarness* h = (GLLMQwen4DeltaHarness*)handle;
        if (h == NULL) return false;
        GLLMQwen4DeltaArgs* d = &h->args;
        const NSUInteger width = GLLM_QWEN4_DELTA_WIDTH;
        const NSUInteger heads = d->params.heads;
        const NSUInteger channels = width * (heads + 2 * d->params.groups);
        memcpy(gllm_qwen4_delta_contents(d->qkv), qkv, channels * sizeof(float));
        memcpy(gllm_qwen4_delta_contents(d->gate), gate, heads * width * sizeof(float));
        memcpy(gllm_qwen4_delta_contents(d->alpha), alpha, heads * sizeof(float));
        memcpy(gllm_qwen4_delta_contents(d->beta), beta, heads * sizeof(float));

        id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        bool encoded = gllm_qwen4_delta_encode(enc, d);
        [enc endEncoding];
        if (!encoded) return false;
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            gllm_set_error(@"Qwen4 DeltaNet command failed", [cb error]);
            return false;
        }
        memcpy(out, gllm_qwen4_delta_contents(d->out), heads * width * sizeof(float));
        *seconds = [cb GPUEndTime] - [cb GPUStartTime];
        return true;
    }
}

static bool gllm_qwen4_delta_state(void* handle, float* conv, float* state) {
    const GLLMQwen4DeltaHarness* h = (const GLLMQwen4DeltaHarness*)handle;
    if (h == NULL) return false;
    const GLLMQwen4DeltaArgs* d = &h->args;
    const NSUInteger width = GLLM_QWEN4_DELTA_WIDTH;
    const NSUInteger heads = d->params.heads;
    const NSUInteger channels = width * (heads + 2 * d->params.groups);
    memcpy(conv, gllm_qwen4_delta_contents(d->history), 3 * channels * sizeof(float));
    memcpy(state, gllm_qwen4_delta_contents(d->state), heads * width * width * sizeof(float));
    return true;
}
