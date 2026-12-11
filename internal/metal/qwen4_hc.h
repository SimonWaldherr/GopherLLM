// Qwen4's residual mixer operates on resident buffers. The rank activation
// overwrites only the down-projection rows; its injection rows remain live
// until the sublayer result is scattered back into the residual.
typedef struct {
    uint32_t dim, streams, rank;
    float epsilon;
} GLLMQwen4HCShape;

static id<MTLComputePipelineState> gllm_qwen4_hc_norm_pipe;
static id<MTLComputePipelineState> gllm_qwen4_hc_silu_pipe;
static id<MTLComputePipelineState> gllm_qwen4_hc_mix_pipe;
static id<MTLComputePipelineState> gllm_qwen4_hc_scatter_pipe;
static id<MTLComputePipelineState> gllm_qwen4_hc_q4_mix_pipe;
static id<MTLComputePipelineState> gllm_qwen4_hc_q6_mix_pipe;
static bool gllm_qwen4_dense_available;

static bool gllm_qwen4_hc_init(const char* source) {
    if (!gllm_metal_init() || source == NULL) return false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            NSError* error = nil;
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) {
                [options setMathMode:MTLMathModeSafe];
            } else
#endif
            {
                #pragma clang diagnostic push
                #pragma clang diagnostic ignored "-Wdeprecated-declarations"
                [options setFastMathEnabled:NO];
                #pragma clang diagnostic pop
            }
            id<MTLLibrary> library = [gllm_device newLibraryWithSource:[NSString stringWithUTF8String:source]
                options:options error:&error];
            [options release];
            NSString* names[] = {@"qwen4_hc_normalize", @"qwen4_hc_silu", @"qwen4_hc_mix",
                @"qwen4_hc_scatter", @"qwen4_hc_q6_mix", @"qwen4_hc_q4_mix"};
            id<MTLComputePipelineState> compiled[sizeof(names) / sizeof(*names)] = {};
            for (NSUInteger i = 0; i < sizeof(compiled) / sizeof(*compiled); i++) {
                id<MTLFunction> fn = [library newFunctionWithName:names[i]];
                if (fn != nil) compiled[i] = [gllm_device newComputePipelineStateWithFunction:fn error:&error];
                [fn release];
                if (compiled[i] == nil || [compiled[i] threadExecutionWidth] != 32 ||
                    [compiled[i] maxTotalThreadsPerThreadgroup] < 128) {
                    for (NSUInteger j = 0; j <= i; j++) [compiled[j] release];
                    [library release];
                    gllm_set_error(@"failed to initialize Qwen4 HC", error);
                    return;
                }
            }
            [library release];
            gllm_qwen4_hc_norm_pipe = compiled[0];
            gllm_qwen4_hc_silu_pipe = compiled[1];
            gllm_qwen4_hc_mix_pipe = compiled[2];
            gllm_qwen4_hc_scatter_pipe = compiled[3];
            gllm_qwen4_hc_q6_mix_pipe = compiled[4];
            gllm_qwen4_hc_q4_mix_pipe = compiled[5];
            gllm_qwen4_dense_available = gllm_decode_init();
        }
    });
    return gllm_qwen4_hc_norm_pipe != nil;
}

static bool gllm_qwen4_hc_weight(const GLLMMetalWeight* w, uint32_t type, uint32_t rows, uint32_t cols) {
    if (w == NULL || w->weights == nil || w->out == nil || w->rows != (int)rows || w->cols != (int)cols) return false;
    switch (type) {
        case 8: return cols % 32 == 0 && w->row_bytes == (int)(cols / 32 * 34);
        case 12: return cols % 256 == 0 && w->row_bytes == (int)(cols / 256 * 144);
        case 14: return cols % 256 == 0 && w->row_bytes == (int)(cols / 256 * 210);
        default: return false;
    }
}

// For single-token projections, let eight lanes share a K-quant block.
// Retain the general projection for other formats and unaligned views.
static bool gllm_qwen4_project(id<MTLComputeCommandEncoder> e, GLLMMetalWeight* w,
        uint32_t type, id<MTLBuffer> input) {
    if (gllm_qwen4_dense_available && (type == 12 || type == 14) && !(w->weight_offset & 3)) {
        uint32_t quant = type == 12 ? 4 : 6;
        gllm_decode_quantized_with_pipe(e, w, quant, input, w->out, 4,
            gllm_decode_matvec_pipe(w, quant, true, gllm_dec_q4_words[0] != nil ? GLLMDecWords : GLLMDecDefault));
        return true;
    }
    return gllm_ig_project(e, w, type, input);
}

static bool gllm_qwen4_hc_encode_mix(id<MTLComputeCommandEncoder> enc,
        const GLLMQwen4HCShape* p, id<MTLBuffer> residual, id<MTLBuffer> gamma, NSUInteger gamma_offset,
        GLLMMetalWeight* down, GLLMMetalWeight* up, uint32_t down_type, uint32_t up_type,
        id<MTLBuffer> normalized, id<MTLBuffer> mixed) {
    const MTLSize threads = MTLSizeMake(128, 1, 1);
    [enc setComputePipelineState:gllm_qwen4_hc_norm_pipe];
    [enc setBuffer:residual offset:0 atIndex:0];
    [enc setBuffer:gamma offset:gamma_offset atIndex:1];
    [enc setBuffer:normalized offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(p->streams, 1, 1) threadsPerThreadgroup:threads];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (!gllm_qwen4_project(enc, down, down_type, normalized)) return false;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:gllm_qwen4_hc_silu_pipe];
    [enc setBuffer:down->out offset:0 atIndex:0];
    [enc setBytes:p length:sizeof(*p) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p->rank + 127) / 128, 1, 1) threadsPerThreadgroup:threads];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    id<MTLComputePipelineState> fused_mix = nil;
    if (p->streams == 4 && p->rank == 256) {
        if (up_type == 12) fused_mix = gllm_qwen4_hc_q4_mix_pipe;
        if (up_type == 14) fused_mix = gllm_qwen4_hc_q6_mix_pipe;
    }
    if (fused_mix != nil) {
        [enc setComputePipelineState:fused_mix];
        [enc setBuffer:up->weights offset:up->weight_offset atIndex:0];
        [enc setBuffer:down->out offset:0 atIndex:1];
        [enc setBuffer:normalized offset:0 atIndex:2];
        [enc setBuffer:mixed offset:0 atIndex:3];
        [enc setBytes:p length:sizeof(*p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p->dim + 3) / 4, 1, 1) threadsPerThreadgroup:threads];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return true;
    }

    if (!gllm_ig_project(enc, up, up_type, down->out)) return false;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:gllm_qwen4_hc_mix_pipe];
    [enc setBuffer:normalized offset:0 atIndex:0];
    [enc setBuffer:up->out offset:0 atIndex:1];
    [enc setBuffer:mixed offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p->dim + 127) / 128, 1, 1) threadsPerThreadgroup:threads];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

static void gllm_qwen4_hc_encode_scatter(id<MTLComputeCommandEncoder> enc,
        const GLLMQwen4HCShape* p, id<MTLBuffer> residual, id<MTLBuffer> update, id<MTLBuffer> projected) {
    [enc setComputePipelineState:gllm_qwen4_hc_scatter_pipe];
    [enc setBuffer:residual offset:0 atIndex:0];
    [enc setBuffer:update offset:0 atIndex:1];
    [enc setBuffer:projected offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p->dim + 127) / 128, p->streams, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// Standalone wrapper for kernel parity and timing. A resident graph calls the
// encoders directly, reusing its own residual, normalized and mixed buffers.
typedef struct {
    GLLMQwen4HCShape shape;
    GLLMMetalWeight *down, *up;
    uint32_t down_type, up_type;
    bool inject;
    id<MTLBuffer> residual, gamma, normalized, mixed, update;
} GLLMQwen4HC;

static void gllm_qwen4_hc_release(void* handle) {
    GLLMQwen4HC* h = handle;
    if (h == NULL) return;
    [h->residual release]; [h->gamma release]; [h->normalized release];
    [h->mixed release]; [h->update release];
    free(h);
}

static void* gllm_qwen4_hc_new(void* down_handle, void* up_handle, uint32_t down_type, uint32_t up_type,
        uint32_t dim, uint32_t streams, float epsilon, const float* gamma) {
    @autoreleasepool {
        GLLMMetalWeight *down = down_handle, *up = up_handle;
        if (down == NULL || up == NULL || down == up || gamma == NULL || gllm_qwen4_hc_norm_pipe == nil ||
                dim == 0 || streams == 0 || streams > 16 || !isfinite(epsilon) || epsilon <= 0 ||
                dim > INT32_MAX / streams || up->cols <= 0 || up->cols > INT32_MAX - (int)streams) return NULL;
        uint32_t width = dim * streams;
        bool inject = down->rows == up->cols + (int)streams;
        if (!gllm_qwen4_hc_weight(down, down_type, up->cols + (inject ? streams : 0), width) ||
            !gllm_qwen4_hc_weight(up, up_type, width, up->cols)) return NULL;
        GLLMQwen4HC* h = calloc(1, sizeof(*h));
        if (h == NULL) return NULL;
        h->shape = (GLLMQwen4HCShape){dim, streams, (uint32_t)up->cols, epsilon};
        h->down = down;
        h->up = up;
        h->down_type = down_type;
        h->up_type = up_type;
        h->inject = inject;
        NSUInteger wide_bytes = (NSUInteger)width * sizeof(float), dim_bytes = (NSUInteger)dim * sizeof(float);
        h->residual = [gllm_device newBufferWithLength:wide_bytes options:MTLResourceStorageModeShared];
        h->gamma = [gllm_device newBufferWithBytes:gamma length:wide_bytes options:MTLResourceStorageModeShared];
        h->normalized = [gllm_device newBufferWithLength:wide_bytes options:MTLResourceStorageModePrivate];
        h->mixed = [gllm_device newBufferWithLength:dim_bytes options:MTLResourceStorageModeShared];
        if (inject) h->update = [gllm_device newBufferWithLength:dim_bytes options:MTLResourceStorageModeShared];
        if (h->residual == nil || h->gamma == nil || h->normalized == nil || h->mixed == nil ||
                (inject && h->update == nil)) {
            gllm_qwen4_hc_release(h);
            return NULL;
        }
        return h;
    }
}

static bool gllm_qwen4_hc_step(void* handle, float* residual, float* mixed,
        const float* update, double* gpu_seconds) {
    @autoreleasepool {
        GLLMQwen4HC* h = handle;
        if (h == NULL || residual == NULL || mixed == NULL || (update != NULL && !h->inject)) return false;
        const GLLMQwen4HCShape* p = &h->shape;
        NSUInteger dim_bytes = (NSUInteger)p->dim * sizeof(float);
        @synchronized(gllm_queue) {
            memcpy([h->residual contents], residual, p->streams * dim_bytes);
            if (update != NULL) memcpy([h->update contents], update, dim_bytes);
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (e == nil) return false;
            if (!gllm_qwen4_hc_encode_mix(e, p, h->residual, h->gamma, 0,
                h->down, h->up, h->down_type, h->up_type, h->normalized, h->mixed)) {
                [e endEncoding];
                return false;
            }
            if (update != NULL) gllm_qwen4_hc_encode_scatter(e, p, h->residual, h->update, h->down->out);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                gllm_set_error(@"Qwen4 HC failed", [cb error]);
                return false;
            }
            memcpy(mixed, [h->mixed contents], dim_bytes);
            if (update != NULL) memcpy(residual, [h->residual contents], p->streams * dim_bytes);
            if (gpu_seconds != NULL) *gpu_seconds = [cb GPUEndTime] - [cb GPUStartTime];
            return true;
        }
    }
}
