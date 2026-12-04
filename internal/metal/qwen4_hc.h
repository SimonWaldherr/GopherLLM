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
static id<MTLComputePipelineState> gllm_qwen4_hc_q6_mix_pipe;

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
            NSString* names[] = {@"qwen4_hc_normalize", @"qwen4_hc_silu", @"qwen4_hc_mix", @"qwen4_hc_scatter", @"qwen4_hc_q6_mix"};
            id<MTLComputePipelineState> compiled[5] = {};
            for (int i = 0; i < 5; i++) {
                id<MTLFunction> fn = [library newFunctionWithName:names[i]];
                if (fn != nil) compiled[i] = [gllm_device newComputePipelineStateWithFunction:fn error:&error];
                [fn release];
                if (compiled[i] == nil || [compiled[i] threadExecutionWidth] != 32 ||
                    [compiled[i] maxTotalThreadsPerThreadgroup] < 128) {
                    for (int j = 0; j <= i; j++) [compiled[j] release];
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
        }
    });
    return gllm_qwen4_hc_norm_pipe != nil;
}

static void gllm_qwen4_hc_encode_mix(id<MTLComputeCommandEncoder> enc,
        const GLLMQwen4HCShape* p, id<MTLBuffer> residual, id<MTLBuffer> gamma, NSUInteger gamma_offset,
        GLLMMetalWeight* down, GLLMMetalWeight* up, uint32_t up_type,
        id<MTLBuffer> normalized, id<MTLBuffer> mixed) {
    const MTLSize threads = MTLSizeMake(128, 1, 1);
    [enc setComputePipelineState:gllm_qwen4_hc_norm_pipe];
    [enc setBuffer:residual offset:0 atIndex:0];
    [enc setBuffer:gamma offset:gamma_offset atIndex:1];
    [enc setBuffer:normalized offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(p->streams, 1, 1) threadsPerThreadgroup:threads];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    gllm_metal_encode_q8_0_to(enc, down, normalized, down->out, 1);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:gllm_qwen4_hc_silu_pipe];
    [enc setBuffer:down->out offset:0 atIndex:0];
    [enc setBytes:p length:sizeof(*p) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p->rank + 127) / 128, 1, 1) threadsPerThreadgroup:threads];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (up_type == 14 && p->streams == 4 && p->rank == 256) {
        [enc setComputePipelineState:gllm_qwen4_hc_q6_mix_pipe];
        [enc setBuffer:up->weights offset:up->weight_offset atIndex:0];
        [enc setBuffer:down->out offset:0 atIndex:1];
        [enc setBuffer:normalized offset:0 atIndex:2];
        [enc setBuffer:mixed offset:0 atIndex:3];
        [enc setBytes:p length:sizeof(*p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p->dim + 3) / 4, 1, 1) threadsPerThreadgroup:threads];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }

    if (up_type == 14) {
        gllm_metal_encode_q6k(enc, up, down->out, 4);
    } else {
        gllm_metal_encode_q8_0_to(enc, up, down->out, up->out, 1);
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:gllm_qwen4_hc_mix_pipe];
    [enc setBuffer:normalized offset:0 atIndex:0];
    [enc setBuffer:up->out offset:0 atIndex:1];
    [enc setBuffer:mixed offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p->dim + 127) / 128, 1, 1) threadsPerThreadgroup:threads];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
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
    uint32_t up_type;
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

static void* gllm_qwen4_hc_new(void* down_handle, void* up_handle, uint32_t up_type,
        uint32_t dim, uint32_t streams, float epsilon, const float* gamma) {
    @autoreleasepool {
        GLLMMetalWeight *down = down_handle, *up = up_handle;
        if (down == NULL || up == NULL || down == up || gamma == NULL || gllm_qwen4_hc_norm_pipe == nil ||
                dim == 0 || streams == 0 || streams > 16 || !isfinite(epsilon) || epsilon <= 0 ||
                dim > INT32_MAX / streams || up->cols <= 0 || up->cols > INT32_MAX - (int)streams) return NULL;
        uint32_t width = dim * streams;
        bool inject = down->rows == up->cols + (int)streams;
        if (down->cols != (int)width || up->rows != (int)width ||
                (!inject && down->rows != up->cols) ||
                width % 32 != 0 || down->row_bytes != width / 32 * 34 ||
                (up_type != 8 && up_type != 14) ||
                (up_type == 8 ? up->cols % 32 != 0 || up->row_bytes != up->cols / 32 * 34 :
                    up->cols % 256 != 0 || up->row_bytes != up->cols / 256 * 210)) return NULL;
        GLLMQwen4HC* h = calloc(1, sizeof(*h));
        if (h == NULL) return NULL;
        h->shape = (GLLMQwen4HCShape){dim, streams, (uint32_t)up->cols, epsilon};
        h->down = down;
        h->up = up;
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
            gllm_qwen4_hc_encode_mix(e, p, h->residual, h->gamma, 0,
                h->down, h->up, h->up_type, h->normalized, h->mixed);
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
