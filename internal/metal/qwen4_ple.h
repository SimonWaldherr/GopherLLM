// Engram's key/value projections and causal update share the graph's
// encoder. Token hashing and packed-table reads stay outside this component.
typedef struct {
    uint32_t dim, streams, tap_count, dilation, pos;
    float epsilon, inv_sqrt_dim;
} GLLMQwen4PLEParams;

typedef struct {
    GLLMQwen4PLEParams params;
    GLLMMetalWeight *key, *value;
    uint32_t key_type, value_type;
    id<MTLBuffer> weights, key_out, value_out;
    NSUInteger ring_bytes;
} GLLMQwen4PLE;

static id<MTLComputePipelineState> gllm_qwen4_ple_pipe;

static bool gllm_qwen4_ple_init(const char* source) {
    if (!gllm_metal_init() || source == NULL) return false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            NSError* error = nil;
            MTLCompileOptions* options = [MTLCompileOptions new];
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
            id<MTLLibrary> lib = [gllm_device newLibraryWithSource:[NSString stringWithUTF8String:source]
                options:options error:&error];
            [options release];
            id<MTLFunction> fn = [lib newFunctionWithName:@"qwen4_ple_update"];
            id<MTLComputePipelineState> state = fn != nil ? [gllm_device newComputePipelineStateWithFunction:fn error:&error] : nil;
            [fn release];
            [lib release];
            if ([state threadExecutionWidth] != 32 || [state maxTotalThreadsPerThreadgroup] < 128) {
                [state release];
                gllm_set_error(@"failed to initialize Qwen4 Engram", error);
            } else {
                gllm_qwen4_ple_pipe = state;
            }
        }
    });
    return gllm_qwen4_ple_pipe != nil;
}

static void gllm_qwen4_ple_release(void* handle) {
    GLLMQwen4PLE* h = handle;
    if (h == NULL) return;
    [h->weights release];
    [h->key_out release];
    [h->value_out release];
    free(h);
}

static bool gllm_qwen4_ple_projection(const GLLMMetalWeight* w, uint32_t type, uint32_t cols, uint32_t rows) {
    if (w == NULL || w->weights == nil || w->cols != (int)cols || w->rows != (int)rows) return false;
    if (type == 12) return cols % 256 == 0 && w->row_bytes == (int)(cols / 256 * 144);
    return type == 30 && cols % 16 == 0 && w->row_bytes == (int)(cols * 2);
}

static GLLMQwen4PLE* gllm_qwen4_ple_new(void* key_handle, void* value_handle, uint32_t key_type, uint32_t value_type,
        uint32_t dim, uint32_t streams, uint32_t kernel, uint32_t dilation, float eps,
        const float* norm_key, const float* norm_query, const float* norm_conv, const float* conv) {
    @autoreleasepool {
        GLLMMetalWeight *key = key_handle, *value = value_handle;
        if (gllm_qwen4_ple_pipe == nil || key == NULL || value == NULL || norm_key == NULL || norm_query == NULL ||
                norm_conv == NULL || conv == NULL || dim == 0 || dim > 16384 || dim % 16 != 0 ||
                streams == 0 || streams > 16 || kernel < 2 || kernel > 16 || dilation == 0 || dilation > 8 ||
                !isfinite(eps) || eps <= 0.0f) return NULL;
        const uint32_t wide = dim * streams;
        if (!gllm_qwen4_ple_projection(key, key_type, dim, wide) ||
                !gllm_qwen4_ple_projection(value, value_type, dim, dim)) return NULL;
        GLLMQwen4PLE* h = calloc(1, sizeof(*h));
        if (h == NULL) return NULL;
        h->params = (GLLMQwen4PLEParams){dim, streams, kernel, dilation, 0, eps, 1.0f / sqrtf((float)dim)};
        h->key = key;
        h->value = value;
        h->key_type = key_type;
        h->value_type = value_type;
        const NSUInteger row = (NSUInteger)wide * sizeof(float);
        h->ring_bytes = row * (kernel - 1) * dilation;
        h->weights = [gllm_device newBufferWithLength:row * (3 + kernel) options:MTLResourceStorageModeShared];
        h->key_out = [gllm_device newBufferWithLength:row options:MTLResourceStorageModePrivate];
        h->value_out = [gllm_device newBufferWithLength:row / streams options:MTLResourceStorageModePrivate];
        if (h->weights == nil || h->key_out == nil || h->value_out == nil) {
            gllm_qwen4_ple_release(h);
            return NULL;
        }
        float* packed = [h->weights contents];
        memcpy(packed, norm_key, row);
        memcpy(packed + wide, norm_query, row);
        memcpy(packed + 2 * wide, norm_conv, row);
        memcpy(packed + 3 * wide, conv, row * kernel);
        return h;
    }
}

static void* gllm_qwen4_ple_new_handle(void* key, void* value, uint32_t key_type, uint32_t value_type,
        uint32_t dim, uint32_t streams, uint32_t kernel, uint32_t dilation, float eps,
        const float* norm_key, const float* norm_query, const float* norm_conv, const float* conv) {
    return gllm_qwen4_ple_new(key, value, key_type, value_type, dim, streams, kernel, dilation, eps, norm_key, norm_query, norm_conv, conv);
}

static id<MTLBuffer> gllm_qwen4_ple_new_ring(const GLLMQwen4PLE* h) {
    // At position zero no previous frame is read. Every eligible tap in
    // subsequent steps points at a frame already written by this sequence.
    // The ring is slot-major, then stream-major, exactly like the CPU cache.
    return h != NULL ? [gllm_device newBufferWithLength:h->ring_bytes options:MTLResourceStorageModePrivate] : nil;
}

static bool gllm_qwen4_ple_project(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w, uint32_t type,
        id<MTLBuffer> embedding, id<MTLBuffer> out) {
    if (type == 12) {
        if ([embedding length] < (NSUInteger)w->cols * sizeof(float)) return false;
        gllm_metal_encode_q4k_to(enc, w, embedding, out, 1, 4);
        return true;
    }
    return gllm_metal_encode_bf16_head(enc, w, embedding, out);
}

static bool gllm_qwen4_ple_encode(id<MTLComputeCommandEncoder> enc, const GLLMQwen4PLE* h,
        id<MTLBuffer> embedding, id<MTLBuffer> residual, id<MTLBuffer> ring, uint32_t pos) {
    if (h == NULL || residual == nil || ring == nil || [ring length] < h->ring_bytes ||
            [residual length] < (NSUInteger)h->params.dim * h->params.streams * sizeof(float) ||
            !gllm_qwen4_ple_project(enc, h->key, h->key_type, embedding, h->key_out) ||
            !gllm_qwen4_ple_project(enc, h->value, h->value_type, embedding, h->value_out)) return false;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    GLLMQwen4PLEParams p = h->params;
    p.pos = pos;
    [enc setComputePipelineState:gllm_qwen4_ple_pipe];
    [enc setBuffer:h->key_out offset:0 atIndex:0];
    [enc setBuffer:h->value_out offset:0 atIndex:1];
    [enc setBuffer:h->weights offset:0 atIndex:2];
    [enc setBuffer:residual offset:0 atIndex:3];
    [enc setBuffer:ring offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(p.streams, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

// Test entry point with a fresh ring per run. A resident graph encodes each
// position directly against its sequence state and already-bound buffers.
static bool gllm_qwen4_ple_run(void* handle, const float* embeddings, float* rows, uint32_t count,
        uint32_t start, const float* prefix) {
    @autoreleasepool {
        GLLMQwen4PLE* h = handle;
        if (h == NULL || embeddings == NULL || rows == NULL || count == 0 || count - 1 > UINT32_MAX - start ||
                (start != 0 && prefix == NULL)) return false;
        const NSUInteger dim = h->params.dim, wide = dim * h->params.streams;
        id<MTLBuffer> ring = gllm_qwen4_ple_new_ring(h);
        id<MTLBuffer> embedding = [gllm_device newBufferWithLength:dim * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> residual = [gllm_device newBufferWithLength:wide * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> upload = start != 0 ? [gllm_device newBufferWithBytes:prefix length:h->ring_bytes
            options:MTLResourceStorageModeShared] : nil;
        bool ok = ring != nil && embedding != nil && residual != nil && (start == 0 || upload != nil);
        @synchronized(gllm_queue) {
            for (uint32_t pos = 0; ok && pos < count; pos++) {
                memcpy([embedding contents], embeddings + pos * dim, dim * sizeof(float));
                memcpy([residual contents], rows + pos * wide, wide * sizeof(float));
                id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
                if (pos == 0 && upload != nil) {
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    if (blit == nil) { ok = false; break; }
                    [blit copyFromBuffer:upload sourceOffset:0 toBuffer:ring destinationOffset:0 size:h->ring_bytes];
                    [blit endEncoding];
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                ok = gllm_qwen4_ple_encode(enc, h, embedding, residual, ring, start + pos);
                [enc endEncoding];
                if (!ok) break;
                [cb commit];
                [cb waitUntilCompleted];
                ok = [cb status] == MTLCommandBufferStatusCompleted;
                if (ok) {
                    memcpy(rows + pos * wide, [residual contents], wide * sizeof(float));
                } else {
                    gllm_set_error(@"Qwen4 Engram failed", [cb error]);
                }
            }
        }
        [ring release];
        [embedding release];
        [residual release];
        [upload release];
        return ok;
    }
}
