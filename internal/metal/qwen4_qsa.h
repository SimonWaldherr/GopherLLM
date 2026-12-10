typedef struct {
    uint32_t heads, kv_heads, width, positions, rope_pairs;
    float epsilon, scale;
} GLLMQwen4Attention;

enum { GLLM_QWEN4_ATTN_PREPARE, GLLM_QWEN4_ATTN_SCORES, GLLM_QWEN4_ATTN_VALUES, GLLM_QWEN4_ATTN_PIPELINES };
static id<MTLComputePipelineState> gllm_qwen4_attention_pipeline[GLLM_QWEN4_ATTN_PIPELINES];

static bool gllm_qwen4_attention_init(const char *source) {
    @autoreleasepool {
        if (!gllm_metal_init() || source == NULL) return false;
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [options setFastMathEnabled:NO];
#pragma clang diagnostic pop
        id<MTLLibrary> library = [gllm_device newLibraryWithSource:[NSString stringWithUTF8String:source]
            options:options error:&error];
        [options release];
        if (library == nil) {
            gllm_set_error(@"failed to compile Qwen4 attention kernels", error);
            return false;
        }
        NSString *names[] = {@"qwen4_prepare_attention", @"qwen4_attention_scores", @"qwen4_attention_values"};
        for (size_t i = 0; i < GLLM_QWEN4_ATTN_PIPELINES; ++i) {
            id<MTLFunction> function = [library newFunctionWithName:names[i]];
            id<MTLComputePipelineState> pipeline = function == nil ? nil : [gllm_device newComputePipelineStateWithFunction:function error:&error];
            [function release];
            gllm_qwen4_attention_pipeline[i] = pipeline;
            if ([pipeline threadExecutionWidth] != 32 || [pipeline maxTotalThreadsPerThreadgroup] < 128) {
                for (size_t j = 0; j <= i; ++j) {
                    [gllm_qwen4_attention_pipeline[j] release];
                    gllm_qwen4_attention_pipeline[j] = nil;
                }
                [library release];
                gllm_set_error(@"failed to create Qwen4 attention pipeline", error);
                return false;
            }
        }
        [library release];
        return true;
    }
}

static void gllm_qwen4_attention_prepare(id<MTLComputeCommandEncoder> e, const GLLMQwen4Attention *p,
        id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> cache, NSUInteger cache_offset,
        id<MTLBuffer> norm, id<MTLBuffer> rope) {
    [e setComputePipelineState:gllm_qwen4_attention_pipeline[GLLM_QWEN4_ATTN_PREPARE]];
    [e setBuffer:q offset:0 atIndex:0];
    [e setBuffer:k offset:0 atIndex:1];
    [e setBuffer:v offset:0 atIndex:2];
    [e setBuffer:cache offset:cache_offset atIndex:3];
    [e setBuffer:norm offset:0 atIndex:4];
    [e setBuffer:rope offset:0 atIndex:5];
    [e setBytes:p length:sizeof(*p) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(p->heads + p->kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// Encode the case where every index block is visible. The caller owns the
// KV state, normalized projection scratch and command-buffer lifetime.
static void gllm_qwen4_attention_encode(id<MTLComputeCommandEncoder> e, const GLLMQwen4Attention *p,
        id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> cache, NSUInteger cache_offset,
        id<MTLBuffer> norm, id<MTLBuffer> rope, id<MTLBuffer> scores, id<MTLBuffer> output) {
    gllm_qwen4_attention_prepare(e, p, q, k, v, cache, cache_offset, norm, rope);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:gllm_qwen4_attention_pipeline[GLLM_QWEN4_ATTN_SCORES]];
    [e setBuffer:q offset:0 atIndex:0];
    [e setBuffer:cache offset:cache_offset atIndex:1];
    [e setBuffer:scores offset:0 atIndex:2];
    [e setBytes:p length:sizeof(*p) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((p->positions + 15) / 16, p->heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:gllm_qwen4_attention_pipeline[GLLM_QWEN4_ATTN_VALUES]];
    [e setBuffer:q offset:0 atIndex:0];
    [e setBuffer:cache offset:cache_offset atIndex:1];
    [e setBuffer:scores offset:0 atIndex:2];
    [e setBuffer:output offset:0 atIndex:3];
    [e setBytes:p length:sizeof(*p) atIndex:4];
    // Metal requires a 16-byte alignment for dynamically sized TG memory.
    [e setThreadgroupMemoryLength:((p->positions + 3) & ~3U) * sizeof(float) atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(p->heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Exercise the same encoder independently of the model graph and projection
// kernels, including exact cache row ownership at the device boundary.
static bool gllm_qwen4_attention_run(const GLLMQwen4Attention *p, const float *q, const float *k, const float *v,
        float *cache, const float *norm, const float *rope, float *out) {
    @autoreleasepool {
        if (gllm_qwen4_attention_pipeline[GLLM_QWEN4_ATTN_PREPARE] == nil) return false;
        const NSUInteger queryBytes = (NSUInteger)p->heads * p->width * sizeof(float);
        const NSUInteger kvBytes = (NSUInteger)p->kv_heads * p->width * sizeof(float);
        const NSUInteger cacheBytes = 2 * kvBytes * p->positions;
        id<MTLBuffer> inputs[] = {
            [gllm_device newBufferWithBytes:q length:2 * queryBytes options:MTLResourceStorageModeShared],
            [gllm_device newBufferWithBytes:k length:kvBytes options:MTLResourceStorageModeShared],
            [gllm_device newBufferWithBytes:v length:kvBytes options:MTLResourceStorageModeShared],
            [gllm_device newBufferWithBytes:cache length:cacheBytes options:MTLResourceStorageModeShared],
            [gllm_device newBufferWithBytes:norm length:2 * p->width * sizeof(float) options:MTLResourceStorageModeShared],
            [gllm_device newBufferWithBytes:rope length:2 * MAX(1U, p->rope_pairs) * sizeof(float) options:MTLResourceStorageModeShared],
            [gllm_device newBufferWithLength:p->heads * p->positions * sizeof(float) options:MTLResourceStorageModePrivate],
            [gllm_device newBufferWithLength:queryBytes options:MTLResourceStorageModeShared],
        };
        bool ok = true;
        for (size_t i = 0; i < sizeof(inputs) / sizeof(*inputs); ++i) ok = ok && inputs[i] != nil;
        if (ok) {
            @synchronized(gllm_queue) {
                id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                ok = e != nil;
                if (ok) {
                    gllm_qwen4_attention_encode(e, p, inputs[0], inputs[1], inputs[2], inputs[3], 0,
                        inputs[4], inputs[5], inputs[6], inputs[7]);
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    ok = [cb status] == MTLCommandBufferStatusCompleted;
                    if (ok) {
                        memcpy(cache + (p->positions - 1) * 2 * kvBytes / sizeof(float),
                            (const char *)[inputs[3] contents] + (p->positions - 1) * 2 * kvBytes, 2 * kvBytes);
                        memcpy(out, [inputs[7] contents], queryBytes);
                    } else {
                        gllm_set_error(@"Qwen4 attention dispatch failed", [cb error]);
                    }
                }
            }
        }
        for (size_t i = 0; i < sizeof(inputs) / sizeof(*inputs); ++i) [inputs[i] release];
        return ok;
    }
}
