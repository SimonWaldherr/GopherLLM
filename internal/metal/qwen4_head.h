static id<MTLComputePipelineState> gllm_qwen4_head_pipe;

static bool gllm_qwen4_head_init(const char* source) {
    if (!gllm_metal_init() || source == NULL) return false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            NSError* error = nil;
            id<MTLLibrary> library = [gllm_device newLibraryWithSource:[NSString stringWithUTF8String:source]
                options:nil error:&error];
            id<MTLFunction> fn = [library newFunctionWithName:@"qwen4_head_q6"];
            id<MTLComputePipelineState> pipeline = fn == nil ? nil :
                [gllm_device newComputePipelineStateWithFunction:fn error:&error];
            [fn release];
            [library release];
            if (pipeline == nil || [pipeline threadExecutionWidth] != 32 ||
                [pipeline maxTotalThreadsPerThreadgroup] < 128) {
                [pipeline release];
                gllm_set_error(@"failed to initialize Qwen4 Q6_K vocabulary projection", error);
                return;
            }
            gllm_qwen4_head_pipe = pipeline;
        }
    });
    return gllm_qwen4_head_pipe != nil;
}

static bool gllm_qwen4_encode_head(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* weight,
        id<MTLBuffer> input, id<MTLBuffer> output) {
    if (gllm_qwen4_head_pipe == nil || enc == nil || weight == NULL ||
        weight->cols != 2048 || weight->row_bytes != 8 * 210 || weight->rows <= 0 ||
        [input length] < 2048 * sizeof(float) || [output length] < (NSUInteger)weight->rows * sizeof(float)) return false;
    uint32_t rows = (uint32_t)weight->rows;
    [enc setComputePipelineState:gllm_qwen4_head_pipe];
    [enc setBuffer:weight->weights offset:weight->weight_offset atIndex:0];
    [enc setBuffer:input offset:0 atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBytes:&rows length:sizeof(rows) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + 3) / 4, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

// The standalone A/B uses the same prepared weight, buffers and command
// schedule for both kernels. Only the encoded projection differs.
static bool gllm_qwen4_head_project(void* handle, const float* input, float* output, bool candidate, double* seconds) {
    @autoreleasepool {
        GLLMMetalWeight* w = handle;
        if (w == NULL || w->x == nil || w->out == nil || input == NULL || output == NULL ||
            w->cols != 2048 || w->rows <= 0 || w->row_bytes != 8 * 210) return false;
        @synchronized(gllm_queue) {
            memcpy([w->x contents], input, 2048 * sizeof(float));
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (enc == nil) return false;
            if (candidate) {
                if (!gllm_qwen4_encode_head(enc, w, w->x, w->out)) { [enc endEncoding]; return false; }
            } else {
                gllm_metal_encode_q6k(enc, w, w->x, 4);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                gllm_set_error(@"Qwen4 vocabulary projection failed", [cb error]);
                return false;
            }
            memcpy(output, [w->out contents], (NSUInteger)w->rows * sizeof(float));
            if (seconds != NULL) *seconds = [cb GPUEndTime] - [cb GPUStartTime];
            return true;
        }
    }
}
