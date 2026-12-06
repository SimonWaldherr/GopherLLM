// Bounded host-visible projection groups. They borrow the resident graph's
// matrices and touch no recurrent, Engram, QSA or resident-request state.
enum { GLLM_QWEN4_PREFILL_MAX = 16, GLLM_QWEN4_PREFILL_FLOATS = 1 << 22 };

static bool gllm_qwen4_prefill_matrix(GLLMMetalWeight* w, uint32_t type, uint32_t batch) {
    return batch >= 2 && batch <= GLLM_QWEN4_PREFILL_MAX && w != NULL &&
        w->rows > 0 && w->cols > 0 &&
        (uint32_t)w->rows <= GLLM_QWEN4_PREFILL_FLOATS / batch &&
        (uint32_t)w->cols <= GLLM_QWEN4_PREFILL_FLOATS / batch &&
        gllm_qwen4_graph_matrix(w, type, (uint32_t)w->rows, (uint32_t)w->cols);
}

static bool gllm_qwen4_prefill_inputs_raw(void* qkv_handle, uint32_t qkv_type,
        void* beta_handle, uint32_t beta_type, const float* input, float* qkv, float* beta, uint32_t batch) {
    @autoreleasepool {
        GLLMMetalWeight* q = qkv_handle;
        GLLMMetalWeight* b = beta_handle;
        if (input == NULL || qkv == NULL || beta == NULL ||
            !gllm_qwen4_prefill_matrix(q, qkv_type, batch) || !gllm_qwen4_prefill_matrix(b, beta_type, batch) ||
            q->cols != b->cols) return false;
        @synchronized(gllm_queue) {
            GLLMMetalBatchWorkspace* ws = &gllm_batch_workspace;
            NSUInteger input_bytes = (NSUInteger)batch * q->cols * sizeof(float);
            NSUInteger qkv_bytes = (NSUInteger)batch * q->rows * sizeof(float);
            NSUInteger beta_bytes = (NSUInteger)batch * b->rows * sizeof(float);
            if (!gllm_metal_ensure_batch_buffer(&ws->x, input_bytes) ||
                !gllm_metal_ensure_batch_buffer(&ws->q, qkv_bytes) ||
                !gllm_metal_ensure_batch_buffer(&ws->k, beta_bytes)) return false;
            memcpy([ws->x contents], input, input_bytes);
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (enc == nil) return false;
            gllm_ig_batch_projection(enc, q, qkv_type, ws->x, ws->q, batch);
            gllm_ig_batch_projection(enc, b, beta_type, ws->x, ws->k, batch);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                gllm_set_error(@"Qwen4 prefill input projections failed", [cb error]);
                return false;
            }
            memcpy(qkv, [ws->q contents], qkv_bytes);
            memcpy(beta, [ws->k contents], beta_bytes);
            return true;
        }
    }
}

static bool gllm_qwen4_prefill_output_raw(void* handle, uint32_t type, const float* input,
        uint32_t stride, float* output, uint32_t batch) {
    @autoreleasepool {
        GLLMMetalWeight* w = handle;
        if (input == NULL || output == NULL || !gllm_qwen4_prefill_matrix(w, type, batch) ||
            stride < (uint32_t)w->cols || stride > GLLM_QWEN4_PREFILL_FLOATS / batch) return false;
        @synchronized(gllm_queue) {
            GLLMMetalBatchWorkspace* ws = &gllm_batch_workspace;
            NSUInteger input_bytes = (NSUInteger)batch * w->cols * sizeof(float);
            NSUInteger output_bytes = (NSUInteger)batch * w->rows * sizeof(float);
            if (!gllm_metal_ensure_batch_buffer(&ws->x, input_bytes) ||
                !gllm_metal_ensure_batch_buffer(&ws->out, output_bytes)) return false;
            // DeltaNet consumes its input rows before this point. Its output
            // occupies the prefix of each wider QKV row; copy only that prefix.
            for (uint32_t i = 0; i < batch; ++i) {
                memcpy((float*)[ws->x contents] + (NSUInteger)i * w->cols,
                    input + (NSUInteger)i * stride, (NSUInteger)w->cols * sizeof(float));
            }
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return false;
            gllm_ig_batch_projection(enc, w, type, ws->x, ws->out, batch);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                gllm_set_error(@"Qwen4 prefill output projection failed", [cb error]);
                return false;
            }
            memcpy(output, [ws->out contents], output_bytes);
            return true;
        }
    }
}

static GLLMQwen4GraphLayer* gllm_qwen4_prefill_layer(void* handle, uint32_t layer) {
    GLLMQwen4Graph* g = handle;
    if (g == NULL || g->ready != g->cfg.layers || layer >= g->cfg.layers || !g->layers[layer].recurrent) return NULL;
    return &g->layers[layer];
}

static bool gllm_qwen4_graph_prefill_inputs(void* handle, uint32_t layer,
        const float* input, float* qkv, float* beta, uint32_t batch) {
    GLLMQwen4GraphLayer* l = gllm_qwen4_prefill_layer(handle, layer);
    return l != NULL && gllm_qwen4_prefill_inputs_raw(l->matrix[Q4G_Q], l->type[Q4G_Q],
        l->matrix[Q4G_K], l->type[Q4G_K], input, qkv, beta, batch);
}

static bool gllm_qwen4_graph_prefill_output(void* handle, uint32_t layer,
        const float* input, uint32_t stride, float* output, uint32_t batch) {
    GLLMQwen4GraphLayer* l = gllm_qwen4_prefill_layer(handle, layer);
    return l != NULL && gllm_qwen4_prefill_output_raw(l->matrix[Q4G_V], l->type[Q4G_V], input, stride, output, batch);
}
