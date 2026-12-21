// The prepared weights used here belong to this group. Hold the queue lock
// across input copies, submission, and readback so their scratch can be reused.
static bool gllm_metal_attention_group(int count, void* const* handles, const uint32_t* types,
    const float* query, const float* key, const float* value,
    float* q, float* k, float* v, float* relative, float* sinks, float* gate) {
    @autoreleasepool {
        if (count != 3 && count != 6) return false;
        GLLMMetalWeight* w[6];
        float* outputs[6] = {q, k, v, relative, sinks, gate};
        for (int i = 0; i < count; ++i) {
            w[i] = handles[i];
            if (w[i] == NULL || w[i]->cols != w[0]->cols || outputs[i] == NULL) return false;
        }
        @synchronized(gllm_queue) {
            NSUInteger bytes = (NSUInteger)w[0]->cols * sizeof(float);
            memcpy([w[0]->x contents], query, bytes);
            if (key != NULL) memcpy([w[1]->x contents], key, bytes);
            if (value != NULL) memcpy([w[2]->x contents], value, bytes);
            id<MTLBuffer> inputs[6] = {w[0]->x, key != NULL ? w[1]->x : w[0]->x,
                value != NULL ? w[2]->x : w[0]->x, w[0]->x, w[0]->x, w[0]->x};
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return false;
            for (int i = 0; i < count; ++i) {
                switch (types[i]) {
                    case 8: // Q8_0
                        gllm_metal_encode_q8_0_to(enc, w[i], inputs[i], w[i]->out, 1);
                        break;
                    case 12: // Q4_K
                        gllm_metal_encode_q4k_to(enc, w[i], inputs[i], w[i]->out, 1, 4);
                        break;
                    case 13: // Q5_K
                        gllm_metal_encode_q5k(enc, w[i], inputs[i]);
                        break;
                    case 14: // Q6_K
                        gllm_metal_encode_q6k(enc, w[i], inputs[i], 4);
                        break;
                    case 30: // BF16
                        if (gllm_metal_encode_bf16_head(enc, w[i], inputs[i], w[i]->out)) break;
                        [enc endEncoding];
                        return false;
                    default:
                        [enc endEncoding];
                        return false;
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                gllm_set_error(@"Metal attention projections failed", [cb error]);
                return false;
            }
            for (int i = 0; i < count; ++i) memcpy(outputs[i], [w[i]->out contents], (NSUInteger)w[i]->rows * sizeof(float));
            return true;
        }
    }
    return false;
}
