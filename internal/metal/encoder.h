enum { ENC_Q, ENC_K, ENC_V, ENC_O, ENC_GATE, ENC_UP, ENC_DOWN, ENC_MATRICES };
enum { ENC_X, ENC_NORM, ENC_QUERY, ENC_KEY, ENC_VALUE, ENC_ATTN, ENC_HIDDEN, ENC_OTHER, ENC_PHASE, ENC_STARTS, ENC_BUFFERS };
enum { ENC_NORMALIZE, ENC_ROTATE, ENC_ATTENTION, ENC_ACTIVATE, ENC_RESIDUAL, ENC_BF16_VECTOR,
    ENC_ATTENTION_TILED, ENC_CAUSAL_TILED, ENC_GATHER_EOS, ENC_PIPELINES };
enum { GLLMEncoderMaxRows = 8192, GLLMEncoderMaxAffineRows = 24 * 1024, GLLMEncoderFFNChunk = 512 };
static const NSUInteger gllm_encoder_budget = 256 * 1024 * 1024;
static const NSUInteger gllm_encoder_affine_budget = 640 * 1024 * 1024;

typedef struct {
    GLLMMetalWeight w[ENC_MATRICES];
    uint32_t type[ENC_MATRICES];
    id<MTLBuffer> vectors;
} GLLMEncoderLayer;

typedef struct {
    uint32_t dim, hidden, layer_count;
    float eps;
    bool affine;
    id<MTLBuffer> buffers[ENC_BUFFERS];
    GLLMEncoderLayer* layers;
} GLLMEncoderGraph;

static id<MTLComputePipelineState> gllm_encoder_pipes[ENC_PIPELINES];
static NSString* gllm_encoder_matrix_source;
static bool gllm_encoder_query_registers_default;

static bool gllm_encoder_init(const char* source) {
    @autoreleasepool {
        if (!gllm_metal_init()) return false;
        if (![gllm_device hasUnifiedMemory]) {
            gllm_set_error(@"encoder graph requires a unified-memory GPU", nil);
            return false;
        }
        NSError* error = nil;
        bool matrix = [gllm_device supportsFamily:MTLGPUFamilyApple7];
        MTLCompileOptions* options = [[[MTLCompileOptions alloc] init] autorelease];
        if (matrix) [options setPreprocessorMacros:@{@"ENCODER_MATRIX_ATTENTION": @1}];
        NSString* shader = [NSString stringWithUTF8String:source];
        id<MTLLibrary> lib = [gllm_device newLibraryWithSource:shader options:options error:&error];
        if (lib == nil) { gllm_set_error(@"failed to compile encoder graph", error); return false; }
        NSString* names[] = {@"encoder_norm", @"encoder_rotary", @"encoder_attention", @"encoder_activate",
            @"encoder_residual", @"encoder_bf16_vector", @"encoder_attention_tiled", @"encoder_attention_tiled", @"encoder_gather_eos"};
        bool ok = true;
        for (int i = 0; i < ENC_PIPELINES; ++i) {
            bool tiled = i == ENC_ATTENTION_TILED || i == ENC_CAUSAL_TILED;
            if (tiled && !matrix) continue;
            id<MTLFunction> fn;
            if (tiled) {
                bool causal = i == ENC_CAUSAL_TILED;
                MTLFunctionConstantValues* args = [[[MTLFunctionConstantValues alloc] init] autorelease];
                [args setConstantValue:&causal type:MTLDataTypeBool atIndex:0];
                fn = [lib newFunctionWithName:names[i] constantValues:args error:&error];
            } else {
                fn = [lib newFunctionWithName:names[i]];
            }
            id<MTLComputePipelineState> p = fn == nil ? nil : [gllm_device newComputePipelineStateWithFunction:fn error:&error];
            [fn release];
            gllm_encoder_pipes[i] = p;
            if ([p threadExecutionWidth] != 32 || [p maxTotalThreadsPerThreadgroup] < 128) {
                gllm_set_error(@"encoder graph pipeline unavailable", error);
                ok = false;
                break;
            }
        }
        [lib release];
        if (!ok) {
            for (int i = 0; i < ENC_PIPELINES; ++i) {
                [gllm_encoder_pipes[i] release];
                gllm_encoder_pipes[i] = nil;
            }
        } else if (matrix) {
            gllm_encoder_matrix_source = [shader retain];
            gllm_encoder_query_registers_default = [[gllm_device name] isEqualToString:@"Apple M2 Max"];
        }
        return ok;
    }
}

typedef struct {
    id<MTLComputePipelineState> rotary, scalar, tiled;
} GLLMEncoderAttentionPipelines;

static id<MTLComputePipelineState> gllm_encoder_attention_pipeline(id<MTLLibrary> lib, NSString* name,
        MTLFunctionConstantValues* args, NSError** error) {
    id<MTLFunction> fn = args != nil ? [lib newFunctionWithName:name constantValues:args error:error] : [lib newFunctionWithName:name];
    id<MTLComputePipelineState> pipe = fn == nil ? nil : [gllm_device newComputePipelineStateWithFunction:fn error:error];
    [fn release];
    if ([pipe threadExecutionWidth] == 32 && [pipe maxTotalThreadsPerThreadgroup] >= 128) return pipe;
    [pipe release];
    return nil;
}

// The optional layouts compile only once, independently of the baseline.
static bool gllm_encoder_attention_variant(bool retain_queries, bool head_major, bool required,
        GLLMEncoderAttentionPipelines* result) {
    static bool attempted[4];
    static NSError* failures[4];
    static GLLMEncoderAttentionPipelines variants[4];
    unsigned index = (retain_queries ? 1 : 0) | (head_major ? 2 : 0);
    if (!attempted[index]) {
        attempted[index] = true;
        NSError* error = nil;
        MTLCompileOptions* options = [[[MTLCompileOptions alloc] init] autorelease];
        NSMutableDictionary* macros = [NSMutableDictionary dictionaryWithObject:@1 forKey:@"ENCODER_MATRIX_ATTENTION"];
        if (retain_queries) macros[@"ENCODER_QUERY_REGISTERS"] = @1;
        if (head_major) macros[@"ENCODER_HEAD_MAJOR"] = @1;
        [options setPreprocessorMacros:macros];
        id<MTLLibrary> lib = [gllm_device newLibraryWithSource:gllm_encoder_matrix_source options:options error:&error];
        MTLFunctionConstantValues* args = [[[MTLFunctionConstantValues alloc] init] autorelease];
        bool causal = false;
        [args setConstantValue:&causal type:MTLDataTypeBool atIndex:0];
        GLLMEncoderAttentionPipelines pipes = {gllm_encoder_pipes[ENC_ROTATE], gllm_encoder_pipes[ENC_ATTENTION],
            gllm_encoder_attention_pipeline(lib, @"encoder_attention_tiled", args, &error)};
        if (head_major) {
            pipes.rotary = gllm_encoder_attention_pipeline(lib, @"encoder_rotary", nil, &error);
            pipes.scalar = gllm_encoder_attention_pipeline(lib, @"encoder_attention", nil, &error);
        }
        [lib release];
        if (pipes.rotary == nil || pipes.scalar == nil || pipes.tiled == nil) {
            if (head_major) { [pipes.rotary release]; [pipes.scalar release]; }
            [pipes.tiled release];
            failures[index] = [error retain];
        } else {
            variants[index] = pipes;
        }
    }
    if (variants[index].tiled == nil) {
        if (required) gllm_set_error(@"experimental encoder attention pipeline unavailable", failures[index]);
        return false;
    }
    *result = variants[index];
    return true;
}

static void* gllm_encoder_new(uint32_t dim, uint32_t hidden, uint32_t layers, float eps, bool affine) {
    if (dim == 0 || dim % 128 != 0 || hidden == 0 || hidden % 32 != 0 || layers == 0 ||
        dim > 4096 || hidden > 16384 || layers > 64 || gllm_encoder_pipes[0] == nil) return NULL;
    GLLMEncoderGraph* g = calloc(1, sizeof(*g));
    if (g == NULL) return NULL;
    g->layers = calloc(layers, sizeof(*g->layers));
    if (g->layers == NULL) { free(g); return NULL; }
    g->dim = dim;
    g->hidden = hidden;
    g->layer_count = layers;
    g->eps = eps;
    g->affine = affine;
    return g;
}

static void gllm_encoder_close(void* ptr) {
    GLLMEncoderGraph* g = ptr;
    if (g == NULL) return;
    @autoreleasepool {
        for (uint32_t i = 0; i < g->layer_count; ++i) {
            GLLMEncoderLayer* l = &g->layers[i];
            [l->vectors release];
            for (uint32_t j = 0; j < ENC_MATRICES; ++j) [l->w[j].weights release];
        }
        for (uint32_t i = 0; i < ENC_BUFFERS; ++i) [g->buffers[i] release];
        free(g->layers);
        free(g);
    }
}

static bool gllm_encoder_set_vectors(void* ptr, uint32_t layer, const float* values, size_t count) {
    GLLMEncoderGraph* g = ptr;
    if (layer >= g->layer_count || count != (g->affine ? 9 * g->dim + g->hidden : 2 * g->dim)) return false;
    @autoreleasepool {
        g->layers[layer].vectors = [gllm_device newBufferWithBytes:values length:count*sizeof(float)
            options:MTLResourceStorageModeShared];
        return g->layers[layer].vectors != nil;
    }
}

static bool gllm_encoder_set_matrix(void* ptr, uint32_t layer, uint32_t index, const void* data, size_t count, uint32_t type) {
    GLLMEncoderGraph* g = ptr;
    if (layer >= g->layer_count || index >= ENC_MATRICES || (index == ENC_GATE && g->affine)) return false;
    uint32_t rows = index == ENC_GATE || index == ENC_UP ? g->hidden : g->dim;
    uint32_t cols = index == ENC_DOWN ? g->hidden : g->dim;
    uint32_t row_bytes = type == 8 ? cols/32*34 : cols*2;
    if ((type != 8 && type != 30) || count != (size_t)rows*row_bytes) return false;
    @autoreleasepool {
        @synchronized(gllm_queue) {
            if (type == 8 && !gllm_metal_init_q8_0()) return false;
        }
        GLLMEncoderLayer* l = &g->layers[layer];
        GLLMMetalWeight* w = &l->w[index];
        w->weights = gllm_metal_new_weight_buffer(data, count, true, &w->weight_offset);
        if (w->weights == nil) return false;
        w->rows = rows;
        w->cols = cols;
        w->row_bytes = row_bytes;
        l->type[index] = type;
        return true;
    }
}

static uint32_t gllm_encoder_max_bidirectional_rows(void* ptr) {
    GLLMEncoderGraph* g = ptr;
    if (g == NULL) return 0;
    NSUInteger budget = g->affine ? gllm_encoder_affine_budget : gllm_encoder_budget;
    uint32_t limit = g->affine ? GLLMEncoderMaxAffineRows : GLLMEncoderMaxRows;
    uint32_t hidden = g->hidden * (g->affine ? 1 : 2);
    NSUInteger bytes_per_row = ((NSUInteger)6*g->dim + 128)*sizeof(float);
    NSUInteger fixed = ((NSUInteger)GLLMEncoderFFNChunk*hidden + 14*g->dim)*sizeof(float);
    return (uint32_t)MIN((NSUInteger)limit, (budget-fixed)/bytes_per_row);
}

static uint32_t gllm_encoder_ffn_chunk(GLLMEncoderGraph* g, uint32_t rows, uint32_t kv_rows, uint32_t sequence) {
    const char* setting = getenv("GOPHERLLM_METAL_ENCODER_FFN_CHUNK");
    if (setting != NULL && *setting != '\0') {
        char* end;
        long n = strtol(setting, &end, 10);
        if (*end == '\0' && n >= 1 && n <= GLLMEncoderFFNChunk) return MIN(rows, (uint32_t)n);
    }
    uint32_t hidden = g->hidden * (g->affine ? 1 : 2);
    NSUInteger floats = (NSUInteger)rows*(4*g->dim+hidden) + (NSUInteger)kv_rows*2*g->dim + (NSUInteger)sequence*128;
    if (rows <= GLLMEncoderMaxRows && floats <= gllm_encoder_budget/sizeof(float)) return rows;
    return MIN(rows, GLLMEncoderFFNChunk);
}

static bool gllm_encoder_scratch(GLLMEncoderGraph* g, uint32_t rows, uint32_t kv_rows,
        uint32_t phases, uint32_t positions, uint32_t ffn_rows, bool head_major) {
    NSUInteger d = (NSUInteger)rows * g->dim * sizeof(float);
    NSUInteger kv = (NSUInteger)kv_rows * g->dim * sizeof(float);
    NSUInteger h = (NSUInteger)ffn_rows * g->hidden * sizeof(float);
    NSUInteger phase = (NSUInteger)phases * 128 * sizeof(float);
    // The transposed K/V replace prior uses of the normalized input and
    // attention slabs. Only these two buffers need KV padding in that mode.
    NSUInteger raw_kv = head_major ? d : kv, rotated_kv = head_major ? kv : d;
    NSUInteger bytes[] = {d, rotated_kv, d, raw_kv, raw_kv, rotated_kv, h,
        g->affine ? 0 : h, phase, (NSUInteger)positions*sizeof(uint32_t)};
    NSUInteger budget = g->affine && ffn_rows < rows ? gllm_encoder_affine_budget : gllm_encoder_budget;
    NSUInteger required = 0, live = 0;
    for (uint32_t i = 0; i < ENC_BUFFERS; ++i) {
        required += bytes[i];
        live += MAX(bytes[i], [g->buffers[i] length]);
    }
    if (required > budget) return false;
    // A previous request may have needed more rows in a different buffer.
    // Discard those oversized buffers before rejecting a valid new shape.
    if (live > budget) {
        for (uint32_t i = 0; i < ENC_BUFFERS; ++i) {
            if ([g->buffers[i] length] <= bytes[i]) continue;
            [g->buffers[i] release];
            g->buffers[i] = nil;
        }
    }
    for (uint32_t i = 0; i < ENC_BUFFERS; ++i) {
        if (bytes[i] <= [g->buffers[i] length]) continue;
        MTLResourceOptions mode = i == ENC_X || i == ENC_PHASE || i == ENC_STARTS ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        [g->buffers[i] release];
        g->buffers[i] = [gllm_device newBufferWithLength:bytes[i] options:mode];
        if (g->buffers[i] == nil) return false;
    }
    return true;
}

static void gllm_encoder_linear(id<MTLComputeCommandEncoder> e, GLLMEncoderLayer* l, uint32_t i,
        id<MTLBuffer> input, id<MTLBuffer> out, uint32_t rows) {
    GLLMMetalWeight* w = &l->w[i];
    uint32_t type = l->type[i];
    if (gllm_metal_encode_matrix(e, w, input, out, rows, type)) return;
    if (type == 8) {
        gllm_metal_encode_q8_0_to(e, w, input, out, rows);
        return;
    }
    [e setComputePipelineState:gllm_encoder_pipes[ENC_BF16_VECTOR]];
    [e setBuffer:w->weights offset:w->weight_offset atIndex:0];
    [e setBuffer:input offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    uint32_t p[] = {(uint32_t)w->cols, (uint32_t)w->rows};
    [e setBytes:p length:sizeof(p) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((w->rows+3)/4, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gllm_encoder_norm(id<MTLComputeCommandEncoder> e, GLLMEncoderGraph* g, GLLMEncoderLayer* vectors,
        GLLMEncoderLayer* update, uint32_t step, uint32_t rows, uint32_t eos_offset, uint32_t first) {
    NSUInteger stride = (NSUInteger)g->dim * sizeof(float);
    uint32_t flags = (update != NULL) | (g->affine ? 2 : 0) | (g->affine && update != NULL ? 4 : 0);
    uint32_t norm = g->affine ? 2*step : step;
    id<MTLBuffer> b = vectors->vectors;
    struct {uint32_t dim, flags; float eps; uint32_t eos_offset;} p = {g->dim, flags, g->eps, eos_offset};
    [e setComputePipelineState:gllm_encoder_pipes[ENC_NORMALIZE]];
    [e setBuffer:g->buffers[ENC_X] offset:first*stride atIndex:0];
    [e setBuffer:g->buffers[ENC_QUERY] offset:first*stride atIndex:1];
    [e setBuffer:update != NULL ? update->vectors : b
        offset:(g->affine && update != NULL ? (step == 0 ? 8 : 7)*stride : 0) atIndex:2];
    [e setBuffer:b offset:norm*stride atIndex:3];
    [e setBuffer:b offset:(g->affine ? norm+1 : 0)*stride atIndex:4];
    [e setBuffer:g->buffers[ENC_NORM] offset:0 atIndex:5];
    [e setBytes:&p length:sizeof(p) atIndex:6];
    [e setBuffer:g->buffers[eos_offset != 0 ? ENC_STARTS : ENC_PHASE] offset:0 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void gllm_encoder_ffn(id<MTLComputeCommandEncoder> e, GLLMEncoderGraph* g, GLLMEncoderLayer* l, id<MTLBuffer> out, uint32_t rows) {
    id<MTLBuffer>* b = g->buffers;
    if (g->affine) {
        gllm_encoder_linear(e, l, ENC_UP, b[ENC_NORM], b[ENC_HIDDEN], rows);
    } else {
        gllm_encoder_linear(e, l, ENC_GATE, b[ENC_NORM], b[ENC_HIDDEN], rows);
        gllm_encoder_linear(e, l, ENC_UP, b[ENC_NORM], b[ENC_OTHER], rows);
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:gllm_encoder_pipes[ENC_ACTIVATE]];
    [e setBuffer:b[ENC_HIDDEN] offset:0 atIndex:0];
    [e setBuffer:(g->affine ? b[ENC_HIDDEN] : b[ENC_OTHER]) offset:0 atIndex:1];
    [e setBuffer:l->vectors offset:g->affine ? (NSUInteger)9*g->dim*sizeof(float) : 0 atIndex:2];
    uint32_t activation[] = {g->hidden, g->affine};
    [e setBytes:activation length:sizeof(activation) atIndex:3];
    [e dispatchThreads:MTLSizeMake(g->hidden, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    gllm_encoder_linear(e, l, ENC_DOWN, b[ENC_HIDDEN], out, rows);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void gllm_encoder_residual(id<MTLComputeCommandEncoder> e, GLLMEncoderGraph* g, GLLMEncoderLayer* l,
        id<MTLBuffer> update, uint32_t rows, uint32_t eos_offset, uint32_t first) {
    NSUInteger stride = (NSUInteger)g->dim*sizeof(float);
    [e setComputePipelineState:gllm_encoder_pipes[ENC_RESIDUAL]];
    [e setBuffer:g->buffers[ENC_X] offset:first*stride atIndex:0];
    [e setBuffer:update offset:0 atIndex:1];
    [e setBuffer:l->vectors offset:g->affine ? 8*stride : 0 atIndex:2];
    uint32_t p[] = {g->dim, g->affine, eos_offset};
    [e setBytes:p length:sizeof(p) atIndex:3];
    [e setBuffer:g->buffers[eos_offset != 0 ? ENC_STARTS : ENC_PHASE] offset:0 atIndex:4];
    [e dispatchThreads:MTLSizeMake(g->dim, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gllm_encoder_layer(id<MTLComputeCommandEncoder> e, GLLMEncoderGraph* g, uint32_t index,
        uint32_t rows, uint32_t kv_rows, uint32_t sequence, bool causal, uint32_t queries, uint32_t eos_offset,
        uint32_t ffn_rows, const GLLMEncoderAttentionPipelines* pipelines, bool head_major) {
    GLLMEncoderLayer* l = &g->layers[index];
    id<MTLBuffer>* b = g->buffers;
    NSUInteger stride = (NSUInteger)g->dim * sizeof(float);
    bool chunked = ffn_rows < rows;
    gllm_encoder_norm(e, g, l, index == 0 || chunked ? NULL : &g->layers[index-1], 0, rows, 0, 0);
    id<MTLBuffer> query_input = b[ENC_NORM];
    if (eos_offset != 0) {
        // The last block needs a full K/V prefix and only the EOS queries.
        query_input = b[ENC_ATTN];
        uint32_t gather[] = {g->dim, eos_offset};
        [e setComputePipelineState:gllm_encoder_pipes[ENC_GATHER_EOS]];
        [e setBuffer:b[ENC_NORM] offset:0 atIndex:0];
        [e setBuffer:query_input offset:0 atIndex:1];
        [e setBuffer:b[ENC_STARTS] offset:0 atIndex:2];
        [e setBytes:gather length:sizeof(gather) atIndex:3];
        [e dispatchThreads:MTLSizeMake(g->dim, queries, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    gllm_encoder_linear(e, l, ENC_Q, query_input, b[ENC_QUERY], queries);
    gllm_encoder_linear(e, l, ENC_K, b[ENC_NORM], b[ENC_KEY], rows);
    gllm_encoder_linear(e, l, ENC_V, b[ENC_NORM], b[ENC_VALUE], rows);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    id<MTLBuffer> keys = head_major ? b[ENC_NORM] : b[ENC_KEY];
    id<MTLBuffer> values = head_major ? b[ENC_ATTN] : b[ENC_VALUE];
    id<MTLBuffer> attention = head_major ? b[ENC_KEY] : b[ENC_ATTN];
    [e setComputePipelineState:pipelines->rotary];
    [e setBuffer:b[ENC_QUERY] offset:0 atIndex:0];
    [e setBuffer:b[ENC_KEY] offset:0 atIndex:1];
    [e setBuffer:b[ENC_VALUE] offset:0 atIndex:2];
    [e setBuffer:b[ENC_PHASE] offset:0 atIndex:3];
    for (uint32_t j = 0; j < 3; ++j) [e setBuffer:l->vectors offset:(g->affine ? (4+j)*stride : 0) atIndex:4+j];
    uint32_t rot[] = {g->dim, g->affine, sequence, queries, eos_offset, rows, kv_rows};
    [e setBytes:rot length:sizeof(rot) atIndex:7];
    id<MTLBuffer> positions = b[sequence == 0 || eos_offset != 0 ? ENC_STARTS : ENC_PHASE];
    [e setBuffer:positions offset:0 atIndex:8];
    if (head_major) {
        [e setBuffer:keys offset:0 atIndex:9];
        [e setBuffer:values offset:0 atIndex:10];
    }
    [e dispatchThreads:MTLSizeMake(g->dim/2, kv_rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    bool tiled = pipelines->tiled != nil && eos_offset == 0 &&
        (causal ? sequence >= 128 && sequence == rows :
            sequence >= 64 && (sequence % 8 == 0 || sequence == rows));
    [e setBuffer:b[ENC_QUERY] offset:0 atIndex:0];
    [e setBuffer:keys offset:0 atIndex:1];
    [e setBuffer:values offset:0 atIndex:2];
    [e setBuffer:attention offset:0 atIndex:3];
    uint32_t attn[] = {g->dim, sequence, causal, eos_offset, 0, kv_rows};
    uint32_t tiled_rows = tiled ? (queries & ~7u) : 0;
    if (tiled_rows != 0) {
        [e setComputePipelineState:pipelines->tiled];
        [e setBytes:attn length:sizeof(attn) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(tiled_rows/8, g->dim/128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (tiled_rows < queries) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if (tiled_rows < queries) {
        // The per-query kernel handles the final incomplete tile.
        attn[4] = tiled_rows;
        [e setComputePipelineState:pipelines->scalar];
        [e setBytes:attn length:sizeof(attn) atIndex:4];
        [e setBuffer:positions offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(queries-tiled_rows, g->dim/128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    gllm_encoder_linear(e, l, ENC_O, attention, b[ENC_QUERY], queries);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (chunked) {
        // Attention has finished reading all K/V rows. Reuse its output
        // slab as the contracting projection's destination for each chunk.
        for (uint32_t first = 0; first < rows; first += ffn_rows) {
            uint32_t count = MIN(ffn_rows, rows-first);
            gllm_encoder_norm(e, g, l, l, 1, count, 0, first);
            gllm_encoder_ffn(e, g, l, b[ENC_ATTN], count);
            gllm_encoder_residual(e, g, l, b[ENC_ATTN], count, 0, first);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        return;
    }
    gllm_encoder_norm(e, g, l, l, 1, queries, eos_offset, 0);
    gllm_encoder_ffn(e, g, l, b[ENC_QUERY], queries);
}

static bool gllm_encoder_forward(void* ptr, const float* x, const float* phases, uint32_t rows, uint32_t sequence, bool causal, const uint32_t* ends, uint32_t count) {
    GLLMEncoderGraph* g = ptr;
    bool packed = count != 0;
    bool bidirectional = !causal && !packed;
    uint32_t limit = bidirectional ? gllm_encoder_max_bidirectional_rows(g) : GLLMEncoderMaxRows;
    if (sequence != rows) limit = MIN(limit, GLLMEncoderMaxRows);
    if (rows == 0 || rows > limit || sequence == 0 ||
        (packed ? !causal : (rows % sequence != 0 || (causal && sequence != rows)))) return false;
    uint32_t kv_rows = bidirectional && sequence == rows && sequence >= 64 &&
        gllm_encoder_pipes[ENC_ATTENTION_TILED] != nil ? (rows+7)&~7u : rows;
    uint32_t ffn_rows = bidirectional ? gllm_encoder_ffn_chunk(g, rows, kv_rows, sequence) : rows;
    uint32_t queries = causal && !g->affine ? (packed ? count : 1) : rows;
    // The positions buffer keeps packed sequence starts first and the
    // compact query-to-original row map at a nonzero offset.
    uint32_t eos_offset = queries < rows ? (packed ? rows : 1) : 0;
    uint32_t positions = eos_offset != 0 ? eos_offset + queries : (packed ? rows : 0);
    @autoreleasepool {
        @synchronized(gllm_queue) {
            GLLMEncoderAttentionPipelines pipes = {gllm_encoder_pipes[ENC_ROTATE], gllm_encoder_pipes[ENC_ATTENTION],
                gllm_encoder_pipes[causal ? ENC_CAUSAL_TILED : ENC_ATTENTION_TILED]};
            bool head_major = false;
            if (bidirectional && pipes.tiled != nil && sequence >= 64 && (sequence % 8 == 0 || sequence == rows)) {
                const char* q = getenv("GOPHERLLM_METAL_ENCODER_QUERY_REGISTERS");
                const char* kv = getenv("GOPHERLLM_METAL_ENCODER_HEAD_MAJOR");
                bool force_queries = q != NULL && strcmp(q, "1") == 0;
                bool disable_queries = q != NULL && strcmp(q, "0") == 0;
                bool force_layout = kv != NULL && strcmp(kv, "1") == 0;
                // Query reuse helped at 48×48 patches. The layout change
                // had a repeatable additional gain at 74×74 patches.
                bool automatic = gllm_encoder_query_registers_default && !g->affine && g->dim == 1024 && sequence >= 2304;
                bool retain_queries = force_queries || (!disable_queries && automatic);
                head_major = force_layout || (kv == NULL && automatic && retain_queries && sequence >= 5476);
                if (head_major && !gllm_encoder_attention_variant(retain_queries, true, force_layout, &pipes)) {
                    if (force_layout) return false;
                    head_major = false;
                }
                if (!head_major && retain_queries &&
                    !gllm_encoder_attention_variant(true, false, force_queries, &pipes) && force_queries) return false;
            }
            if (!gllm_encoder_scratch(g, rows, kv_rows, sequence, positions, ffn_rows, head_major)) {
                gllm_set_error(@"Metal encoder scratch unavailable", nil);
                return false;
            }
            memcpy([g->buffers[ENC_X] contents], x, (NSUInteger)rows * g->dim * sizeof(float));
            memcpy([g->buffers[ENC_PHASE] contents], phases, (NSUInteger)sequence * 128 * sizeof(float));
            if (packed) {
                uint32_t* starts = [g->buffers[ENC_STARTS] contents];
                uint32_t start = 0;
                for (uint32_t i = 0; i < count; ++i) {
                    for (uint32_t j = start; j < ends[i]; ++j) starts[j] = start;
                    start = ends[i];
                    if (eos_offset != 0) starts[eos_offset+i] = start-1;
                }
            } else if (eos_offset != 0) {
                uint32_t* starts = [g->buffers[ENC_STARTS] contents];
                starts[eos_offset] = rows-1;
            }
            id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (e == nil) return false;
            for (uint32_t i = 0; i < g->layer_count; ++i) {
                bool last = i+1 == g->layer_count;
                gllm_encoder_layer(e, g, i, rows, kv_rows, packed ? 0 : sequence, causal,
                    last ? queries : rows, last ? eos_offset : 0, ffn_rows, &pipes, head_major);
            }
            if (ffn_rows == rows)
                gllm_encoder_residual(e, g, &g->layers[g->layer_count-1], g->buffers[ENC_QUERY], queries, eos_offset, 0);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusCompleted) return true;
            gllm_set_error(@"resident encoder command buffer failed", [cb error]);
            return false;
        }
    }
}

static void gllm_encoder_publish(void* ptr, float* x, uint32_t rows, bool causal, const uint32_t* ends, uint32_t count) {
    GLLMEncoderGraph* g = ptr;
    const float* input = [g->buffers[ENC_X] contents];
    if (count != 0) {
        for (uint32_t i = 0; i < count; ++i) {
            NSUInteger offset = (NSUInteger)(ends[i]-1)*g->dim;
            memcpy(x+offset, input+offset, (NSUInteger)g->dim*sizeof(float));
        }
    } else if (causal) {
        NSUInteger offset = (NSUInteger)(rows-1)*g->dim;
        memcpy(x+offset, input+offset, (NSUInteger)g->dim*sizeof(float));
    } else {
        memcpy(x, input, (NSUInteger)rows*g->dim*sizeof(float));
    }
}
