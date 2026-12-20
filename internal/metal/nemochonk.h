// Nano 95B-A7B uses ten of 512 experts per token. Keep one bounded pair
// of staging buffers across all layers, so the GPU never has to wire the
// complete expert banks on machines with limited unified memory.
enum { NemoSelected=10, NemoLatent=768, NemoWidth=4096, NemoMaxBlock=82 };
typedef struct {
    id<MTLComputePipelineState> pipe, activation, reduce;
    id<MTLBuffer> up, down, input, hidden, output, tables;
} GLLMNemo;

static void gllm_nemo_free(void *ptr) {
    GLLMNemo *n=ptr;
    if (!n) return;
    [n->reduce release]; [n->activation release]; [n->pipe release]; [n->up release]; [n->down release];
    [n->input release]; [n->hidden release]; [n->output release];
    [n->tables release];
    free(n);
}

static void *gllm_nemo_new(const char *source, const void *tables, size_t bytes) {
  @autoreleasepool {
    if (!gllm_metal_init()) return NULL;
    GLLMNemo *n=calloc(1,sizeof(*n));
    if (!n) return NULL;
    NSError *error=nil;
    id<MTLLibrary> lib=[gllm_device newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&error];
    id<MTLFunction> fn=[lib newFunctionWithName:@"nemo_iq"];
    if (fn) n->pipe=[gllm_device newComputePipelineStateWithFunction:fn error:&error];
    [fn release];
    fn=[lib newFunctionWithName:@"nemo_activation"];
    if (fn) n->activation=[gllm_device newComputePipelineStateWithFunction:fn error:NULL];
    [fn release];
    fn=[lib newFunctionWithName:@"nemo_reduce"];
    if (fn) n->reduce=[gllm_device newComputePipelineStateWithFunction:fn error:NULL];
    [fn release]; [lib release];
    if (!n->pipe || n->pipe.threadExecutionWidth!=32 || n->pipe.maxTotalThreadsPerThreadgroup<128) {
        gllm_set_error(@"NemoChonk expert pipeline",error);
        gllm_nemo_free(n);
        return NULL;
    }
    const NSUInteger bank=NemoSelected*NemoLatent*NemoWidth/256*NemoMaxBlock;
    const MTLResourceOptions opts=MTLResourceStorageModeShared;
    n->up=[gllm_device newBufferWithLength:bank options:opts];
    n->down=[gllm_device newBufferWithLength:bank options:opts];
    n->input=[gllm_device newBufferWithLength:4*NemoLatent options:opts];
    n->hidden=[gllm_device newBufferWithLength:4*NemoSelected*NemoWidth options:opts];
    n->output=[gllm_device newBufferWithLength:4*NemoSelected*NemoLatent options:opts];
    n->tables=[gllm_device newBufferWithBytes:tables length:bytes options:opts];
    if (!n->up || !n->down || !n->input || !n->hidden || !n->output || !n->tables) {
        gllm_nemo_free(n);
        return NULL;
    }
    return n;
  }
}

static bool gllm_nemo_ffn(void *ptr, void *upPtr, void *downPtr, const float *input, float *output) {
  @autoreleasepool {
    GLLMNemo *n=ptr;
    GLLMMetalWeight *up=upPtr, *down=downPtr;
    bool q4=up->row_bytes==up->cols/256*144;
    int bytes=q4?144:176;
    if (!n->activation || n->activation.maxTotalThreadsPerThreadgroup<128 || up->cols%256 || down->cols%256 ||
        up->row_bytes!=up->cols/256*bytes || down->row_bytes!=down->cols/256*bytes ||
        up->rows!=down->cols || up->rows%128) return false;
    memcpy(up->x.contents,input,up->cols*sizeof(float));
    id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return false;
    if (q4) gllm_metal_encode_q4k(enc,up,up->x,4);
    else gllm_metal_encode_q5k(enc,up,up->x);
    [enc setComputePipelineState:n->activation];
    [enc setBuffer:up->out offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(up->rows/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    if (q4) gllm_metal_encode_q4k(enc,down,up->out,4);
    else gllm_metal_encode_q5k(enc,down,up->out);
    [enc endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) return false;
    memcpy(output,down->out.contents,down->rows*sizeof(float));
    return true;
  }
}

static void gllm_nemo_dispatch(GLLMNemo *n,id<MTLComputeCommandEncoder> e,bool up,uint32_t type,uint32_t bytes,uint32_t offset) {
    uint32_t cols=up?NemoLatent:NemoWidth, rows=up?NemoWidth:NemoLatent;
    uint32_t params[]={cols,rows,type,bytes};
    [e setBuffer:up?n->up:n->down offset:0 atIndex:0];
    [e setBuffer:up?n->input:n->hidden offset:0 atIndex:1];
    [e setBuffer:up?n->hidden:n->output offset:0 atIndex:2];
    [e setBuffer:n->tables offset:offset atIndex:3];
    [e setBytes:params length:sizeof(params) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(NemoSelected*rows/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static bool gllm_nemo_eval(void *ptr, const uint8_t *up, const uint8_t *down,
        const uint32_t *ids, const uint32_t *formats, const float *input, float *output,
        void *compressPtr, void *expandPtr, const float *norm, const float *mix, float eps) {
  @autoreleasepool {
    GLLMNemo *n=ptr;
    GLLMMetalWeight *compress=compressPtr,*expand=expandPtr;
    if (compress && (!expand || !n->reduce || n->reduce.threadExecutionWidth!=32 ||
            n->reduce.maxTotalThreadsPerThreadgroup<256 ||
            compress->row_bytes!=compress->cols/32*34 || expand->row_bytes!=expand->cols/32*34)) return false;
    size_t u=NemoLatent*NemoWidth/256*formats[1], d=NemoLatent*NemoWidth/256*formats[4];
    dispatch_apply(NemoSelected, DISPATCH_APPLY_AUTO, ^(size_t i) {
        memcpy((uint8_t*)n->up.contents+i*u,up+ids[i]*u,u);
        memcpy((uint8_t*)n->down.contents+i*d,down+ids[i]*d,d);
    });
    if (compress) memcpy(compress->x.contents,input,compress->cols*sizeof(float));
    else memcpy(n->input.contents,input,NemoLatent*sizeof(float));
    id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return false;
    if (compress) gllm_metal_encode_q8_0_to(e,compress,compress->x,n->input,1);
    [e setComputePipelineState:n->pipe];
    gllm_nemo_dispatch(n,e,true,formats[0],formats[1],formats[2]);
    gllm_nemo_dispatch(n,e,false,formats[3],formats[4],formats[5]);
    if (compress) {
        [e setComputePipelineState:n->reduce];
        [e setBuffer:n->output offset:0 atIndex:0];
        [e setBuffer:expand->x offset:0 atIndex:1];
        [e setBytes:norm length:NemoLatent*sizeof(float) atIndex:2];
        [e setBytes:mix length:NemoSelected*sizeof(float) atIndex:3];
        [e setBytes:&eps length:sizeof(float) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        gllm_metal_encode_q8_0_to(e,expand,expand->x,expand->out,1);
    }
    [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) return false;
    if (compress) memcpy(output,expand->out.contents,expand->rows*sizeof(float));
    else memcpy(output,n->output.contents,NemoSelected*NemoLatent*sizeof(float));
    return true;
  }
}
