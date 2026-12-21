// Nano 95B-A7B uses ten of 512 experts per token. Alternate between two pairs
// of staging buffers across all layers, so the GPU never has to wire the
// complete expert banks on machines with limited unified memory.
enum { NemoSelected=10, NemoLatent=768, NemoWidth=4096, NemoBatch=64, NemoTile=32 };
typedef struct {
    id<MTLComputePipelineState> iq[7][2], activation, reduce, iq4, conv, delta, headNorm, ffnInput;
    id<MTLBuffer> up[2], down[2], input, hidden, output, tables, routedX, routedY, reduced;
    id<MTLBuffer> x, y, tmp, projections[6];
    id<MTLBuffer> filter, norm, streams;
} GLLMNemo;

static void gllm_nemo_free(void *ptr) {
    GLLMNemo *n=ptr;
    if (!n) return;
    [n->streams release]; [n->ffnInput release];
    [n->conv release]; [n->delta release]; [n->headNorm release];
    [n->x release]; [n->y release]; [n->tmp release];
    for (int i=0; i<6; i++) [n->projections[i] release];
    [n->filter release]; [n->norm release];
    [n->iq4 release]; [n->reduce release]; [n->activation release];
    for (int i=0; i<7; i++) {
        [n->iq[i][0] release];
        [n->iq[i][1] release];
    }
    for (int i=0; i<2; i++) { [n->up[i] release]; [n->down[i] release]; }
    [n->input release]; [n->hidden release]; [n->output release];
    [n->routedX release]; [n->routedY release]; [n->reduced release];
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
    id<MTLComputePipelineState> (^pipeline)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
        id<MTLFunction> fn=[lib newFunctionWithName:name];
        if (!fn) return (id<MTLComputePipelineState>)nil;
        id<MTLComputePipelineState> pipe=[gllm_device newComputePipelineStateWithFunction:fn error:NULL];
        [fn release];
        return pipe;
    };
    // Specialize the IQ unpacker and loop bound once for each projection.
    const uint32_t types[]={16,17,19,22};
    for (int i=0; i<4; i++) {
        uint32_t type=types[i];
        for (int dir=0; dir<2; dir++) {
            bool up=dir==1;
            MTLFunctionConstantValues *values=[[MTLFunctionConstantValues alloc] init];
            [values setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
            [values setConstantValue:&up type:MTLDataTypeBool atIndex:1];
            id<MTLFunction> fn=[lib newFunctionWithName:@"nemo_iq" constantValues:values error:&error];
            [values release];
            id<MTLComputePipelineState> iq=fn?[gllm_device newComputePipelineStateWithFunction:fn error:&error]:nil;
            [fn release];
            n->iq[type-16][dir]=iq;
            if (!iq || iq.threadExecutionWidth!=32 || iq.maxTotalThreadsPerThreadgroup<128) {
                gllm_set_error(@"NemoChonk expert pipeline",error);
                [lib release];
                gllm_nemo_free(n);
                return NULL;
            }
        }
    }
    n->activation=pipeline(@"nemo_activation");
    n->reduce=pipeline(@"nemo_reduce");
    n->iq4=pipeline(@"nemo_iq4_xs");
    n->conv=pipeline(@"nemo_conv");
    n->delta=pipeline(@"nemo_delta");
    n->headNorm=pipeline(@"nemo_head_norm");
    n->ffnInput=pipeline(@"nemo_ffn_input");
    [lib release];
    n->tables=[gllm_device newBufferWithBytes:tables length:bytes options:MTLResourceStorageModeShared];
    if (!n->tables) {
        gllm_nemo_free(n);
        return NULL;
    }
    return n;
  }
}

static bool gllm_nemo_reserve(id<MTLBuffer> *buffer, size_t floats) {
    if (*buffer && (*buffer).length >= floats*sizeof(float)) return true;
    id<MTLBuffer> next=[gllm_device newBufferWithLength:floats*sizeof(float) options:MTLResourceStorageModeShared];
    if (!next) return false;
    [*buffer release];
    *buffer=next;
    return true;
}

static bool gllm_nemo_project(GLLMNemo *n, id<MTLComputeCommandEncoder> enc,
                              GLLMMetalWeight *w, id<MTLBuffer> input, id<MTLBuffer> out, int batch) {
    if (w->cols%256 || w->rows%4) return false;
    int blocks=w->cols/256;
    if (batch>=5 && batch<=16 && gllm_metal_matrix_enabled()) {
        uint32_t quant=w->row_bytes==blocks*144 ? 4 : w->row_bytes==blocks*176 ? 5 :
                       w->row_bytes==blocks*210 ? 6 : w->row_bytes==blocks*272 ? 8 : w->row_bytes==blocks*136 ? 23 : 0;
        id<MTLComputePipelineState> pipe=gllm_metal_matrix_pipeline_variant(quant,MATRIX_SHORT);
        if (pipe) {
            gllm_metal_dispatch_matrix(enc,w,input,out,pipe,0,batch,false,1);
            return true;
        }
    }
    if (w->row_bytes==blocks*144) {
        gllm_metal_encode_q4k_to(enc,w,input,out,batch,4);
    } else if (w->row_bytes==blocks*176) {
        gllm_metal_encode_q5k_to(enc,w,input,out,batch);
    } else if (w->row_bytes==blocks*210) {
        gllm_metal_encode_q6k_to(enc,w,input,out,batch,4);
    } else if (w->row_bytes==blocks*272) {
        gllm_metal_encode_q8_0_to(enc,w,input,out,batch);
    } else if (w->row_bytes==blocks*136 && n->iq4.threadExecutionWidth==32 &&
               n->iq4.maxTotalThreadsPerThreadgroup>=128) {
        if (gllm_metal_encode_matrix(enc,w,input,out,batch,23)) return true;
        uint32_t shape[]={w->cols,w->rows};
        [enc setComputePipelineState:n->iq4];
        [enc setBuffer:w->weights offset:w->weight_offset atIndex:0];
        [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:shape length:sizeof(shape) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(w->rows/4,batch,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    } else {
        return false;
    }
    return true;
}

static bool gllm_nemo_encode_ffn(GLLMNemo *n, id<MTLComputeCommandEncoder> enc,
                                  GLLMMetalWeight *up, GLLMMetalWeight *down, int batch) {
    if (!gllm_nemo_project(n,enc,up,n->x,n->tmp,batch)) return false;
    [enc setComputePipelineState:n->activation];
    [enc setBuffer:n->tmp offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(batch*up->rows/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    return gllm_nemo_project(n,enc,down,n->tmp,n->y,batch);
}

static bool gllm_nemo_ffn(void *ptr, void *upPtr, void *downPtr, const float *input, float *output, int batch) {
  @autoreleasepool {
    GLLMNemo *n=ptr;
    GLLMMetalWeight *up=upPtr, *down=downPtr;
    if (!n->activation || n->activation.maxTotalThreadsPerThreadgroup<128 ||
        up->rows!=down->cols || up->rows%128 || !gllm_nemo_reserve(&n->x,batch*up->cols) ||
        !gllm_nemo_reserve(&n->tmp,batch*up->rows) || !gllm_nemo_reserve(&n->y,batch*down->rows)) return false;
    memcpy(n->x.contents,input,batch*up->cols*sizeof(float));
    id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return false;
    if (!gllm_nemo_encode_ffn(n,enc,up,down,batch)) {
        [enc endEncoding];
        return false;
    }
    [enc endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) return false;
    memcpy(output,n->y.contents,batch*down->rows*sizeof(float));
    return true;
  }
}

static void gllm_nemo_dispatch(GLLMNemo *n, id<MTLComputeCommandEncoder> e, int bank,
                               bool up, const uint32_t *format, int count) {
    uint32_t rows=up?NemoWidth:NemoLatent;
    [e setComputePipelineState:n->iq[format[0]-16][up]];
    [e setBuffer:up?n->up[bank]:n->down[bank] offset:0 atIndex:0];
    [e setBuffer:up?n->input:n->hidden offset:0 atIndex:1];
    [e setBuffer:up?n->hidden:n->output offset:0 atIndex:2];
    [e setBuffer:n->tables offset:format[2] atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(rows/4,count,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static bool gllm_nemo_eval(void *ptr, const uint8_t *up, const uint8_t *down,
        const uint32_t *ids, const uint32_t *formats, const float *input, float *output,
        void *compressPtr, void *expandPtr, const float *norm, const float *mix, float eps, int count) {
  @autoreleasepool {
    GLLMNemo *n=ptr;
    GLLMMetalWeight *compress=compressPtr,*expand=expandPtr;
    if (compress && (!expand || !n->reduce || n->reduce.threadExecutionWidth!=32 ||
            n->reduce.maxTotalThreadsPerThreadgroup<256 ||
            compress->row_bytes!=compress->cols/32*34 || expand->row_bytes!=expand->cols/32*34)) return false;
    size_t u=NemoLatent*NemoWidth/256*formats[1], d=NemoLatent*NemoWidth/256*formats[4];
    if (count<1 || count>NemoBatch) return false;
    // Number planes in first-use order. A route retains its original
    // output row, even when it shares a plane with a later token.
    uint16_t index[512]={0};
    uint32_t unique[512];
    int used=0;
    for (int i=0;i<count*NemoSelected;i++) {
        uint32_t id=ids[i];
        if (id>=512) return false;
        if (!index[id]) {
            unique[used++]=id;
            index[id]=used;
        }
    }
    for (int i=0; i<2 && i*NemoTile<used; i++) {
        int planes=MIN(NemoTile,used-i*NemoTile);
        if (!gllm_nemo_reserve(&n->up[i],planes*u/4) ||
            !gllm_nemo_reserve(&n->down[i],planes*d/4)) return false;
    }
    if (!gllm_nemo_reserve(&n->hidden,count*NemoSelected*NemoWidth) ||
        !gllm_nemo_reserve(&n->output,count*NemoSelected*NemoLatent) ||
        !gllm_nemo_reserve(&n->input,count*NemoLatent)) return false;
    if (compress && (!gllm_nemo_reserve(&n->routedX,count*compress->cols) ||
                     !gllm_nemo_reserve(&n->reduced,count*NemoLatent) ||
                     !gllm_nemo_reserve(&n->routedY,count*expand->rows))) return false;
    if (compress) memcpy(n->routedX.contents,input,count*compress->cols*sizeof(float));
    else memcpy(n->input.contents,input,NemoLatent*sizeof(float));

    id<MTLCommandBuffer> cb=nil;
    for (int first=0; first<used; first+=NemoTile) {
        int bank=(first/NemoTile)&1, planes=MIN(NemoTile,used-first);
        uint8_t *dstUp=n->up[bank].contents,*dstDown=n->down[bank].contents;
        const uint32_t *selected=unique+first;
        dispatch_apply(planes, DISPATCH_APPLY_AUTO, ^(size_t i) {
            memcpy(dstUp+i*u,up+selected[i]*u,u);
            memcpy(dstDown+i*d,down+selected[i]*d,d);
        });
        struct { uint16_t plane, row; } routes[NemoBatch*NemoSelected];
        int jobs=0;
        for (int i=0;i<count*NemoSelected;i++) {
            int slot=index[ids[i]]-1-first;
            if (slot>=0 && slot<planes) {
                routes[jobs].plane=slot;
                routes[jobs++].row=i;
            }
        }
        // Only the other bank can be in flight. Join before reusing
        // activations or returning to the caller on any error.
        if (cb) {
            [cb waitUntilCompleted];
            if (cb.status!=MTLCommandBufferStatusCompleted) return false;
        }
        cb=gllm_metal_new_command_buffer();
        id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
        if (!e) return false;
        if (compress && first==0) gllm_metal_encode_q8_0_to(e,compress,n->routedX,n->input,count);
        [e setBytes:routes length:jobs*sizeof(routes[0]) atIndex:4];
        gllm_nemo_dispatch(n,e,bank,true,formats,jobs);
        gllm_nemo_dispatch(n,e,bank,false,formats+3,jobs);
        if (compress && first+planes==used) {
            [e setComputePipelineState:n->reduce];
            [e setBuffer:n->output offset:0 atIndex:0];
            [e setBuffer:n->reduced offset:0 atIndex:1];
            [e setBytes:norm length:NemoLatent*sizeof(float) atIndex:2];
            [e setBytes:mix length:count*NemoSelected*sizeof(float) atIndex:3];
            [e setBytes:&eps length:sizeof(float) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            gllm_metal_encode_q8_0_to(e,expand,n->reduced,n->routedY,count);
        }
        [e endEncoding];
        [cb commit];
    }
    [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) return false;
    if (compress) memcpy(output,n->routedY.contents,count*expand->rows*sizeof(float));
    else memcpy(output,n->output.contents,NemoSelected*NemoLatent*sizeof(float));
    return true;
  }
}

// The Go owner pins this page-aligned allocation for the buffer lifetime.
static void *gllm_nemo_bind(float *data, size_t bytes) {
    return [gllm_device newBufferWithBytesNoCopy:data length:bytes
        options:MTLResourceStorageModeShared deallocator:nil];
}

static void gllm_nemo_unbind(void *buffer) {
    [(id<MTLBuffer>)buffer release];
}

static bool gllm_nemo_delta(void *ptr, void *const *matrices, int count,
                            const float *x, float *out, void *buffer, int src, int dst,
                            const float *filter, const float *a, const float *dt,
                            const float *norm, float eps, float minDecay,
                            float *s0, float *s1, float *s2, const float *link, const float *ffnNorm) {
  @autoreleasepool {
    GLLMNemo *n=ptr;
    enum { channels=16896, rows=1536, width=3072 };
    id<MTLBuffer> arena=buffer;
    GLLMMetalWeight *up=matrices[7], *down=matrices[8];
    const size_t streamSize=count*width;
    if (up) {
        if (!n->ffnInput || n->ffnInput.threadExecutionWidth!=32 ||
            n->ffnInput.maxTotalThreadsPerThreadgroup<256 || !n->activation ||
            n->activation.maxTotalThreadsPerThreadgroup<128 || up->rows%128 ||
            !gllm_nemo_reserve(&n->streams,3*streamSize+width) ||
            !gllm_nemo_reserve(&n->tmp,count*up->rows)) return false;
        float *streams=n->streams.contents;
        memcpy(streams,s0,streamSize*sizeof(float));
        memcpy(streams+streamSize,s1,streamSize*sizeof(float));
        memcpy(streams+2*streamSize,s2,streamSize*sizeof(float));
        memcpy(streams+3*streamSize,ffnNorm,width*sizeof(float));
    }
    const NSUInteger taps=3*channels*sizeof(float), stride=taps+rows*128*sizeof(float);
    const int sizes[]={3072,9216,4608,1536,24,72};
    for (int i=0;i<6;i++) {
        if (!gllm_nemo_reserve(&n->projections[i],count*sizes[i])) return false;
    }
    if (!n->conv || !n->delta || !n->headNorm ||
        n->conv.threadExecutionWidth!=32 || n->delta.threadExecutionWidth!=32 ||
        n->headNorm.threadExecutionWidth!=32 ||
        !gllm_nemo_reserve(&n->x,count*width) || !gllm_nemo_reserve(&n->y,count*width) ||
        !gllm_nemo_reserve(&n->tmp,count*rows) || !gllm_nemo_reserve(&n->filter,4*channels) ||
        !gllm_nemo_reserve(&n->norm,rows)) return false;
    memcpy(n->x.contents,x,count*width*sizeof(float));
    memcpy(n->filter.contents,filter,4*channels*sizeof(float));
    memcpy(n->norm.contents,norm,rows*sizeof(float));
    struct {uint32_t count; float eps, minDecay;} p={count,eps,minDecay};
    id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return false;
    for (int i=0;i<6;i++) {
        if (!gllm_nemo_project(n,e,matrices[i],n->x,n->projections[i],count)) {
            [e endEncoding];
            return false;
        }
    }
    MTLSize threads=MTLSizeMake(128,1,1);
    [e setComputePipelineState:n->conv];
    for (int i=0;i<3;i++) [e setBuffer:n->projections[i] offset:0 atIndex:i];
    [e setBuffer:arena offset:src*stride atIndex:3];
    [e setBuffer:arena offset:dst*stride atIndex:6];
    [e setBuffer:n->filter offset:0 atIndex:4];
    [e setBytes:&p length:sizeof(p) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(channels/512,1,1) threadsPerThreadgroup:threads];

    [e setComputePipelineState:n->delta];
    for (int i=3;i<6;i++) [e setBuffer:n->projections[i] offset:0 atIndex:i];
    [e setBuffer:arena offset:src*stride+taps atIndex:6];
    [e setBuffer:arena offset:dst*stride+taps atIndex:11];
    [e setBuffer:n->tmp offset:0 atIndex:7];
    [e setBytes:a length:24*sizeof(float) atIndex:8];
    [e setBytes:dt length:24*sizeof(float) atIndex:9];
    [e setBytes:&p length:sizeof(p) atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake(rows/4,1,1) threadsPerThreadgroup:threads];

    [e setComputePipelineState:n->headNorm];
    [e setBuffer:n->tmp offset:0 atIndex:0];
    [e setBuffer:n->norm offset:0 atIndex:1];
    [e setBytes:&p length:sizeof(p) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(count*rows/256,1,1) threadsPerThreadgroup:threads];
    if (!gllm_nemo_project(n,e,matrices[6],n->tmp,n->y,count)) {
        [e endEncoding];
        return false;
    }
    if (up) {
        [e setComputePipelineState:n->ffnInput];
        [e setBuffer:n->streams offset:0 atIndex:0];
        [e setBuffer:n->y offset:0 atIndex:1];
        [e setBuffer:n->x offset:0 atIndex:2];
        [e setBytes:link length:16*sizeof(float) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        if (!gllm_nemo_encode_ffn(n,e,up,down,count)) {
            [e endEncoding];
            return false;
        }
    }
    [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) return false;
    if (up) {
        const float *streams=n->streams.contents;
        memcpy(s0,streams,streamSize*sizeof(float));
        memcpy(s1,streams+streamSize,streamSize*sizeof(float));
        memcpy(s2,streams+2*streamSize,streamSize*sizeof(float));
    }
    memcpy(out,n->y.contents,count*width*sizeof(float));
    return true;
  }
}

// For MQA the K/V cache stays on the host. Batch the three input
// projections, then issue the output projection after causal attention.
static bool gllm_nemo_projections(void *ptr, void *const *matrices, int size, int count,
                                  const float *x, float *q, float *k, float *v) {
  @autoreleasepool {
    GLLMNemo *n=ptr;
    GLLMMetalWeight *first=matrices[0];
    float *out[]={q,k,v};
    if (!gllm_nemo_reserve(&n->x,count*first->cols)) return false;
    memcpy(n->x.contents,x,count*first->cols*sizeof(float));
    id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return false;
    for (int i=0;i<size;i++) {
        GLLMMetalWeight *w=matrices[i];
        if (!gllm_nemo_reserve(&n->projections[i],count*w->rows) ||
            !gllm_nemo_project(n,e,w,n->x,n->projections[i],count)) {
            [e endEncoding];
            return false;
        }
    }
    [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) return false;
    for (int i=0;i<size;i++) {
        GLLMMetalWeight *w=matrices[i];
        memcpy(out[i],n->projections[i].contents,count*w->rows*sizeof(float));
    }
    return true;
  }
}
