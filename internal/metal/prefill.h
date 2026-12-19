// Bounded whole-chunk dense prefill. All intermediates remain on the GPU.
static const char* gllm_prefill_source =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
GLLM_METAL_KV_SOURCE
"struct PN { uint n; float eps; uint stride; uint parts; };\n"
"kernel void pf_add_norm(device float* x [[buffer(0)]],const device float* update [[buffer(1)]],const device float* w [[buffer(2)]],device float* y [[buffer(3)]],constant PN& p [[buffer(4)]],uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {\n"
" threadgroup float sums[8];\n"
" float sum=0;uint base=group*p.n;\n"
" for(uint i=tid;i<p.n;i+=256){\n"
"  float delta=update[base+i];\n"
"  for(uint k=1;k<p.parts;k++)delta+=update[base+i+k*p.stride];\n"
"  float value=x[base+i]+delta;x[base+i]=value;sum+=value*value;\n"
" }\n"
" sum=simd_sum(sum);if(lane==0)sums[sg]=sum;\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" float total=simd_sum(lane<8?sums[lane]:0.0f);\n"
" float scale=rsqrt(total/float(p.n)+p.eps);\n"
" for(uint i=tid;i<p.n;i+=256)y[base+i]=x[base+i]*scale*w[i];\n"
"}\n"
"struct PR { uint heads,kvheads,interleaved,flags; float epsilon; };\n"
"kernel void pf_rope_kv(const device float* q [[buffer(0)]],const device float* k [[buffer(1)]],const device float* v [[buffer(2)]],device float* rotatedQ [[buffer(3)]],device uchar* pendingK [[buffer(4)]],device uchar* pendingV [[buffer(5)]],const device float* sn [[buffer(6)]],const device float* cs [[buffer(7)]],const device float* temperature [[buffer(8)]],const device float* qnorm [[buffer(9)]],const device float* knorm [[buffer(10)]],constant PR& p [[buffer(11)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint head=group.x+((p.flags&4u)!=0?p.heads:0),token=group.y,qkHeads=p.heads+p.kvheads;\n"
" uint kvBase=token*p.kvheads*128;\n"
" if(head>=qkHeads) { uint i=kvBase+(head-qkHeads)*128+tid;gllm_kv_store(pendingV,i,v[i]);return; }\n"
" bool key=head>=p.heads;\n"
" uint base=key?kvBase+(head-p.heads)*128:(token*p.heads+head)*128;\n"
" const device float* row=(key?k:q)+base;\n"
" bool normalize=(p.flags & (key?2u:1u))!=0;\n"
" threadgroup float sums[4],values[128];\n"
" if(normalize) {\n"
"  float x=row[tid],sum=simd_sum(x*x);\n"
"  if(lane==0)sums[simd]=sum;\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  float scale=rsqrt(simd_sum(lane<4?sums[lane]:0.0f)/128.0f+p.epsilon);\n"
"  values[tid]=x*scale*(key?knorm:qnorm)[tid];\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" }\n"
" if((p.flags&8u)!=0) {\n"
"  float value=normalize?values[tid]:row[tid];\n"
"  if(key)gllm_kv_store(pendingK,base+tid,value);else rotatedQ[base+tid]=value*temperature[token];\n"
"  return;\n"
" }\n"
" uint j=p.interleaved?tid/2:tid%64;\n"
" uint a=p.interleaved?2*j:j,b=p.interleaved?2*j+1:j+64;\n"
" float s=sn[token*64+j],c=cs[token*64+j];\n"
" float lo=normalize?values[a]:row[a],hi=normalize?values[b]:row[b];\n"
" float value=tid==a?lo*c-hi*s:lo*s+hi*c;\n"
" if(key)gllm_kv_store(pendingK,base+tid,value);else rotatedQ[base+tid]=value*temperature[token];\n"
"}\n"
"struct PA { uint heads,kvheads,stride,start_pos,window,chunks,base_token,out_base; float scale; };\n"
"inline float4 pf_kv(const device uchar* prefix,const device uchar* pending,uint t,uint start,uint stride,uint kv,uint lane) {\n"
" const device uchar* data=t<start?prefix:pending;\n"
" ulong o=ulong(t<start?t:t-start)*stride+kv*128+lane;\n"
" return gllm_kv_vector(data,o);\n"
"}\n"
"kernel void pf_attention(const device float* q [[buffer(0)]],const device uchar* k [[buffer(1)]],const device uchar* v [[buffer(2)]],const device uchar* pendingK [[buffer(3)]],const device uchar* pendingV [[buffer(4)]],device float* out [[buffer(5)]],constant PA& p [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint token=group.x+p.base_token,head=group.y,kv=head/(p.heads/p.kvheads),pos=p.start_pos+token;\n"
" uint lo=p.window>0 && pos>p.window?pos-p.window:0;\n"
" ulong qo=ulong(token)*p.heads*128+head*128+lane;\n"
" float4 query=float4(q[qo],q[qo+32],q[qo+64],q[qo+96]);\n"
" float m=-INFINITY,s=0;float4 acc=0;\n"
" for(uint t=lo;t<=pos;t++) {\n"
"  float score=simd_sum(dot(query,pf_kv(k,pendingK,t,p.start_pos,p.stride,kv,lane)))*p.scale;\n"
"  float next=max(m,score),a=exp(m-next),b=exp(score-next);\n"
"  acc=acc*a+pf_kv(v,pendingV,t,p.start_pos,p.stride,kv,lane)*b;s=s*a+b;m=next;\n"
" }\n"
" ulong o=qo-ulong(p.out_base)*p.heads*128;\n"
" out[o]=acc.x/s;out[o+32]=acc.y/s;out[o+64]=acc.z/s;out[o+96]=acc.w/s;\n"
"}\n"
"kernel void pf_attention_part(const device float* q [[buffer(0)]],const device uchar* k [[buffer(1)]],const device uchar* v [[buffer(2)]],const device uchar* pendingK [[buffer(3)]],const device uchar* pendingV [[buffer(4)]],device float* partial [[buffer(5)]],constant PA& p [[buffer(6)]],uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint token=group.x+p.base_token,head=group.y,kv=head/(p.heads/p.kvheads),pos=p.start_pos+token;\n"
" uint lo=p.window>0 && pos>p.window?pos-p.window:0;\n"
" uint start=lo+group.z*32,end=min(start+32,pos+1);\n"
" ulong po=((ulong(group.x)*p.heads+head)*p.chunks+group.z)*130;\n"
" if(start>=end) {\n"
"  partial[po+lane]=0;partial[po+lane+32]=0;partial[po+lane+64]=0;partial[po+lane+96]=0;\n"
"  if(lane==0){partial[po+128]=-INFINITY;partial[po+129]=0;}return;\n"
" }\n"
" ulong qo=ulong(token)*p.heads*128+head*128+lane;\n"
" float4 query=float4(q[qo],q[qo+32],q[qo+64],q[qo+96]);\n"
" float m=-INFINITY,s=0;float4 acc=0;\n"
" for(uint t=start;t<end;t++) {\n"
"  float score=simd_sum(dot(query,pf_kv(k,pendingK,t,p.start_pos,p.stride,kv,lane)))*p.scale;\n"
"  float next=max(m,score),a=exp(m-next),b=exp(score-next);\n"
"  acc=acc*a+pf_kv(v,pendingV,t,p.start_pos,p.stride,kv,lane)*b;s=s*a+b;m=next;\n"
" }\n"
" partial[po+lane]=acc.x;partial[po+lane+32]=acc.y;partial[po+lane+64]=acc.z;partial[po+lane+96]=acc.w;\n"
" if(lane==0){partial[po+128]=m;partial[po+129]=s;}\n"
"}\n"
"kernel void pf_attention_merge(const device float* partial [[buffer(0)]],device float* out [[buffer(1)]],constant PA& p [[buffer(2)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint token=group.x+p.base_token,head=group.y;\n"
" float m=-INFINITY;\n"
" for(uint c=0;c<p.chunks;c++)m=max(m,partial[(ulong(group.x)*p.heads*p.chunks+head*p.chunks+c)*130+128]);\n"
" float s=0;float4 acc=0;\n"
" for(uint c=0;c<p.chunks;c++) {\n"
"  ulong po=(ulong(group.x)*p.heads*p.chunks+head*p.chunks+c)*130;\n"
"  float a=exp(partial[po+128]-m);s+=a*partial[po+129];\n"
"  acc+=a*float4(partial[po+lane],partial[po+lane+32],partial[po+lane+64],partial[po+lane+96]);\n"
" }\n"
" ulong o=ulong(token-p.out_base)*p.heads*128+head*128+lane;\n"
" out[o]=acc.x/s;out[o+32]=acc.y/s;out[o+64]=acc.z/s;out[o+96]=acc.w/s;\n"
"}\n"
;

// One serialized decoder owns bounded private prefill scratch. Pending KV rows
// never alias a shared Go cache: a failed/canceled submission publishes nothing.
enum {
 PF_X,PF_XN,PF_Q,PF_QR,PF_K,PF_V,PF_ATTN,PF_PROJ,PF_GATE,PF_UP,PF_HID,
 PF_SN,PF_CS,PF_TEMP,PF_PENDING_K,PF_PENDING_V,PF_PARTIAL,PF_LOGITS,PF_ARGMAX,PF_RECENT,PF_LBZ,PF_SPLIT,PF_BUFFERS,
};
#define GLLM_PREFILL_PARTIAL_BYTES ((NSUInteger)64*1024*1024)
#define GLLM_PREFILL_TOTAL_BYTES ((NSUInteger)256*1024*1024)
typedef struct { id<MTLBuffer> b[PF_BUFFERS]; } GLLMPrefill;
typedef enum { GLLM_PREFILL_ALL_ROWS, GLLM_PREFILL_LAST_ROW, GLLM_PREFILL_KV_ONLY } GLLMPrefillOutput;
typedef struct { uint32_t n; float eps; uint32_t stride,parts; } GLLMPrefillNorm;
typedef struct { uint32_t heads,kvheads,interleaved,flags;float epsilon; } GLLMPrefillRope;
typedef struct { uint32_t heads,kvheads,stride,start_pos,window,chunks,base_token,out_base;float scale; } GLLMPrefillAttention;
static id<MTLComputePipelineState> gllm_prefill_pipes[2][5]={{nil}};

static void gllm_prefill_release(void* ptr) {
 GLLMPrefill* p=ptr;if(p==NULL)return;
 for(int i=0;i<PF_BUFFERS;i++)[p->b[i] release];
 free(p);
}
static bool gllm_prefill_init(bool halfKV) {
 // Packed projection kernels are initialized when their weights are prepared.
 if(!gllm_decode_init())return false;
 static id<MTLLibrary> lib=nil;
 @synchronized(gllm_queue) {
  if(gllm_prefill_pipes[halfKV][0]!=nil)return true;
  NSError* error=nil;
  if(lib==nil)lib=[gllm_device newLibraryWithSource:[NSString stringWithUTF8String:gllm_prefill_source] options:nil error:&error];
  if(lib==nil){gllm_set_error(@"prefill shader compilation failed",error);return false;}
  NSString* names[5]={@"pf_rope_kv",@"pf_attention",@"pf_attention_part",@"pf_attention_merge",@"pf_add_norm"};
  id<MTLComputePipelineState> pipes[5]={nil};bool ok=true;
  MTLFunctionConstantValues* options=[MTLFunctionConstantValues new];
  if(halfKV)[options setConstantValue:&halfKV type:MTLDataTypeBool atIndex:4];
  for(int i=0;i<5;i++){
   if(i==3)[options reset];
   id<MTLFunction> fn=[lib newFunctionWithName:names[i] constantValues:options error:&error];
   pipes[i]=fn!=nil?[gllm_device newComputePipelineStateWithFunction:fn error:&error]:nil;[fn release];
   if(pipes[i]==nil || [pipes[i] threadExecutionWidth]!=32 || [pipes[i] maxTotalThreadsPerThreadgroup]<(i==4?256:128))ok=false;
  }
  [options release];
  if(!ok){for(int i=0;i<5;i++)[pipes[i] release];gllm_set_error(@"prefill pipelines unavailable",error);return false;}
  for(int i=0;i<5;i++)gllm_prefill_pipes[halfKV][i]=pipes[i];
  if(gllm_prefill_pipes[0][0]!=nil && gllm_prefill_pipes[1][0]!=nil){[lib release];lib=nil;}
  return true;
 }
 return false;
}
static bool gllm_prefill_buffers(GLLMDecoder* d,int batch,int start_pos,bool tiled,bool verify,bool split) {
 NSUInteger p=(NSUInteger)batch,q=(NSUInteger)d->heads*128,kv=(NSUInteger)d->kvheads*128;
 NSUInteger gate=d->littleBitZ!=nil?0:p*d->hidden;
 NSUInteger chunks=((NSUInteger)start_pos+p+31)/32;
 NSUInteger partial=tiled?MIN(GLLM_PREFILL_PARTIAL_BYTES/sizeof(float),p*q/128*chunks*130):1;
 NSUInteger f=sizeof(float),pendingBytes=p*kv*d->layers*(d->halfKV?sizeof(uint16_t):f);
 NSUInteger sizes[PF_BUFFERS]={
  p*d->dim*f,p*d->dim*f,p*q*f,p*q*f,p*kv*f,p*kv*f,p*q*f,p*d->dim*f,gate*f,gate*f,p*d->hidden*f,
  p*64*f,p*64*f,p*f,pendingBytes,pendingBytes,partial*f,
  (verify?p*d->outputWeight->rows:1)*f,(verify?p*2:1)*f,(verify?p*GLLM_REPEAT_WINDOW:1)*f,
  d->littleBitZ!=nil?2*p*d->littleBitStride:0,
 };
 GLLMPrefill* work=d->prefill;
 NSUInteger total=0;
 for(int i=0;i<PF_SPLIT;i++){
  NSUInteger bytes=sizes[i];
  if(work!=NULL)bytes=MAX(bytes,[work->b[i] length]);
  if(bytes>GLLM_PREFILL_TOTAL_BYTES-total)return false;total+=bytes;
 }
 if(work==NULL){work=calloc(1,sizeof(GLLMPrefill));if(work==NULL)return false;d->prefill=work;}
 // Optional partials must never force an otherwise supported chunk to fall back.
 if([work->b[PF_SPLIT] length]>GLLM_PREFILL_TOTAL_BYTES-total){
  [work->b[PF_SPLIT] release];work->b[PF_SPLIT]=nil;
 }
 for(int i=0;i<PF_SPLIT;i++){
  NSUInteger bytes=sizes[i];
  if([work->b[i] length]>=bytes)continue;
  [work->b[i] release];work->b[i]=nil;
  work->b[i]=[gllm_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if(work->b[i]==nil)return false;
 }
 if(split){
  NSUInteger bytes=GLLM_MATRIX_SPLIT_PARTS*p*d->dim*sizeof(float);
  if(bytes<=GLLM_PREFILL_TOTAL_BYTES-total && [work->b[PF_SPLIT] length]<bytes){
   [work->b[PF_SPLIT] release];
   work->b[PF_SPLIT]=[gllm_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  }
 }
 return true;
}
static NSUInteger gllm_prefill_bytes(void* ptr) {
 GLLMDecoder* d=ptr;if(d==NULL || d->prefill==NULL)return 0;
 GLLMPrefill* p=d->prefill;NSUInteger bytes=0;
 for(int i=0;i<PF_BUFFERS;i++)bytes+=[p->b[i] length];
 return bytes;
}
// Preserve the separate addition's float32 residual and dec_norm's strided
// accumulation/SIMD reduction order while eliminating one dispatch per norm.
// Each thread owns its residual elements throughout the reduction barrier.
static void gllm_prefill_add_norm(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,id<MTLBuffer> x,id<MTLBuffer> update,id<MTLBuffer> w,id<MTLBuffer> out,int n,int groups,float eps,bool split,NSUInteger x_offset) {
 [e setComputePipelineState:gllm_prefill_pipes[d->halfKV][4]];[e setBuffer:x offset:x_offset atIndex:0];[e setBuffer:update offset:0 atIndex:1];
 [e setBuffer:w offset:0 atIndex:2];[e setBuffer:out offset:0 atIndex:3];
 GLLMPrefillNorm p={(uint32_t)n,eps,(uint32_t)n*groups,split?GLLM_MATRIX_SPLIT_PARTS:1};
 [e setBytes:&p length:sizeof(p) atIndex:4];
 [e dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}
// One threadgroup per head keeps the normalized row local until rotation.
static void gllm_prefill_rope_kv(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,GLLMDecodeLayer* l,GLLMPrefill* p,int layer,int batch,bool interleaved,bool kv_only) {
 NSUInteger offset=(NSUInteger)layer*batch*d->kvheads*128*(d->halfKV?sizeof(uint16_t):sizeof(float));
 uint32_t flags=(l->qNorm!=nil?1u:0u)|(l->kNorm!=nil?2u:0u)|(kv_only?4u:0u)|(l->noRoPE?8u:0u);
 GLLMPrefillRope rp={(uint32_t)d->heads,(uint32_t)d->kvheads,(uint32_t)interleaved,flags,d->eps};
 [e setComputePipelineState:gllm_prefill_pipes[d->halfKV][0]];
 [e setBuffer:p->b[PF_Q] offset:0 atIndex:0];[e setBuffer:p->b[PF_K] offset:0 atIndex:1];
 [e setBuffer:p->b[PF_V] offset:0 atIndex:2];[e setBuffer:p->b[PF_QR] offset:0 atIndex:3];
 [e setBuffer:p->b[PF_PENDING_K] offset:offset atIndex:4];[e setBuffer:p->b[PF_PENDING_V] offset:offset atIndex:5];
 [e setBuffer:p->b[PF_SN] offset:0 atIndex:6];[e setBuffer:p->b[PF_CS] offset:0 atIndex:7];
 [e setBuffer:p->b[PF_TEMP] offset:0 atIndex:8];
 [e setBuffer:l->qNorm ?: p->b[PF_Q] offset:0 atIndex:9];[e setBuffer:l->kNorm ?: p->b[PF_K] offset:0 atIndex:10];
 [e setBytes:&rp length:sizeof(rp) atIndex:11];
 [e dispatchThreadgroups:MTLSizeMake((kv_only?0:d->heads)+2*d->kvheads,batch,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
static void gllm_prefill_attention(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,GLLMDecodeLayer* l,GLLMPrefill* p,id<MTLBuffer> q,int layer,int batch,int start_pos,bool tiled,bool concurrent,bool last_only) {
 uint32_t last=(uint32_t)(start_pos+batch-1),window=(uint32_t)MAX(l->window,0);
 uint32_t span=window>0 && last>window?window+1:last+1,chunks=(span+31)/32;
 NSUInteger one=(NSUInteger)d->heads*chunks*130*sizeof(float),capacity=[p->b[PF_PARTIAL] length]/one;
 NSUInteger offset=(NSUInteger)layer*batch*d->kvheads*128*(d->halfKV?sizeof(uint16_t):sizeof(float));
 bool parts=tiled && capacity>0;
 int tile=parts?MIN((NSUInteger)batch,capacity):batch;
 uint32_t out_base=last_only?(uint32_t)(batch-1):0;
 for(int first=(int)out_base;first<batch;first+=tile){
  int n=MIN(tile,batch-first);
  GLLMPrefillAttention ap={(uint32_t)d->heads,(uint32_t)d->kvheads,(uint32_t)d->kvheads*128,(uint32_t)start_pos,window,chunks,(uint32_t)first,out_base,d->scale};
  [e setComputePipelineState:gllm_prefill_pipes[d->halfKV][parts?2:1]];
  [e setBuffer:q offset:0 atIndex:0];[e setBuffer:l->k offset:0 atIndex:1];[e setBuffer:l->v offset:0 atIndex:2];
  [e setBuffer:p->b[PF_PENDING_K] offset:offset atIndex:3];[e setBuffer:p->b[PF_PENDING_V] offset:offset atIndex:4];
  [e setBuffer:p->b[parts?PF_PARTIAL:PF_ATTN] offset:0 atIndex:5];[e setBytes:&ap length:sizeof(ap) atIndex:6];
  [e dispatchThreadgroups:MTLSizeMake(n,d->heads,parts?chunks:1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
  if(parts){
   gllm_decode_barrier(e,concurrent);
   [e setComputePipelineState:gllm_prefill_pipes[d->halfKV][3]];[e setBuffer:p->b[PF_PARTIAL] offset:0 atIndex:0];[e setBuffer:p->b[PF_ATTN] offset:0 atIndex:1];[e setBytes:&ap length:sizeof(ap) atIndex:2];
   [e dispatchThreadgroups:MTLSizeMake(n,d->heads,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
   // The next tile will overwrite the partials consumed here.
   if(first+n<batch)gllm_decode_barrier(e,concurrent);
  }
 }
}
typedef struct { int single_schedule; bool short_matrix; GLLMDecProjection mode; } GLLMPrefillProjection;

// Projection outputs are decoder scratch and are published only after the
// caller checks cancellation and command completion.
static void gllm_prefill_quantized(id<MTLComputeCommandEncoder> e,GLLMMetalWeight* w,uint32_t quant,id<MTLBuffer> x,id<MTLBuffer> out,int batch,GLLMPrefillProjection projection) {
 if(batch==1 && projection.single_schedule>=0){
  gllm_decode_quantized_with_schedule(e,w,quant,x,out,projection.single_schedule);
  return;
 }
 if(projection.short_matrix && batch>=5 && batch<=16 && w->cols%32==0){
  id<MTLComputePipelineState> pipe=gllm_metal_matrix_pipeline_variant(quant,MATRIX_SHORT);
  if(pipe!=nil){
   gllm_metal_dispatch_matrix(e,w,x,out,pipe,0,batch,false,1);
   return;
  }
 }
 if(quant==GLLMDecodeQ41){
  if(!gllm_metal_encode_matrix(e,w,x,out,batch,quant))gllm_metal_encode_packed(e,w,x,out,batch);
  return;
 }
 // Split a short block into tiles of up to eight rows so each packed
 // weight load serves multiple prompt tokens, even for a partial tile.
 if(batch>=2 && batch<16){
  const char* setting=getenv("GOPHERLLM_METAL_VERIFY_VECTOR");
  if((setting==NULL || strcmp(setting,"0")!=0) && gllm_metal_encode_verify_rows(e,w,x,out,batch,quant))return;
 }
 gllm_metal_encode_quantized_to(e,w,quant,x,out,batch,4);
}
static void gllm_prefill_project(id<MTLComputeCommandEncoder> e,GLLMDecodeLayer* l,int m,id<MTLBuffer> in,id<MTLBuffer> z,id<MTLBuffer> out,int batch,GLLMPrefillProjection projection) {
 if(l->littleBit[m]!=NULL)gllm_encode_littlebit_matvec(e,l->littleBit[m],in,z,out,batch,false);
 else if(projection.mode==GLLMDecMinistral)gllm_decode_matvec(e,l,m,in,out,projection.single_schedule,true,projection.mode);
 else gllm_prefill_quantized(e,l->w[m],l->quant[m],in,out,batch,projection);
}
static bool gllm_prefill_batch(void* ptr,const float* input,const float* sn,const float* cs,const float* temperature,int start_pos,int batch,bool interleaved,bool tiled,const uint32_t* recent,const uint32_t* counts,float penalty,GLLMPrefillOutput output_mode) {
 @autoreleasepool {
 GLLMDecoder* d=ptr;
 if(d==NULL || batch<1 || batch>256 || start_pos<0 || start_pos>d->maxlen-batch || input==NULL || sn==NULL || cs==NULL || temperature==NULL)return false;
 bool verify=counts!=NULL;
 bool littleBit=d->littleBitZ!=nil;
 const char* single=getenv("GOPHERLLM_METAL_PREFILL_SINGLE_VECTOR");
 // A one-token generation block can reuse the decode projections while
 // retaining this graph's staged KV publication and cancellation checks.
 int single_schedule=batch==1 && output_mode!=GLLM_PREFILL_ALL_ROWS &&
  (single==NULL || strcmp(single,"0")!=0) ? gllm_decode_schedule() : -1;
 const char* matrix=getenv("GOPHERLLM_METAL_MATRIX");
 bool matrix_enabled=matrix==NULL || strcmp(matrix,"0")!=0;
 bool affine=d->layer[0].quant[0]==GLLMDecodeQ41;
 int short_min=affine?6:8;
 // The packed vector path wins on smaller batches. The crossover depends
 // on projection width. The earlier thresholds were validated with FP32 KV;
 // a Ministral FP16 run exceeded the short-prefill parity tolerance.
 if(!verify && !d->halfKV && d->heads==32 && d->kvheads==8 && d->layer[0].quant[0]==4){
  if(!interleaved && d->dim==4096 && d->hidden==12288)short_min=5;
  if(interleaved){
   if(d->dim==3072 && d->hidden==9216 && d->layers==26)short_min=7;
   if(d->dim==5120 && d->hidden==16384 && d->layers==40)short_min=5;
  }
 }
 bool short_matrix=false;
 if(batch>=short_min && batch<=16 && output_mode!=GLLM_PREFILL_ALL_ROWS && matrix_enabled){
  const char* short_setting=getenv("GOPHERLLM_METAL_SHORT_PREFILL_MATRIX");
  const char* reuse=getenv("GOPHERLLM_NO_METAL_MATRIX_BLOCK_REUSE");
  short_matrix=(short_setting==NULL || strcmp(short_setting,"0")!=0) && (reuse==NULL || strcmp(reuse,"1")!=0);
 }
 GLLMPrefillProjection projection={single_schedule,short_matrix,GLLMDecDefault};
 // A cached prompt can leave a single token. Use the same packed
 // projections as decode while retaining prefill's staged KV writes.
 if(single_schedule>=0 && !verify && gllm_ministral_kernel_shape(d) &&
    gllm_decode_projection(d,single_schedule,gllm_decode_split_sum())==GLLMDecMinistral)
  projection.mode=GLLMDecMinistral;
 // Q4_1 benefits from concurrent projections at the six-token crossover.
 // Keep 5–7 token Q4_K batches serial.
 bool overlap_short=output_mode!=GLLM_PREFILL_ALL_ROWS && d->heads==32 && d->kvheads==8 &&
  matrix_enabled && ((short_matrix && (affine || batch>=8)) || batch>=16);
 const char* setting=getenv("GOPHERLLM_METAL_CONCURRENT_PREFILL");
 bool concurrent=batch>=32 || overlap_short;
 if(setting!=NULL && strcmp(setting,"0")==0)concurrent=false;
 if(setting!=NULL && strcmp(setting,"1")==0)concurrent=true;
 // LittleBit shares latent scratch, and verification uses its serial graph.
 concurrent=concurrent && !verify && !littleBit;
 const char* no_split=getenv("GOPHERLLM_NO_METAL_SPLIT_K");
 bool split=!verify && !littleBit && d->layer[0].attentionGate==NULL && gllm_metal_matrix_split_shape(d->dim,d->hidden,batch) &&
  matrix_enabled && (no_split==NULL || strcmp(no_split,"1")!=0);
 if(split){
  split=false;
  for(int i=0;i<d->layers;i++)if(gllm_metal_matrix_split_supported(d->layer[i].quant[6])){split=true;break;}
 }
 if(verify && (littleBit || d->outputQuant==16 || batch>8 || d->outputWeight==NULL || recent==NULL || !isfinite(penalty) || penalty<=0))return false;
 if(verify)for(int i=0;i<batch;i++)if(counts[i]>GLLM_REPEAT_WINDOW)return false;
 if(!gllm_prefill_init(d->halfKV) || !gllm_prefill_buffers(d,batch,start_pos,tiled,verify,split))return false;
 GLLMPrefill* p=d->prefill;
 for(int layer=0;layer<d->layers;layer++)for(int i=0;i<7;i++){
  GLLMDecodeLayer* l=&d->layer[layer];
  if(littleBit?l->littleBit[i]==NULL:l->w[i]==NULL)return false;
 }
 memcpy([p->b[PF_X] contents],input,(NSUInteger)batch*d->dim*sizeof(float));
 memcpy([p->b[PF_SN] contents],sn,(NSUInteger)batch*64*sizeof(float));
 memcpy([p->b[PF_CS] contents],cs,(NSUInteger)batch*64*sizeof(float));
 memcpy([p->b[PF_TEMP] contents],temperature,(NSUInteger)batch*sizeof(float));
 if(verify)memcpy([p->b[PF_RECENT] contents],recent,(NSUInteger)batch*GLLM_REPEAT_WINDOW*sizeof(uint32_t));
 id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
 id<MTLComputeCommandEncoder> e=[cb computeCommandEncoderWithDispatchType:concurrent?MTLDispatchTypeConcurrent:MTLDispatchTypeSerial];
 if(cb==nil || e==nil)return false;
 gllm_decode_norm(e,p->b[PF_X],d->layer[0].norm,p->b[PF_XN],d->dim,batch,d->eps);
 gllm_decode_barrier(e,concurrent);
 for(int layer=0;layer<d->layers;layer++){
  GLLMDecodeLayer* l=&d->layer[layer];
  // The final layer still publishes K/V for every token. Only the
  // requested hidden rows need attention and feed-forward outputs.
  bool final=layer+1==d->layers;
  bool kv_only=final && output_mode==GLLM_PREFILL_KV_ONLY;
  bool last_only=final && output_mode==GLLM_PREFILL_LAST_ROW;
  if(l->attentionGate!=NULL && !kv_only)
   gllm_prefill_quantized(e,l->attentionGate,l->gateQuant,p->b[PF_XN],p->b[PF_GATE],batch,projection);
  if(!kv_only)gllm_prefill_project(e,l,0,p->b[PF_XN],p->b[PF_LBZ],p->b[PF_Q],batch,projection);
  gllm_prefill_project(e,l,1,p->b[PF_XN],p->b[PF_LBZ],p->b[PF_K],batch,projection);
  gllm_prefill_project(e,l,2,p->b[PF_XN],p->b[PF_LBZ],p->b[PF_V],batch,projection);
  gllm_decode_barrier(e,concurrent);
  gllm_prefill_rope_kv(e,d,l,p,layer,batch,interleaved,kv_only);
  if(kv_only)break;
  gllm_decode_barrier(e,concurrent);
  gllm_prefill_attention(e,d,l,p,p->b[PF_QR],layer,batch,start_pos,tiled,concurrent,last_only);
  int rows=last_only?1:batch;
  NSUInteger x_offset=last_only?(NSUInteger)(batch-1)*d->dim*sizeof(float):0;
  gllm_decode_barrier(e,concurrent);
  if(l->attentionGate!=NULL) {
   NSUInteger offset=last_only?(NSUInteger)(batch-1)*d->heads*128*sizeof(float):0;
   gllm_decode_attention_gate(e,p->b[PF_ATTN],p->b[PF_GATE],offset,d->heads,rows);
   gllm_decode_barrier(e,concurrent);
  }
  gllm_prefill_project(e,l,3,p->b[PF_ATTN],p->b[PF_LBZ],p->b[PF_PROJ],rows,projection);
  gllm_decode_barrier(e,concurrent);
  id<MTLBuffer> update=p->b[PF_PROJ];
  if(l->postAttention!=nil)
   gllm_decode_post_add_norm(e,d,p->b[PF_X],x_offset,update,l->postAttention,l->ffnNorm,p->b[PF_XN],rows);
  else gllm_prefill_add_norm(e,d,p->b[PF_X],update,l->ffnNorm,p->b[PF_XN],d->dim,rows,d->eps,false,x_offset);
  gllm_decode_barrier(e,concurrent);
  if(littleBit){
   gllm_encode_littlebit_gate_up(e,l->littleBit[4],l->littleBit[5],p->b[PF_XN],p->b[PF_LBZ],(NSUInteger)rows*d->littleBitStride,p->b[PF_HID],rows,false);
  }else if(rows!=1 || !gllm_decode_gate_up(e,l,p->b[PF_XN],p->b[PF_HID],single_schedule,true,projection.mode)){
   gllm_prefill_quantized(e,l->w[4],l->quant[4],p->b[PF_XN],p->b[PF_GATE],rows,projection);
   gllm_prefill_quantized(e,l->w[5],l->quant[5],p->b[PF_XN],p->b[PF_UP],rows,projection);
   gllm_decode_barrier(e,concurrent);
   gllm_metal_encode_silu(e,p->b[PF_GATE],p->b[PF_UP],p->b[PF_HID],(uint32_t)rows*l->w[4]->rows);
  }
  gllm_decode_barrier(e,concurrent);
  bool split_down=split && gllm_metal_encode_matrix_split(e,l->w[6],p->b[PF_HID],p->b[PF_SPLIT],rows,l->quant[6]);
  if(!split_down)
   gllm_prefill_project(e,l,6,p->b[PF_HID],p->b[PF_LBZ],p->b[PF_PROJ],rows,projection);
  gllm_decode_barrier(e,concurrent);
  id<MTLBuffer> nextNorm=layer+1<d->layers?d->layer[layer+1].norm:d->outputNorm;
  // Merge split down outputs during the normal residual and RMSNorm dispatch.
  update=p->b[split_down?PF_SPLIT:PF_PROJ];
  if(l->moe!=NULL && !gllm_decode_experts(e,d,l,p->b[PF_XN],update,rows)) {
   [e endEncoding];return false;
  }
  if(l->postFFN!=nil)
   gllm_decode_post_add_norm(e,d,p->b[PF_X],x_offset,update,l->postFFN,nextNorm,p->b[PF_XN],rows);
  else gllm_prefill_add_norm(e,d,p->b[PF_X],update,nextNorm,p->b[PF_XN],d->dim,rows,d->eps,split_down,x_offset);
  if(layer+1<d->layers)gllm_decode_barrier(e,concurrent);
 }
 if(verify){
  gllm_prefill_quantized(e,d->outputWeight,d->outputQuant,p->b[PF_XN],p->b[PF_LOGITS],batch,projection);
  for(int i=0;i<batch;i++)gllm_metal_encode_argmax_recent_to(e,d->outputWeight,
   p->b[PF_LOGITS],(NSUInteger)i*d->outputWeight->rows*sizeof(float),p->b[PF_ARGMAX],(NSUInteger)i*sizeof(GLLMArgmaxResult),
   p->b[PF_RECENT],(NSUInteger)i*GLLM_REPEAT_WINDOW*sizeof(uint32_t),counts[i],penalty);
 }
 [e endEncoding];[cb commit];[cb waitUntilCompleted];
 if([cb status]!=MTLCommandBufferStatusCompleted){gllm_set_error(@"whole prefill command failed",[cb error]);return false;}
 if(verify){
  const GLLMArgmaxResult* r=[p->b[PF_ARGMAX] contents];
  for(int i=0;i<batch;i++)if(r[i].index>=(uint32_t)d->outputWeight->rows || !isfinite(r[i].value))return false;
 }
 return true;
 }
}
static void gllm_prefill_publish_cache(void* ptr,int layer,int start_pos,int batch,void* k,void* v) {
 GLLMDecoder* d=ptr;GLLMPrefill* p=d->prefill;GLLMDecodeLayer* l=&d->layer[layer];
 NSUInteger stride=(NSUInteger)d->kvheads*128*(d->halfKV?sizeof(uint16_t):sizeof(float)),bytes=(NSUInteger)batch*stride,offset=(NSUInteger)layer*bytes,dst=(NSUInteger)start_pos*stride;
 if(k!=NULL && v!=NULL){
  memcpy((char*)k+dst,(char*)[p->b[PF_PENDING_K] contents]+offset,bytes);
  memcpy((char*)v+dst,(char*)[p->b[PF_PENDING_V] contents]+offset,bytes);
 }
 if(!l->sharedKV){
  memcpy((char*)[l->k contents]+dst,(char*)[p->b[PF_PENDING_K] contents]+offset,bytes);
  memcpy((char*)[l->v contents]+dst,(char*)[p->b[PF_PENDING_V] contents]+offset,bytes);
 }
}
static void gllm_prefill_finish_private_prefix(void* ptr,int batch,bool publish) {
 GLLMDecoder* d=ptr;
 if(publish)for(int layer=0;layer<d->layers;layer++)gllm_prefill_publish_cache(d,layer,0,batch,NULL,NULL);
 gllm_prefill_release(d->prefill);
 d->prefill=NULL;
}
static void gllm_prefill_publish_output(void* ptr,int batch,float* residual,float* output,GLLMPrefillOutput mode) {
 GLLMDecoder* d=ptr;GLLMPrefill* p=d->prefill;NSUInteger bytes=(NSUInteger)batch*d->dim*sizeof(float);
 NSUInteger offset=0;
 if(mode==GLLM_PREFILL_LAST_ROW){bytes=(NSUInteger)d->dim*sizeof(float);offset=(NSUInteger)(batch-1)*bytes;}
 memcpy((char*)residual+offset,(char*)[p->b[PF_X] contents]+offset,bytes);
 memcpy((char*)output+offset,[p->b[PF_XN] contents],bytes);
}
static void gllm_prefill_publish_tokens(void* ptr,int batch,uint32_t* tokens) {
 GLLMPrefill* p=((GLLMDecoder*)ptr)->prefill;const GLLMArgmaxResult* r=[p->b[PF_ARGMAX] contents];
 for(int i=0;i<batch;i++)tokens[i]=r[i].index;
}
