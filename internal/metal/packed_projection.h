// Each SIMD group owns one output row and shares its unpacked weights across
// up to four prompt activations. The block format is fixed at compile time.
static const char* gllm_packed_source =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"constant uint tokens [[function_constant(0)]];\n"
"constant bool q2 [[function_constant(1)]];\n"
"constant bool affine8 [[function_constant(2)]];\n"
"struct Params { uint rows, cols, row_bytes, batch; };\n"
"inline float coefficient(const device uchar* p) {\n"
" return float(as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8))));\n"
"}\n"
"kernel void gllm_packed_project(const device uchar* data [[buffer(0)]],\n"
" const device float* x [[buffer(1)]], device float* out [[buffer(2)]],\n"
" constant Params& p [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],\n"
" uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group.x*4+sg, token=group.y*tokens;\n"
" if(row>=p.rows)return;\n"
" uint cols_per_block=q2?64:32, block_bytes=q2?18:(affine8?40:20);\n"
" uint lanes_per_block=cols_per_block/8, sub=lane%lanes_per_block;\n"
" float4 sum=0;\n"
" const device uchar* weights=data+ulong(row)*p.row_bytes;\n"
" for(uint b=lane/lanes_per_block;b<p.cols/cols_per_block;b+=32/lanes_per_block) {\n"
"  const device uchar* block=weights+b*block_bytes;\n"
"  float d=coefficient(block);\n"
"  float4 lo,hi;\n"
"  if(affine8){\n"
"   float2 dm=*((const device packed_float2*)block);\n"
"   lo=dm.x*float4(*((const device packed_uchar4*)(block+8+sub*4)))+dm.y;\n"
"   hi=dm.x*float4(*((const device packed_uchar4*)(block+24+sub*4)))+dm.y;\n"
"  }else if(q2){\n"
"   uchar4 shifts=uchar4(0,2,4,6);\n"
"   lo=d*(float4((uchar4(block[2+sub*2])>>shifts)&uchar4(3))-1.0f);\n"
"   hi=d*(float4((uchar4(block[3+sub*2])>>shifts)&uchar4(3))-1.0f);\n"
"  }else{\n"
"   float m=coefficient(block+2);\n"
"   uchar4 q=*((const device packed_uchar4*)(block+4+sub*4));\n"
"   lo=d*float4(q&uchar4(15))+m;hi=d*float4(q>>uchar4(4))+m;\n"
"  }\n"
"  uint col=b*cols_per_block+sub*(q2?8:4);\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint t=0;t<tokens;t++)if(token+t<p.batch) {\n"
"   const device float4* in=(const device float4*)(x+ulong(token+t)*p.cols+col);\n"
"   sum[t]+=dot(lo,in[0]);\n"
"   sum[t]+=dot(hi,in[q2?1:4]);\n"
"  }\n"
" }\n"
" #pragma clang loop unroll(full)\n"
" for(uint t=0;t<tokens;t++) {\n"
"  float value=simd_sum(sum[t]);\n"
"  if(lane==0 && token+t<p.batch)out[ulong(token+t)*p.rows+row]=value;\n"
" }\n"
"}\n";

// Each row holds the scalar and batched pipeline of one block format.
static id<MTLComputePipelineState> gllm_packed_pipes[3][2]={{nil}};

static bool gllm_metal_init_packed(uint32_t bits) {
 if(bits!=2 && bits!=4 && bits!=8)return false;
 bool q2=bits==2, affine8=bits==8;
 uint32_t index=bits/4;
 if(!gllm_metal_init())return false;
 @synchronized(gllm_queue) {
  static bool attempted[3]={false};
  id<MTLComputePipelineState>* pipes=gllm_packed_pipes[index];
  if(attempted[index])return pipes[0]!=nil && pipes[1]!=nil;
  attempted[index]=true;
  NSError* error=nil;
  id<MTLLibrary> lib=[gllm_device newLibraryWithSource:[NSString stringWithUTF8String:gllm_packed_source] options:nil error:&error];
  if(lib==nil){gllm_set_error(@"failed to compile packed projection",error);return false;}
  bool ok=true;
  for(int i=0;i<2;i++){
   uint32_t tokens=i==0?1:4;
   MTLFunctionConstantValues* values=[MTLFunctionConstantValues new];
   [values setConstantValue:&tokens type:MTLDataTypeUInt atIndex:0];
   [values setConstantValue:&q2 type:MTLDataTypeBool atIndex:1];
   [values setConstantValue:&affine8 type:MTLDataTypeBool atIndex:2];
   id<MTLFunction> fn=[lib newFunctionWithName:@"gllm_packed_project" constantValues:values error:&error];
   id<MTLComputePipelineState> pipe=fn!=nil?[gllm_device newComputePipelineStateWithFunction:fn error:&error]:nil;
   [values release];[fn release];
   if([pipe threadExecutionWidth]==32 && [pipe maxTotalThreadsPerThreadgroup]>=128)pipes[i]=pipe;
   else {[pipe release];ok=false;}
  }
  [lib release];
  if(!ok){
   for(int i=0;i<2;i++){[pipes[i] release];pipes[i]=nil;}
   gllm_set_error(@"packed projection pipelines unavailable",error);
  }
  return ok;
 }
 return false;
}

static void* gllm_metal_new_packed(const void* data,long len,int rows,int cols,bool borrow,uint32_t bits) {
 bool q2=bits==2, affine8=bits==8;
 @autoreleasepool {
  int cols_per_block=q2?64:32, block_bytes=q2?18:(affine8?40:20);
  if(data==NULL || len<=0 || rows<=0 || cols<=0 || cols%cols_per_block!=0 || !gllm_metal_init_packed(bits))return NULL;
  GLLMMetalWeight* w=calloc(1,sizeof(GLLMMetalWeight));
  if(w==NULL)return NULL;
  w->rows=rows;w->cols=cols;w->row_bytes=cols/cols_per_block*block_bytes;
  w->packed_bits=bits;
  w->weights=gllm_metal_new_weight_buffer(data,len,borrow,&w->weight_offset);
  if(w->weights==nil){free(w);return NULL;}
  return w;
 }
}

static bool gllm_metal_packed_weight(GLLMMetalWeight* w) {
 return w!=NULL && w->weights!=nil && w->rows>0 && w->cols>0 && (w->packed_bits==2 || w->packed_bits==4 || w->packed_bits==8);
}

static void gllm_metal_encode_packed(id<MTLComputeCommandEncoder> e,GLLMMetalWeight* w,id<MTLBuffer> x,id<MTLBuffer> out,int batch) {
 int tokens=batch==1?1:4;
 [e setComputePipelineState:gllm_packed_pipes[w->packed_bits/4][batch>1]];
 [e setBuffer:w->weights offset:w->weight_offset atIndex:0];
 [e setBuffer:x offset:0 atIndex:1];[e setBuffer:out offset:0 atIndex:2];
 uint32_t p[4]={w->rows,w->cols,w->row_bytes,batch};
 [e setBytes:p length:sizeof(p) atIndex:3];
 [e dispatchThreadgroups:MTLSizeMake(((NSUInteger)w->rows+3)/4,(batch+tokens-1)/tokens,1)
  threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static bool gllm_metal_run_packed(void* handle,const float* x,float* out,int batch,
 const uint32_t* recent,uint32_t recent_count,float penalty,uint32_t* token) {
 @autoreleasepool {
  GLLMMetalWeight* w=handle;
  if(!gllm_metal_packed_weight(w) || x==NULL || batch<=0 || batch>GLLM_BATCH_FFN_MAX_TOKENS ||
     (out==NULL && token==NULL) || !gllm_metal_init_packed(w->packed_bits))return false;
  if(token!=NULL && (batch!=1 || recent_count>GLLM_REPEAT_WINDOW || (recent_count!=0 && recent==NULL) ||
     !isfinite(penalty) || penalty<=0 || !gllm_metal_init_q6k()))return false;
  @synchronized(gllm_queue) {
   GLLMMetalBatchWorkspace* b=&gllm_batch_workspace;
   NSUInteger x_len=(NSUInteger)batch*w->cols*sizeof(float), out_len=(NSUInteger)batch*w->rows*sizeof(float);
   if(token!=NULL){
    if(!gllm_metal_ensure_batch_argmax_buffers(w,batch))return false;
    if(recent_count!=0)memcpy([b->recent contents],recent,recent_count*sizeof(uint32_t));
   }else if(!gllm_metal_ensure_batch_buffer(&b->x,x_len) || !gllm_metal_ensure_batch_buffer(&b->out,out_len))return false;
   memcpy([b->x contents],x,x_len);
   id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
   id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
   if(e==nil)return false;
   gllm_metal_encode_packed(e,w,b->x,b->out,batch);
   if(token!=NULL)gllm_metal_encode_argmax_recent_to(e,w,b->out,0,b->argmax,0,b->recent,0,recent_count,penalty);
   [e endEncoding];[cb commit];[cb waitUntilCompleted];
   if([cb status]!=MTLCommandBufferStatusCompleted){gllm_set_error(@"packed projection failed",[cb error]);return false;}
   if(token!=NULL){
    GLLMArgmaxResult result;memcpy(&result,[b->argmax contents],sizeof(result));
    if(result.index>=(uint32_t)w->rows || !isfinite(result.value))return false;
    *token=result.index;
   }else memcpy(out,[b->out contents],out_len);
   return true;
  }
 }
 return false;
}

static bool gllm_metal_run_packed_group(void* a,void* b,void* c,const float* x,float* a_out,float* b_out,float* c_out,int batch) {
 @autoreleasepool {
  GLLMMetalWeight* weight[3]={a,b,c};
  float* out[3]={a_out,b_out,c_out};
  int count=c==NULL?2:3;
  if(x==NULL || batch<=0 || batch>GLLM_BATCH_FFN_MAX_TOKENS)return false;
  for(int i=0;i<count;i++){
   GLLMMetalWeight* w=weight[i];
   if(!gllm_metal_packed_weight(w) || w->cols!=weight[0]->cols || out[i]==NULL ||
      !gllm_metal_init_packed(w->packed_bits))return false;
  }
  @synchronized(gllm_queue) {
   GLLMMetalBatchWorkspace* ws=&gllm_batch_workspace;
   id<MTLBuffer>* projection[3]={&ws->q,&ws->k,&ws->v};
   NSUInteger x_len=(NSUInteger)batch*weight[0]->cols*sizeof(float);
   NSUInteger out_len[3];
   if(!gllm_metal_ensure_batch_buffer(&ws->x,x_len))return false;
   for(int i=0;i<count;i++){
    out_len[i]=(NSUInteger)batch*weight[i]->rows*sizeof(float);
    if(!gllm_metal_ensure_batch_buffer(projection[i],out_len[i]))return false;
   }
   memcpy([ws->x contents],x,x_len);
   id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
   // The projections read the same input and write disjoint buffers.
   id<MTLComputeCommandEncoder> e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
   if(e==nil)return false;
   for(int i=0;i<count;i++)gllm_metal_encode_packed(e,weight[i],ws->x,*projection[i],batch);
   [e endEncoding];[cb commit];[cb waitUntilCompleted];
   if([cb status]!=MTLCommandBufferStatusCompleted){gllm_set_error(@"packed projection group failed",[cb error]);return false;}
   for(int i=0;i<count;i++)memcpy(out[i],[*projection[i] contents],out_len[i]);
   return true;
  }
 }
 return false;
}

static bool gllm_metal_packed_swiglu(void* gate_handle,void* up_handle,void* down_handle,
 void* input_signs,void* hidden_signs,const float* x,float* out,int batch) {
 @autoreleasepool {
  GLLMMetalWeight* gate=gate_handle;GLLMMetalWeight* up=up_handle;GLLMMetalWeight* down=down_handle;
  GLLMHadamardSigns* input=input_signs;GLLMHadamardSigns* hidden=hidden_signs;
  bool rotate=input!=NULL;
  uint32_t bits=rotate?2:(gate && gate->packed_bits==8?8:4);
  if(!gllm_metal_packed_weight(gate) || !gllm_metal_packed_weight(up) || !gllm_metal_packed_weight(down) ||
     gate->packed_bits!=bits || up->packed_bits!=bits || down->packed_bits!=bits ||
     gate->rows!=up->rows || gate->cols!=up->cols || down->cols!=gate->rows ||
     x==NULL || out==NULL || rotate!=(hidden!=NULL) || !gllm_metal_init_packed(bits) || !gllm_metal_init_q4k())return false;
  if(rotate && (input->width!=(uint32_t)gate->cols || hidden->width!=(uint32_t)gate->rows || !gllm_metal_init_hadamard()))return false;
  @synchronized(gllm_queue) {
   if(!gllm_metal_ensure_batch_ffn_buffers(gate,up,down,batch,true))return false;
   GLLMMetalBatchWorkspace* b=&gllm_batch_workspace;
   memcpy([b->x contents],x,(NSUInteger)batch*gate->cols*sizeof(float));
   id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
   id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
   if(e==nil)return false;
   if(rotate)gllm_metal_encode_hadamard(e,input,b->x,batch);
   gllm_metal_encode_packed(e,gate,b->x,b->gate,batch);
   gllm_metal_encode_packed(e,up,b->x,b->up,batch);
   gllm_metal_encode_silu(e,b->gate,b->up,b->gate,(uint32_t)batch*gate->rows);
   if(rotate)gllm_metal_encode_hadamard(e,hidden,b->gate,batch);
   gllm_metal_encode_packed(e,down,b->gate,b->out,batch);
   [e endEncoding];[cb commit];[cb waitUntilCompleted];
   if([cb status]!=MTLCommandBufferStatusCompleted){gllm_set_error(@"packed FFN failed",[cb error]);return false;}
   memcpy(out,[b->out contents],(NSUInteger)batch*down->rows*sizeof(float));
   return true;
  }
 }
 return false;
}
