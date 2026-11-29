// Quantized matrices use 32 output rows and 32 or 64 tokens per tile, with
// float32 SIMD-group accumulation. The 16-wide reduction step stages weights
// and activations in contiguous 8x8 blocks. A full 64-token tile reuses the
// decoded weights for both groups of 32 and writes the results directly.
static const char* gllm_matrix_source =
"#include <metal_stdlib>\n"
"#include <metal_simdgroup_matrix>\n"
"using namespace metal;\n"
"constant uint quant [[function_constant(0)]];\n"
"constant bool wide [[function_constant(1)]];\n"
"struct Params { uint rows; uint cols; uint row_bytes; uint n_blocks; uint rows_per_group; uint batch; };\n"
"inline float scale16(const device uchar* b) {\n"
" return float(as_type<half>(ushort(ushort(b[0]) | (ushort(b[1])<<8))));\n"
"}\n"
"inline uchar4 bytes4(const device uchar* p) { return *((const device packed_uchar4*)p); }\n"
// Four adjacent columns have the same scale and min. Unaligned packed
// loads let one lane unpack them together without moving weight bytes.
"inline float4 weight4_at(const device uchar* row, uint col) {\n"
" if(quant==8) {\n"
"  const device uchar* b=row+(col/32)*34;\n"
"  return scale16(b)*float4(as_type<char4>(bytes4(b+2+col%32)));\n"
" }\n"
" if(quant==4) {\n"
"  const device uchar* b=row+(col/256)*144;\n"
"  uint c=col%256, j=c/32;\n"
"  const device uchar* sc=b+4;\n"
"  uint s,m;\n"
"  if(j<4) { s=sc[j]&63; m=sc[j+4]&63; }\n"
"  else { s=(sc[j+4]&15)|((sc[j-4]>>6)<<4); m=(sc[j+4]>>4)|((sc[j]>>6)<<4); }\n"
"  uchar4 q=bytes4(b+16+(c/64)*32+c%32);\n"
"  return scale16(b)*float(s)*float4((j&1)?q>>4:q&15)-scale16(b+2)*float(m);\n"
" }\n"
" const device uchar* b=row+(col/256)*210;\n"
" uint c=col%256,h=c/128,part=(c%128)/32,lane=c%32;\n"
" uchar4 lo=bytes4(b+h*64+lane+(part&1)*32),hi=bytes4(b+128+h*32+lane);\n"
" uchar4 q=(part>=2?lo>>4:lo&15)|(((hi>>(part*2))&3)<<4);\n"
" float sc=float(as_type<char>(b[192+h*8+part*2+lane/16]));\n"
" return scale16(b+208)*sc*float4(int4(q)-32);\n"
"}\n"
"kernel void gllm_quant_matrix(const device uchar* weights [[buffer(0)]],\n"
" const device float* x [[buffer(1)]], device float* out [[buffer(2)]],\n"
" constant Params& p [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],\n"
" uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],\n"
" threadgroup float4* tileVectors [[threadgroup(0)]]) {\n"
" threadgroup float* tileA=reinterpret_cast<threadgroup float*>(tileVectors);\n"
" threadgroup float* tileB=tileA+512;\n"
" uint row0=group.x*32,token0=group.y*(wide?64:32);\n"
" uint mr=(sg/2)*16,mc=(sg%2)*(wide?32:16);\n"
" simdgroup_float8x8 c00(0.0f),c01(0.0f),c10(0.0f),c11(0.0f);\n"
" simdgroup_float8x8 c02(0.0f),c03(0.0f),c12(0.0f),c13(0.0f);\n"
" for(uint k0=0;k0<p.cols;k0+=16) {\n"
"  uint localRow=tid/4,colGroup=tid%4;\n"
"  uint r=row0+localRow,col=k0+colGroup*4;\n"
"  uint block=(colGroup/2)*4+localRow/8;\n"
"  uint packed=block*16+(localRow%8)*2+colGroup%2;\n"
// Wide dispatches contain only complete row and token tiles. Their pipeline
// specialization can omit the checks needed for the padded narrow tail.
"  tileVectors[packed]=(wide||r<p.rows)?weight4_at(weights+ulong(r)*p.row_bytes,col):float4(0.0f);\n"
"  uint token=token0+localRow;\n"
"  tileVectors[128+packed]=(wide||token<p.batch)?*((const device float4*)(x+ulong(token)*p.cols+col)):float4(0.0f);\n"
"  if(wide) tileVectors[256+packed]=*((const device float4*)(x+ulong(token+32)*p.cols+col));\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  for(uint k=0;k<16;k+=8) {\n"
"   simdgroup_float8x8 a0,a1,b0,b1;\n"
"   simdgroup_load(a0,tileA+mr*8+k*32,8);\n"
"   simdgroup_load(a1,tileA+(mr+8)*8+k*32,8);\n"
"   uint bIndex=(mc/32)*512+(mc%32)*8+k*32;\n"
"   simdgroup_load(b0,tileB+bIndex,8,ulong2(0),true);\n"
"   simdgroup_load(b1,tileB+bIndex+64,8,ulong2(0),true);\n"
"   simdgroup_multiply_accumulate(c00,a0,b0,c00);\n"
"   simdgroup_multiply_accumulate(c01,a0,b1,c01);\n"
"   simdgroup_multiply_accumulate(c10,a1,b0,c10);\n"
"   simdgroup_multiply_accumulate(c11,a1,b1,c11);\n"
"   if(wide) {\n"
"    simdgroup_load(b0,tileB+bIndex+128,8,ulong2(0),true);\n"
"    simdgroup_load(b1,tileB+bIndex+192,8,ulong2(0),true);\n"
"    simdgroup_multiply_accumulate(c02,a0,b0,c02);\n"
"    simdgroup_multiply_accumulate(c03,a0,b1,c03);\n"
"    simdgroup_multiply_accumulate(c12,a1,b0,c12);\n"
"    simdgroup_multiply_accumulate(c13,a1,b1,c13);\n"
"   }\n"
"  }\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" }\n"
// Wide tiles launch only when every output position is in bounds.
" if(wide) {\n"
"  device float* dst=out+ulong(token0+mc)*p.rows+row0+mr;\n"
"  simdgroup_store(c00,dst,p.rows,ulong2(0),true);\n"
"  simdgroup_store(c01,dst+8*ulong(p.rows),p.rows,ulong2(0),true);\n"
"  simdgroup_store(c02,dst+16*ulong(p.rows),p.rows,ulong2(0),true);\n"
"  simdgroup_store(c03,dst+24*ulong(p.rows),p.rows,ulong2(0),true);\n"
"  simdgroup_store(c10,dst+8,p.rows,ulong2(0),true);\n"
"  simdgroup_store(c11,dst+8*ulong(p.rows)+8,p.rows,ulong2(0),true);\n"
"  simdgroup_store(c12,dst+16*ulong(p.rows)+8,p.rows,ulong2(0),true);\n"
"  simdgroup_store(c13,dst+24*ulong(p.rows)+8,p.rows,ulong2(0),true);\n"
"  return;\n"
" }\n"
// Narrow tiles reuse the input scratch for output with per-element masking.
" simdgroup_store(c00,tileA+mr*32+mc,32);\n"
" simdgroup_store(c01,tileA+mr*32+mc+8,32);\n"
" simdgroup_store(c10,tileA+(mr+8)*32+mc,32);\n"
" simdgroup_store(c11,tileA+(mr+8)*32+mc+8,32);\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" for(uint i=tid;i<1024;i+=128) {\n"
"  uint r=i/32,t=i%32;\n"
"  if(row0+r<p.rows && token0+t<p.batch) out[ulong(token0+t)*p.rows+row0+r]=tileA[i];\n"
" }\n"
"}\n"
;

static id<MTLComputePipelineState> gllm_metal_matrix_pipeline_variant(uint32_t quant, bool wide) {
 static id<MTLComputePipelineState> pipelines[6]={nil};
 static bool attempted[6]={false};
 @synchronized(gllm_queue) {
  int index=(quant==4?0:quant==6?1:2)+(wide?3:0);
  if(!attempted[index]) {
   attempted[index]=true;
   NSError* error=nil;
   id<MTLLibrary> lib=[gllm_device newLibraryWithSource:[NSString stringWithUTF8String:gllm_matrix_source] options:nil error:&error];
   if(lib==nil) { gllm_set_error(@"failed to compile matrix prefill",error); return nil; }
   MTLFunctionConstantValues* values=[[MTLFunctionConstantValues alloc] init];
   [values setConstantValue:&quant type:MTLDataTypeUInt atIndex:0];
   [values setConstantValue:&wide type:MTLDataTypeBool atIndex:1];
   id<MTLFunction> fn=[lib newFunctionWithName:@"gllm_quant_matrix" constantValues:values error:&error];
   id<MTLComputePipelineState> pipe=fn!=nil?[gllm_device newComputePipelineStateWithFunction:fn error:&error]:nil;
   if(pipe!=nil && [pipe threadExecutionWidth]==32 && [pipe maxTotalThreadsPerThreadgroup]>=128) pipelines[index]=pipe;
   else { [pipe release]; gllm_set_error(@"matrix prefill pipeline unavailable",error); }
   [values release]; [fn release]; [lib release];
  }
  return pipelines[index];
 }
 return nil;
}
static id<MTLComputePipelineState> gllm_metal_matrix_pipeline(uint32_t quant) {
 return gllm_metal_matrix_pipeline_variant(quant,false);
}

static void gllm_metal_dispatch_matrix(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w,
 id<MTLBuffer> x, id<MTLBuffer> out, id<MTLComputePipelineState> pipe, int first, int count, bool wide) {
 [enc setComputePipelineState:pipe];
 [enc setThreadgroupMemoryLength:wide?6144:4096 atIndex:0];
 [enc setBuffer:w->weights offset:w->weight_offset atIndex:0];
 [enc setBuffer:x offset:(NSUInteger)first*w->cols*sizeof(float) atIndex:1];
 [enc setBuffer:out offset:(NSUInteger)first*w->rows*sizeof(float) atIndex:2];
 GLLMMetalParams p={(uint32_t)w->rows,(uint32_t)w->cols,(uint32_t)w->row_bytes,0,0,(uint32_t)count};
 [enc setBytes:&p length:sizeof(p) atIndex:3];
 MTLSize groups=MTLSizeMake(((NSUInteger)w->rows+31)/32,wide?count/64:(count+31)/32,1);
 [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static bool gllm_metal_encode_matrix(id<MTLComputeCommandEncoder> enc,GLLMMetalWeight* w,
 id<MTLBuffer> x,id<MTLBuffer> out,int batch,uint32_t quant) {
 if(batch<16 || w->cols%32!=0) return false;
 const char* setting=getenv("GOPHERLLM_METAL_MATRIX");
 if(setting!=NULL && strcmp(setting,"0")==0) return false;
 int full=w->rows%32==0?batch-batch%64:0;
 id<MTLComputePipelineState> wide=full>0?gllm_metal_matrix_pipeline_variant(quant,true):nil;
 if(wide==nil) full=0;
 int tail=batch-full;
 id<MTLComputePipelineState> narrow=tail>0?gllm_metal_matrix_pipeline(quant):nil;
 if(tail>0 && narrow==nil) return false;
 // Both dispatches write disjoint token rows. No intermediate results need
 // to be shared, even when the caller uses a concurrent compute encoder.
 if(full>0) gllm_metal_dispatch_matrix(enc,w,x,out,wide,0,full,true);
 if(tail>0) gllm_metal_dispatch_matrix(enc,w,x,out,narrow,full,tail,false);
 return true;
}
static bool gllm_metal_matrix_available(void) {
 if(!gllm_metal_init()) return false;
 for(int q=4;q<=8;q+=2) {
  if(gllm_metal_matrix_pipeline(q)==nil || gllm_metal_matrix_pipeline_variant(q,true)==nil) return false;
 }
 return true;
}
