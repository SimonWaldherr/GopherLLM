// Quantized matrices use 32 output rows and 16, 32 or 64 tokens per tile,
// with float32 SIMD-group accumulation. The 16-wide reduction step stages
// weights and activations in contiguous 8x8 blocks. A full 64-token tile
// reuses the decoded weights for both groups of 32 and writes results directly.
static const char* gllm_matrix_source =
"#include <metal_stdlib>\n"
"#include <metal_simdgroup_matrix>\n"
"using namespace metal;\n"
"constant uint quant [[function_constant(0)]];\n"
"constant bool wide [[function_constant(1)]];\n"
"constant bool split_k [[function_constant(2)]];\n"
"constant bool reuse_block [[function_constant(3)]];\n"
"constant bool short_tile [[function_constant(4)]];\n"
"struct Params { uint rows; uint cols; uint row_bytes; uint parts; uint rows_per_group; uint batch; };\n"
"inline float scale16(const device uchar* b) {\n"
" return float(as_type<half>(ushort(ushort(b[0]) | (ushort(b[1])<<8))));\n"
"}\n"
"inline uchar4 bytes4(const device uchar* p) { return *((const device packed_uchar4*)p); }\n"
// IQ4_XS stores one signed six-bit multiplier per 32 weights.
"constant char iq4Codebook[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};\n"
"inline float4 iq4_weights(const device uchar* row, uint col) {\n"
" const device uchar* b=row+(col/256)*136;\n"
" uint group=(col/32)%8;\n"
" uint hi=(uint(b[2])|(uint(b[3])<<8))>>(group*2);\n"
" uint lo=b[4+group/2]>>((group&1)*4);\n"
" float scale=scale16(b)*float(int((lo&15)|((hi&3)<<4))-32);\n"
" uchar4 q=bytes4(b+8+group*16+col%16);\n"
" q=(col&16)?q>>4:q&15;\n"
" return scale*float4(iq4Codebook[q.x],iq4Codebook[q.y],iq4Codebook[q.z],iq4Codebook[q.w]);\n"
"}\n"
// Four adjacent columns have the same scale and min. Unaligned packed
// loads let one lane unpack them together without moving weight bytes.
"inline float4 weight4_at(const device uchar* row, uint col) {\n"
" if(quant==23)return iq4_weights(row,col);\n"
" if(quant==41) {\n"
"  const device uchar* b=row+(col/32)*20;\n"
"  uchar4 q=bytes4(b+4+col%16);\n"
"  return scale16(b)*float4((col&16)?q>>4:q&15)+scale16(b+2);\n"
" }\n"
" if(quant==30) {\n"
"  const device packed_ushort4* data=(const device packed_ushort4*)(row+2*col);\n"
"  return as_type<float4>(uint4(ushort4(*data))<<16);\n"
" }\n"
" if(quant==8) {\n"
"  const device uchar* b=row+(col/32)*34;\n"
"  return scale16(b)*float4(as_type<char4>(bytes4(b+2+col%32)));\n"
" }\n"
" if(quant==4 || quant==5) {\n"
"  const device uchar* b=row+(col/256)*(quant==5?176:144);\n"
"  uint c=col%256, j=c/32;\n"
"  const device uchar* sc=b+4;\n"
"  uint s,m;\n"
"  if(j<4) { s=sc[j]&63; m=sc[j+4]&63; }\n"
"  else { s=(sc[j+4]&15)|((sc[j-4]>>6)<<4); m=(sc[j+4]>>4)|((sc[j]>>6)<<4); }\n"
"  uchar4 q=bytes4(b+(quant==5?48:16)+(c/64)*32+c%32);\n"
"  q=(j&1)?q>>4:q&15;\n"
"  if(quant==5) q|=((bytes4(b+16+c%32)>>j)&1)<<4;\n"
"  return scale16(b)*float(s)*float4(q)-scale16(b+2)*float(m);\n"
" }\n"
" const device uchar* b=row+(col/256)*210;\n"
" uint c=col%256,h=c/128,part=(c%128)/32,lane=c%32;\n"
" uchar4 lo=bytes4(b+h*64+lane+(part&1)*32),hi=bytes4(b+128+h*32+lane);\n"
" uchar4 q=(part>=2?lo>>4:lo&15)|(((hi>>(part*2))&3)<<4);\n"
" float sc=float(as_type<char>(b[192+h*8+part*2+lane/16]));\n"
" return scale16(b+208)*sc*float4(int4(q)-32);\n"
"}\n"
// The narrow tile reuses GGUF block metadata across two 16-column steps.
"struct WeightTileInfo {\n"
" const device uchar *low;\n"
" const device uchar *high;\n"
" float scale;\n"
" float minimum;\n"
" float scale2;\n"
" uint shift;\n"
"};\n"
"\n"
"inline WeightTileInfo init_weight_tile(const device uchar* row, uint col, uint part) {\n"
" if(quant==41) {\n"
"  const device uchar* block=row+(col/32)*20;\n"
"  return {block+4+part*4,nullptr,scale16(block),scale16(block+2),0,0};\n"
" }\n"
" if(quant==8) {\n"
"  const device uchar* block=row+(col/32)*34;\n"
"  return {block+2+part*4,nullptr,scale16(block),0,0,0};\n"
" }\n"
" if(quant==4 || quant==5) {\n"
"  const device uchar* block=row+(col/256)*(quant==5?176:144);\n"
"  uint group=(col%256)/32;\n"
"  const device uchar* sc=block+4;\n"
"  uint s=group<4?sc[group]&63:(sc[group+4]&15)|((sc[group-4]>>6)<<4);\n"
"  uint m=group<4?sc[group+4]&63:(sc[group+4]>>4)|((sc[group]>>6)<<4);\n"
"  if(quant==5)return {block+48+((col%256)/64)*32+part*4,block+16+part*4,\n"
"          scale16(block)*float(s),scale16(block+2)*float(m),0,group};\n"
"  return {block+16+((col%256)/64)*32+part*4,nullptr,\n"
"          scale16(block)*float(s),scale16(block+2)*float(m),0,(group&1)*4};\n"
" }\n"
" const device uchar* block=row+(col/256)*210;\n"
" uint c=col%256,h=c/128,group=(c%128)/32;\n"
" float d=scale16(block+208);\n"
" const device uchar* scale=block+192+h*8+group*2;\n"
" return {block+h*64+(group&1)*32+part*4,block+128+h*32+part*4,\n"
"         d*float(as_type<char>(scale[0])),0,d*float(as_type<char>(scale[1])),group*2};\n"
"}\n"
"inline float4 read_weight_half(thread const WeightTileInfo& w,uint phase) {\n"
" if(quant==41) {\n"
"  uchar4 q=bytes4(w.low);\n"
"  return w.scale*float4(phase?q>>4:q&15)+w.minimum;\n"
" }\n"
" uchar4 q=bytes4(w.low+phase*16);\n"
" if(quant==8)return w.scale*float4(as_type<char4>(q));\n"
" if(quant==4)return w.scale*float4((q>>w.shift)&15)-w.minimum;\n"
" uchar4 hi=bytes4(w.high+phase*16);\n"
" if(quant==5)return w.scale*float4(((w.shift&1)?q>>4:q&15)|(((hi>>w.shift)&1)<<4))-w.minimum;\n"
" q=(w.shift>=4?q>>4:q&15)|(((hi>>w.shift)&3)<<4);\n"
" return (phase==0?w.scale:w.scale2)*float4(int4(q)-32);\n"
"}\n"
"kernel void gllm_quant_matrix(const device uchar* weights [[buffer(0)]],\n"
" const device float* x [[buffer(1)]], device float* out [[buffer(2)]],\n"
" constant Params& p [[buffer(3)]], uint3 group [[threadgroup_position_in_grid]],\n"
" uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],\n"
" threadgroup float4* tileVectors [[threadgroup(0)]]) {\n"
" threadgroup float* tileA=reinterpret_cast<threadgroup float*>(tileVectors);\n"
" threadgroup float* tileB=tileA+512;\n"
" uint row0=group.x*32,token0=group.y*(wide?64:32);\n"
// For up to 16 tokens, all four SIMD groups work on distinct output rows.
" uint mr=short_tile?sg*8:(sg/2)*16,mc=short_tile?0:(sg%2)*(wide?32:16);\n"
" simdgroup_float8x8 c00(0.0f),c01(0.0f),c10(0.0f),c11(0.0f);\n"
" simdgroup_float8x8 c02(0.0f),c03(0.0f),c12(0.0f),c13(0.0f);\n"
" uint begin=0,end=p.cols;\n"
" if(split_k) {\n"
"  uint tiles=p.cols/16;\n"
"  begin=16*(group.z*tiles/p.parts);\n"
"  end=16*((group.z+1)*tiles/p.parts);\n"
"  out+=ulong(group.z)*p.rows*p.batch;\n"
" }\n"
" uint localRow=tid/4,colGroup=tid%4;\n"
" uint r=row0+localRow;\n"
" uint block=(colGroup/2)*4+localRow/8;\n"
" uint packed=block*16+(localRow%8)*2+colGroup%2;\n"
" for(uint k0=begin;k0<end;k0+=(reuse_block?32:16)) {\n"
"  float4 first=0.0f,second=0.0f;\n"
"  if(reuse_block && (wide||r<p.rows)) {\n"
"   WeightTileInfo meta=init_weight_tile(weights+ulong(r)*p.row_bytes,k0,colGroup);\n"
"   first=read_weight_half(meta,0);\n"
"   second=read_weight_half(meta,1);\n"
"  }\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint step=0;step<(reuse_block?2:1);step++) {\n"
"   uint col=k0+step*16+colGroup*4;\n"
"   if(reuse_block)tileVectors[packed]=step==0?first:second;\n"
"   else tileVectors[packed]=(wide||r<p.rows)?weight4_at(weights+ulong(r)*p.row_bytes,col):float4(0.0f);\n"
"   uint token=token0+localRow;\n"
"   if(!short_tile || localRow<16)tileVectors[128+packed]=(wide||token<p.batch)?*((const device float4*)(x+ulong(token)*p.cols+col)):float4(0.0f);\n"
"   if(wide) tileVectors[256+packed]=*((const device float4*)(x+ulong(token+32)*p.cols+col));\n"
"   threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"   for(uint k=0;k<16;k+=8) {\n"
"    simdgroup_float8x8 a0,a1,b0,b1;\n"
"    simdgroup_load(a0,tileA+mr*8+k*32,8);\n"
"    if(!short_tile)simdgroup_load(a1,tileA+(mr+8)*8+k*32,8);\n"
"    uint bIndex=(mc/32)*512+(mc%32)*8+k*32;\n"
"    simdgroup_load(b0,tileB+bIndex,8,ulong2(0),true);\n"
"    simdgroup_load(b1,tileB+bIndex+64,8,ulong2(0),true);\n"
"    simdgroup_multiply_accumulate(c00,a0,b0,c00);\n"
"    simdgroup_multiply_accumulate(c01,a0,b1,c01);\n"
"    if(!short_tile){\n"
"     simdgroup_multiply_accumulate(c10,a1,b0,c10);\n"
"     simdgroup_multiply_accumulate(c11,a1,b1,c11);\n"
"    }\n"
"    if(wide) {\n"
"     simdgroup_load(b0,tileB+bIndex+128,8,ulong2(0),true);\n"
"     simdgroup_load(b1,tileB+bIndex+192,8,ulong2(0),true);\n"
"     simdgroup_multiply_accumulate(c02,a0,b0,c02);\n"
"     simdgroup_multiply_accumulate(c03,a0,b1,c03);\n"
"     simdgroup_multiply_accumulate(c12,a1,b0,c12);\n"
"     simdgroup_multiply_accumulate(c13,a1,b1,c13);\n"
"    }\n"
"   }\n"
"   threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  }\n"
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
" uint stride=short_tile?16:32;\n"
" simdgroup_store(c00,tileA+mr*stride+mc,stride);\n"
" simdgroup_store(c01,tileA+mr*stride+mc+8,stride);\n"
" if(!short_tile){\n"
"  simdgroup_store(c10,tileA+(mr+8)*stride+mc,stride);\n"
"  simdgroup_store(c11,tileA+(mr+8)*stride+mc+8,stride);\n"
" }\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" for(uint i=tid;i<32*stride;i+=128) {\n"
"  uint r=i/stride,t=i%stride;\n"
"  if(row0+r<p.rows && token0+t<p.batch) out[ulong(token0+t)*p.rows+row0+r]=tileA[i];\n"
" }\n"
"}\n"
;

typedef enum { MATRIX_NARROW, MATRIX_WIDE, MATRIX_SPLIT, MATRIX_NARROW_REUSE, MATRIX_SHORT, MATRIX_MODES } GLLMMatrixMode;

static id<MTLComputePipelineState> gllm_metal_matrix_pipeline_variant(uint32_t quant, GLLMMatrixMode mode) {
 enum { formats=7 };
 int format;
 switch(quant){
  case 4: format=0;break;
  case 6: format=1;break;
  case 8: format=2;break;
  case 30: format=3;break;
  case GLLMDecodeQ41: format=4;break;
  case 5: format=5;break;
  case 23: format=6;break;
  default: return nil;
 }
 if(quant==30 && (mode==MATRIX_NARROW_REUSE || mode==MATRIX_SPLIT || mode==MATRIX_SHORT)) return nil;
 static id<MTLLibrary> lib=nil;
 static id<MTLComputePipelineState> pipelines[MATRIX_MODES*formats]={nil};
 static bool attempted[MATRIX_MODES*formats]={false};
 @synchronized(gllm_queue) {
  int index=format+mode*formats;
  if(!attempted[index]) {
   attempted[index]=true;
   NSError* error=nil;
   // The GGUF type and tile layout are function constants. Compile the
   // shared source once, then specialize the requested pipeline lazily.
   if(lib==nil)lib=[gllm_device newLibraryWithSource:[NSString stringWithUTF8String:gllm_matrix_source] options:nil error:&error];
   if(lib==nil) { gllm_set_error(@"failed to compile matrix prefill",error); return nil; }
   bool split=mode==MATRIX_SPLIT, wide=split || mode==MATRIX_WIDE;
   bool compact=mode==MATRIX_SHORT, reuse_block=quant!=23 && (mode==MATRIX_NARROW_REUSE || compact);
   MTLFunctionConstantValues* values=[[MTLFunctionConstantValues alloc] init];
   [values setConstantValue:&quant type:MTLDataTypeUInt atIndex:0];
   [values setConstantValue:&wide type:MTLDataTypeBool atIndex:1];
   [values setConstantValue:&split type:MTLDataTypeBool atIndex:2];
   [values setConstantValue:&reuse_block type:MTLDataTypeBool atIndex:3];
   [values setConstantValue:&compact type:MTLDataTypeBool atIndex:4];
   id<MTLFunction> fn=[lib newFunctionWithName:@"gllm_quant_matrix" constantValues:values error:&error];
   id<MTLComputePipelineState> pipe=fn!=nil?[gllm_device newComputePipelineStateWithFunction:fn error:&error]:nil;
   if(pipe!=nil && [pipe threadExecutionWidth]==32 && [pipe maxTotalThreadsPerThreadgroup]>=128) pipelines[index]=pipe;
   else { [pipe release]; gllm_set_error(@"matrix prefill pipeline unavailable",error); }
   [values release]; [fn release];
  }
  return pipelines[index];
 }
 return nil;
}
static id<MTLComputePipelineState> gllm_metal_matrix_pipeline(uint32_t quant) {
 const char* opt=getenv("GOPHERLLM_NO_METAL_MATRIX_BLOCK_REUSE");
 if(quant!=30 && (opt==NULL || strcmp(opt,"1")!=0)) {
  id<MTLComputePipelineState> narrow=gllm_metal_matrix_pipeline_variant(quant,MATRIX_NARROW_REUSE);
  if(narrow!=nil)return narrow;
 }
 return gllm_metal_matrix_pipeline_variant(quant,MATRIX_NARROW);
}

static void gllm_metal_dispatch_matrix(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w,
 id<MTLBuffer> x, id<MTLBuffer> out, id<MTLComputePipelineState> pipe, int first, int count, bool wide, uint32_t parts) {
 [enc setComputePipelineState:pipe];
 [enc setThreadgroupMemoryLength:wide?6144:4096 atIndex:0];
 [enc setBuffer:w->weights offset:w->weight_offset atIndex:0];
 [enc setBuffer:x offset:(NSUInteger)first*w->cols*sizeof(float) atIndex:1];
 [enc setBuffer:out offset:(NSUInteger)first*w->rows*sizeof(float) atIndex:2];
 GLLMMetalParams p={(uint32_t)w->rows,(uint32_t)w->cols,(uint32_t)w->row_bytes,parts,0,(uint32_t)count};
 [enc setBytes:&p length:sizeof(p) atIndex:3];
 MTLSize groups=MTLSizeMake(((NSUInteger)w->rows+31)/32,wide?count/64:(count+31)/32,parts);
 [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static bool gllm_metal_matrix_enabled(void) {
 const char* setting=getenv("GOPHERLLM_METAL_MATRIX");
 return setting==NULL || strcmp(setting,"0")!=0;
}

static bool gllm_metal_encode_matrix(id<MTLComputeCommandEncoder> enc,GLLMMetalWeight* w,
 id<MTLBuffer> x,id<MTLBuffer> out,int batch,uint32_t quant) {
 if(batch<16 || w->cols%32!=0) return false;
 if(!gllm_metal_matrix_enabled()) return false;
 int full=w->rows%32==0?batch-batch%64:0;
 id<MTLComputePipelineState> wide=full>0?gllm_metal_matrix_pipeline_variant(quant,MATRIX_WIDE):nil;
 if(wide==nil) full=0;
 int tail=batch-full;
 id<MTLComputePipelineState> narrow=tail>0?gllm_metal_matrix_pipeline(quant):nil;
 if(tail>0 && narrow==nil) return false;
 // Both dispatches write disjoint token rows. No intermediate results need
 // to be shared, even when the caller uses a concurrent compute encoder.
 if(full>0) gllm_metal_dispatch_matrix(enc,w,x,out,wide,0,full,true,1);
 if(tail>0) gllm_metal_dispatch_matrix(enc,w,x,out,narrow,full,tail,false,1);
 return true;
}
static bool gllm_metal_matrix_available(void) {
 if(!gllm_metal_init()) return false;
 for(int q=4;q<=8;q+=2) {
  if(gllm_metal_matrix_pipeline(q)==nil || gllm_metal_matrix_pipeline_variant(q,MATRIX_WIDE)==nil) return false;
 }
 return true;
}

#define GLLM_MATRIX_SPLIT_PARTS 8

// Split long reductions with complete wide tiles to expose more threadgroups.
// The caller merges the FP32 partials before consuming the result.
static bool gllm_metal_matrix_split_shape(int rows,int cols,int batch) {
 return batch>=64 && batch%64==0 && rows%32==0 && cols%32==0 &&
  cols>=4096 && rows<=cols/2;
}

static bool gllm_metal_matrix_split_supported(uint32_t quant) {
 return quant==6 || quant==8 || quant==GLLMDecodeQ41;
}

static bool gllm_metal_encode_matrix_split(id<MTLComputeCommandEncoder> enc,GLLMMetalWeight* w,
 id<MTLBuffer> x,id<MTLBuffer> partial,int batch,uint32_t quant) {
 if(partial==nil || !gllm_metal_matrix_split_supported(quant) || !gllm_metal_matrix_split_shape(w->rows,w->cols,batch))return false;
 if([partial length] < (NSUInteger)GLLM_MATRIX_SPLIT_PARTS*batch*w->rows*sizeof(float))return false;
 id<MTLComputePipelineState> pipe=gllm_metal_matrix_pipeline_variant(quant,MATRIX_SPLIT);
 if(pipe==nil)return false;
 gllm_metal_dispatch_matrix(enc,w,x,partial,pipe,0,batch,true,GLLM_MATRIX_SPLIT_PARTS);
 return true;
}
