// One threadgroup transforms one contiguous input block. The first five
// butterfly levels use lane shuffles; the remaining levels share a tile.
static const char* gllm_hadamard_source =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Params { uint width, block; float scale; };\n"
"kernel void gllm_hadamard(device float* data [[buffer(0)]],\n"
" const device char* signs [[buffer(1)]], constant Params& p [[buffer(2)]],\n"
" threadgroup float* tile [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],\n"
" uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
" uint column=group.x*p.block;\n"
" device float* x=data+ulong(group.y)*p.width+column;\n"
" for(uint i=tid;i<p.block;i+=128){\n"
"  float value=x[i]*float(signs[column+i]);\n"
"  for(ushort stride=1;stride<32;stride<<=1){\n"
"   float partner=simd_shuffle_xor(value,stride);\n"
"   value=(lane&stride)==0 ? value+partner : partner-value;\n"
"  }\n"
"  tile[i]=value;\n"
" }\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" for(uint stride=32;stride<p.block;stride<<=1){\n"
"  for(uint pair=tid;pair<p.block/2;pair+=128){\n"
"   uint left=(pair & (stride-1))+((pair & ~(stride-1))<<1), right=left+stride;\n"
"   float a=tile[left], b=tile[right];\n"
"   tile[left]=a+b;tile[right]=a-b;\n"
"  }\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" }\n"
" for(uint i=tid;i<p.block;i+=128)x[i]=tile[i]*p.scale;\n"
"}\n";

typedef struct {
 id<MTLBuffer> signs;
 uint32_t width,block;
 float scale;
} GLLMHadamardSigns;

static id<MTLComputePipelineState> gllm_hadamard_pipe=nil;

static bool gllm_metal_init_hadamard(void) {
 if(!gllm_metal_init())return false;
 @synchronized(gllm_queue) {
  static bool attempted=false;
  if(attempted)return gllm_hadamard_pipe!=nil;
  attempted=true;
  NSError* error=nil;
  id<MTLLibrary> lib=[gllm_device newLibraryWithSource:[NSString stringWithUTF8String:gllm_hadamard_source] options:nil error:&error];
  id<MTLFunction> fn=[lib newFunctionWithName:@"gllm_hadamard"];
  id<MTLComputePipelineState> pipe=fn!=nil?[gllm_device newComputePipelineStateWithFunction:fn error:&error]:nil;
  [fn release];[lib release];
  if([pipe threadExecutionWidth]!=32 || [pipe maxTotalThreadsPerThreadgroup]<128){
   [pipe release];gllm_set_error(@"Hadamard pipeline unavailable",error);return false;
  }
  gllm_hadamard_pipe=pipe;
  return true;
 }
 return false;
}

static void* gllm_metal_new_hadamard_signs(const int8_t* signs,uint32_t width,uint32_t block,float scale) {
 @autoreleasepool {
  if(signs==NULL || width==0 || block<128 || block>4096 || (block&(block-1))!=0 || width%block!=0 ||
     !gllm_metal_init_hadamard() || (NSUInteger)block*sizeof(float)>[gllm_device maxThreadgroupMemoryLength])return NULL;
  GLLMHadamardSigns* h=calloc(1,sizeof(GLLMHadamardSigns));
  if(h==NULL)return NULL;
  h->signs=[gllm_device newBufferWithBytes:signs length:width options:MTLResourceStorageModeShared];
  if(h->signs==nil){free(h);return NULL;}
  h->width=width;h->block=block;h->scale=scale;
  return h;
 }
}

static void gllm_metal_release_hadamard_signs(void* handle) {
 @autoreleasepool {
  GLLMHadamardSigns* h=handle;
  if(h!=NULL){[h->signs release];free(h);}
 }
}

static void gllm_metal_encode_hadamard(id<MTLComputeCommandEncoder> e,GLLMHadamardSigns* h,id<MTLBuffer> x,int batch) {
 struct { uint32_t width,block;float scale; } p={h->width,h->block,h->scale};
 [e setComputePipelineState:gllm_hadamard_pipe];
 [e setBuffer:x offset:0 atIndex:0];[e setBuffer:h->signs offset:0 atIndex:1];
 [e setBytes:&p length:sizeof(p) atIndex:2];
 [e setThreadgroupMemoryLength:(NSUInteger)h->block*sizeof(float) atIndex:0];
 [e dispatchThreadgroups:MTLSizeMake(h->width/h->block,batch,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
