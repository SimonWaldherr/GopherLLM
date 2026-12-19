// Only cached/pending K/V storage changes. Projections, queries, attention
// accumulators and the softmax remain FP32.
#define GLLM_METAL_KV_SOURCE \
"constant bool gllm_kv_half [[function_constant(4)]];\n" \
"inline void gllm_kv_store(device uchar* data,ulong i,float value) {\n" \
" if(is_function_constant_defined(gllm_kv_half) && gllm_kv_half)((device half*)data)[i]=half(value);\n" \
" else ((device float*)data)[i]=value;\n" \
"}\n" \
"inline float4 gllm_kv_vector(const device uchar* data,ulong i) {\n" \
" if(is_function_constant_defined(gllm_kv_half) && gllm_kv_half){\n" \
"  const device half* p=(const device half*)data+i;return float4(float(p[0]),float(p[32]),float(p[64]),float(p[96]));\n" \
" }\n" \
" const device float* p=(const device float*)data+i;return float4(p[0],p[32],p[64],p[96]);\n" \
"}\n"

// Complete dense decode submission. All activations stay on device until final normalization.
static const char* gllm_decode_source =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
GLLM_METAL_KV_SOURCE
"struct NP { uint n; float eps; };\n"
"kernel void dec_norm(const device float* x [[buffer(0)]], const device float* w [[buffer(1)]], device float* y [[buffer(2)]], constant NP& p [[buffer(3)]],uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {\n"
" threadgroup float sums[8];\n"
" float sum=0; uint base=group*p.n;\n"
" for(uint i=tid;i<p.n;i+=256) sum+=x[base+i]*x[base+i];\n"
" sum=simd_sum(sum); if(lane==0) sums[sg]=sum;\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" float total=simd_sum(lane<8?sums[lane]:0.0f);\n"
" float scale=rsqrt(total/float(p.n)+p.eps);\n"
" for(uint i=tid;i<p.n;i+=256) y[base+i]=x[base+i]*scale*w[i];\n"
"}\n"
"struct RP { uint heads; uint hd; uint pairs; uint pos; uint stride; uint interleaved; float temperature; };\n"
"kernel void dec_rope(const device float* x [[buffer(0)]],device uchar* y [[buffer(1)]],const device float* sn [[buffer(2)]],const device float* cs [[buffer(3)]],constant RP& p [[buffer(4)]],uint i [[thread_position_in_grid]]) {\n"
" if(i>=p.heads*p.hd)return;\n"
" uint d=i%p.hd,base=i-d;\n"
" float v=x[i];\n"
" if(d<2*p.pairs) {\n"
"  uint j=p.interleaved?d/2:d%p.pairs;\n"
"  uint a=p.interleaved?2*j:j,b=p.interleaved?2*j+1:j+p.pairs;\n"
"  v=d==a?x[base+a]*cs[j]-x[base+b]*sn[j]:x[base+a]*sn[j]+x[base+b]*cs[j];\n"
" }\n"
" gllm_kv_store(y,ulong(p.pos)*p.stride+i,v*p.temperature);\n"
"}\n"
"kernel void dec_copy_kv(const device float* x [[buffer(0)]],device uchar* y [[buffer(1)]],constant uint& n [[buffer(2)]],constant uint& pos [[buffer(3)]],uint i [[thread_position_in_grid]]) {\n"
" if(i<n)gllm_kv_store(y,ulong(pos)*n+i,x[i]);\n"
"}\n"
"kernel void dec_add(device float* x [[buffer(0)]],const device float* y [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]) { if(i<n)x[i]+=y[i]; }\n"
"kernel void dec_attention_gate(device float* x [[buffer(0)]],const device float* gate [[buffer(1)]],uint i [[thread_position_in_grid]]) {\n"
" float g=gate[i],a=precise::exp(-abs(g));\n"
" x[i]*=(g>=0.0f?1.0f:a)/(1.0f+a);\n"
"}\n"
"constant uint dec_norm_steps [[function_constant(7)]];\n"
"constant bool dec_unroll_attention [[function_constant(8)]];\n"
"kernel void dec_add_norm(device float* x [[buffer(0)]],const device float* update [[buffer(1)]],const device float* w [[buffer(2)]],device float* y [[buffer(3)]],constant NP& p [[buffer(4)]],uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {\n"
" threadgroup float sums[8];\n"
" float sum=0; uint base=group*p.n;\n"
// For known widths, keep each thread's residuals across the reduction.
" uint steps=is_function_constant_defined(dec_norm_steps)?dec_norm_steps:0;\n"
" float vals[20];\n"
" if(steps>0){\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint j=0;j<steps;j++){uint i=tid+256*j;float v=x[i]+update[i];x[i]=v;vals[j]=v;sum+=v*v;}\n"
" }else{\n"
"  for(uint i=tid;i<p.n;i+=256){float v=x[base+i]+update[base+i];x[base+i]=v;sum+=v*v;}\n"
" }\n"
" sum=simd_sum(sum); if(lane==0) sums[sg]=sum;\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" float total=simd_sum(lane<8?sums[lane]:0.0f);\n"
" float scale=rsqrt(total/float(p.n)+p.eps);\n"
" if(steps>0){\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint j=0;j<steps;j++){uint i=tid+256*j;y[i]=vals[j]*scale*w[i];}\n"
" }else{\n"
"  for(uint i=tid;i<p.n;i+=256) y[base+i]=x[base+i]*scale*w[i];\n"
" }\n"
"}\n"
// Muse uses a fixed post-norm epsilon, then the model epsilon for the
// next input norm. Fuse both with the residual so no post-norm slab is needed.
"kernel void dec_post_add_norm(device float* x [[buffer(0)]], const device float* update [[buffer(1)]],\n"
"    const device float* post [[buffer(2)]], const device float* w [[buffer(3)]], device float* y [[buffer(4)]],\n"
"    constant NP& p [[buffer(5)]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],\n"
"    uint sg [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {\n"
" threadgroup float postSums[8], residualSums[8];\n"
" uint base=group*p.n;\n"
" float sum=0;\n"
" for(uint i=tid;i<p.n;i+=256){float u=update[base+i];sum+=u*u;}\n"
" sum=simd_sum(sum); if(lane==0)postSums[sg]=sum;\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" float factor=rsqrt(simd_sum(lane<8?postSums[lane]:0.0f)/float(p.n)+1e-8f);\n"
" sum=0;\n"
" for(uint i=tid;i<p.n;i+=256){\n"
"  float v=x[base+i]+(update[base+i]*factor)*post[i];\n"
"  x[base+i]=v;sum+=v*v;\n"
" }\n"
" sum=simd_sum(sum); if(lane==0)residualSums[sg]=sum;\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" float scale=rsqrt(simd_sum(lane<8?residualSums[lane]:0.0f)/float(p.n)+p.eps);\n"
" for(uint i=tid;i<p.n;i+=256)y[base+i]=x[base+i]*scale*w[i];\n"
"}\n"
"struct RKP { uint q_elems; uint kv_elems; uint pairs; uint pos; uint interleaved; float temperature; };\n"
"kernel void dec_rope_kv(const device float* q_in [[buffer(0)]],device float* q_out [[buffer(1)]],const device float* k_in [[buffer(2)]],device uchar* k_cache [[buffer(3)]],const device float* v_in [[buffer(4)]],device uchar* v_cache [[buffer(5)]],const device float* sn [[buffer(6)]],const device float* cs [[buffer(7)]],constant RKP& p [[buffer(8)]],uint i [[thread_position_in_grid]]) {\n"
" if(i<p.q_elems) {\n"
"  uint d=i%128,base=i-d; float v=q_in[i];\n"
"  if(d<2*p.pairs){uint j=p.interleaved?d/2:d%p.pairs,a=p.interleaved?2*j:j,b=p.interleaved?2*j+1:j+p.pairs;v=d==a?q_in[base+a]*cs[j]-q_in[base+b]*sn[j]:q_in[base+a]*sn[j]+q_in[base+b]*cs[j];}\n"
"  q_out[i]=v*p.temperature; return;\n"
" }\n"
" uint ki=i-p.q_elems;\n"
" if(ki<p.kv_elems) {\n"
"  uint d=ki%128,base=ki-d; float v=k_in[ki];\n"
"  if(d<2*p.pairs){uint j=p.interleaved?d/2:d%p.pairs,a=p.interleaved?2*j:j,b=p.interleaved?2*j+1:j+p.pairs;v=d==a?k_in[base+a]*cs[j]-k_in[base+b]*sn[j]:k_in[base+a]*sn[j]+k_in[base+b]*cs[j];}\n"
"  gllm_kv_store(k_cache,ulong(p.pos)*p.kv_elems+ki,v); return;\n"
" }\n"
" uint vi=ki-p.kv_elems;\n"
" if(vi<p.kv_elems) gllm_kv_store(v_cache,ulong(p.pos)*p.kv_elems+vi,v_in[vi]);\n"
"}\n"
"struct NRKP { uint heads,kvheads,pairs,pos,interleaved,normMask; float temperature,eps; };\n"
"kernel void dec_norm_rope_kv(const device float* q [[buffer(0)]],device float* rotatedQ [[buffer(1)]],const device float* k [[buffer(2)]],device uchar* cacheK [[buffer(3)]],const device float* v [[buffer(4)]],device uchar* cacheV [[buffer(5)]],const device float* sn [[buffer(6)]],const device float* cs [[buffer(7)]],constant NRKP& p [[buffer(8)]],const device float* qnorm [[buffer(9)]],const device float* knorm [[buffer(10)]],uint head [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint qkHeads=p.heads+p.kvheads,stride=p.kvheads*128;\n"
" ulong kvBase=ulong(p.pos)*stride;\n"
" if(head>=qkHeads) {\n"
"  uint i=(head-qkHeads)*128+tid;gllm_kv_store(cacheV,kvBase+i,v[i]);return;\n"
" }\n"
" bool isKey=head>=p.heads;\n"
" uint base=(isKey?head-p.heads:head)*128;\n"
" const device float* input=(isKey?k:q)+base;\n"
" bool normalize=(p.normMask & (isKey?2u:1u))!=0;\n"
" threadgroup float squares[4],values[128];\n"
" float value=input[tid];\n"
" if(normalize) {\n"
"  float sum=simd_sum(value*value);\n"
"  if(lane==0)squares[sg]=sum;\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  float total=simd_sum(lane<4?squares[lane]:0.0f);\n"
"  value=value*rsqrt(total/128.0f+p.eps)*(isKey?knorm:qnorm)[tid];\n"
"  values[tid]=value;\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" }\n"
" if(tid<2*p.pairs) {\n"
"  uint j=p.interleaved?tid/2:tid%p.pairs;\n"
"  uint a=p.interleaved?2*j:j,b=p.interleaved?2*j+1:j+p.pairs;\n"
"  float lo=normalize?values[a]:input[a],hi=normalize?values[b]:input[b];\n"
"  value=tid==a?lo*cs[j]-hi*sn[j]:lo*sn[j]+hi*cs[j];\n"
" }\n"
" if(isKey)gllm_kv_store(cacheK,kvBase+base+tid,value);\n"
" else rotatedQ[base+tid]=value*p.temperature;\n"
"}\n"
"struct AP { uint heads; uint kvheads; uint hd; uint stride; uint pos; uint start; uint chunks; float scale; };\n"
"struct DecAttentionTile { float4 acc; float maximum,total; };\n"
"inline float4 dec_attention_vector(const device float* x,ulong i) {\n"
" return float4(x[i],x[i+32],x[i+64],x[i+96]);\n"
"}\n"
"inline void dec_attention_update(thread DecAttentionTile& tile,float4 query,float4 key,float4 value,float scale) {\n"
" float score=simd_sum(dot(query,key))*scale;\n"
" float next=max(tile.maximum,score),a=exp(tile.maximum-next),b=exp(score-next);\n"
" tile.acc=tile.acc*a+value*b;tile.total=tile.total*a+b;tile.maximum=next;\n"
"}\n"
"inline DecAttentionTile dec_attention_tile(const device float* q,const device uchar* k,const device uchar* v,constant AP& p,uint head,uint part,uint lane) {\n"
" uint kv=head/(p.heads/p.kvheads),start=p.start+part*32,end=min(start+32,p.pos+1);\n"
" float4 query=dec_attention_vector(q,head*128+lane);\n"
" DecAttentionTile tile={float4(0),-INFINITY,0};\n"
// Unroll complete groups so KV loads can overlap. Keep the online softmax
// in position order, including the final one to seven rows of a tile.
" if(is_function_constant_defined(dec_unroll_attention) && dec_unroll_attention) {\n"
"  for(;start+8<=end;start+=8){\n"
"   #pragma clang loop unroll(full)\n"
"   for(uint j=0;j<8;j++){\n"
"    ulong i=ulong(start+j)*p.stride+kv*128+lane;\n"
"    dec_attention_update(tile,query,gllm_kv_vector(k,i),gllm_kv_vector(v,i),p.scale);\n"
"   }\n"
"  }\n"
" }\n"
" for(uint t=start;t<end;t++) {\n"
"  ulong i=ulong(t)*p.stride+kv*128+lane;\n"
"  dec_attention_update(tile,query,gllm_kv_vector(k,i),gllm_kv_vector(v,i),p.scale);\n"
" }\n"
" return tile;\n"
"}\n"
"inline void dec_attention_store(device float* partial,DecAttentionTile tile,uint lane) {\n"
" partial[lane]=tile.acc.x;partial[lane+32]=tile.acc.y;partial[lane+64]=tile.acc.z;partial[lane+96]=tile.acc.w;\n"
" if(lane==0){partial[128]=tile.maximum;partial[129]=tile.total;}\n"
"}\n"
"kernel void dec_attention_part(const device float* q [[buffer(0)]],const device uchar* k [[buffer(1)]],const device uchar* v [[buffer(2)]],device float* partial [[buffer(3)]],constant AP& p [[buffer(4)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint job=group*4+sg,head=job/p.chunks,part=job%p.chunks;\n"
" if(head>=p.heads)return;\n"
" dec_attention_store(partial+ulong(job)*130,dec_attention_tile(q,k,v,p,head,part,lane),lane);\n"
"}\n"
"// Adjacent query heads share one K/V head when the group size is even. Each\n"
"// head retains its own online softmax state and the original tile layout.\n"
"constant uint dec_attention_chunk_width [[function_constant(3)]];\n"
"kernel void dec_attention_paired_part(const device float* q [[buffer(0)]],const device uchar* k [[buffer(1)]],const device uchar* v [[buffer(2)]],device float* partial [[buffer(3)]],constant AP& p [[buffer(4)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint job=group*4+sg,head=2*(job/p.chunks),part=job%p.chunks;\n"
" if(head>=p.heads)return;\n"
" uint width=is_function_constant_defined(dec_attention_chunk_width)?dec_attention_chunk_width:32;\n"
" uint kv=head/(p.heads/p.kvheads),start=p.start+part*width,end=min(start+width,p.pos+1);\n"
" float4 qa=dec_attention_vector(q,head*128+lane),qb=dec_attention_vector(q,(head+1)*128+lane);\n"
" DecAttentionTile a={float4(0),-INFINITY,0},b=a;\n"
" for(uint t=start;t<end;t++) {\n"
"  ulong i=ulong(t)*p.stride+kv*128+lane;\n"
"  float4 key=gllm_kv_vector(k,i),value=gllm_kv_vector(v,i);\n"
"  dec_attention_update(a,qa,key,value,p.scale);\n"
"  dec_attention_update(b,qb,key,value,p.scale);\n"
" }\n"
" dec_attention_store(partial+(ulong(head)*p.chunks+part)*130,a,lane);\n"
" dec_attention_store(partial+(ulong(head+1)*p.chunks+part)*130,b,lane);\n"
"}\n"
"inline void dec_attention_fused(const device float* q,const device uchar* k,const device uchar* v,device float* out,constant AP& p,uint head,uint sg,uint lane,threadgroup float* partial) {\n"
" if(sg<p.chunks) {\n"
"  DecAttentionTile tile=dec_attention_tile(q,k,v,p,head,sg,lane);uint o=sg*130;\n"
"  partial[o+lane]=tile.acc.x;partial[o+lane+32]=tile.acc.y;partial[o+lane+64]=tile.acc.z;partial[o+lane+96]=tile.acc.w;\n"
"  if(lane==0){partial[o+128]=tile.maximum;partial[o+129]=tile.total;}\n"
" }\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" if(sg!=0)return;\n"
" float m=-INFINITY;\n"
" for(uint c=0;c<p.chunks;c++)m=max(m,partial[c*130+128]);\n"
" float s=0;float4 acc=0;\n"
" for(uint c=0;c<p.chunks;c++) {\n"
"  uint o=c*130;float a=exp(partial[o+128]-m);\n"
"  s+=a*partial[o+129];acc+=a*float4(partial[o+lane],partial[o+lane+32],partial[o+lane+64],partial[o+lane+96]);\n"
" }\n"
" out[head*128+lane]=acc.x/s;out[head*128+lane+32]=acc.y/s;out[head*128+lane+64]=acc.z/s;out[head*128+lane+96]=acc.w/s;\n"
"}\n"
"kernel void dec_attention_single(const device float* q [[buffer(0)]],const device uchar* k [[buffer(1)]],const device uchar* v [[buffer(2)]],device float* out [[buffer(3)]],constant AP& p [[buffer(4)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {\n"
" DecAttentionTile tile=dec_attention_tile(q,k,v,p,head,0,lane);\n"
" float4 result=tile.acc/tile.total;uint i=head*128+lane;\n"
" out[i]=result.x;out[i+32]=result.y;out[i+64]=result.z;out[i+96]=result.w;\n"
"}\n"
"kernel void dec_attention_short(const device float* q [[buffer(0)]],const device uchar* k [[buffer(1)]],const device uchar* v [[buffer(2)]],device float* out [[buffer(3)]],constant AP& p [[buffer(4)]],uint head [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" threadgroup float partial[4*130];dec_attention_fused(q,k,v,out,p,head,sg,lane,partial);\n"
"}\n"
"kernel void dec_attention_medium(const device float* q [[buffer(0)]],const device uchar* k [[buffer(1)]],const device uchar* v [[buffer(2)]],device float* out [[buffer(3)]],constant AP& p [[buffer(4)]],uint head [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" threadgroup float partial[8*130];dec_attention_fused(q,k,v,out,p,head,sg,lane,partial);\n"
"}\n"
"kernel void dec_attention_long(const device float* q [[buffer(0)]],const device uchar* k [[buffer(1)]],const device uchar* v [[buffer(2)]],device float* out [[buffer(3)]],constant AP& p [[buffer(4)]],uint head [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" threadgroup float partial[16*130];dec_attention_fused(q,k,v,out,p,head,sg,lane,partial);\n"
"}\n"
"constant bool dec_attention_parallel_max [[function_constant(2)]];\n"
"kernel void dec_attention_merge(const device float* partial [[buffer(0)]],device float* out [[buffer(1)]],constant AP& p [[buffer(2)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {\n"
" float m=-INFINITY;\n"
" if(is_function_constant_defined(dec_attention_parallel_max) && dec_attention_parallel_max){\n"
"  for(uint c=lane;c<p.chunks;c+=32)m=max(m,partial[(ulong(head)*p.chunks+c)*130+128]);\n"
"  m=simd_max(m);\n"
" }else{\n"
"  for(uint c=0;c<p.chunks;c++)m=max(m,partial[(ulong(head)*p.chunks+c)*130+128]);\n"
" }\n"
" float s=0;float4 acc=0;\n"
" for(uint c=0;c<p.chunks;c++) {\n"
"  ulong o=(ulong(head)*p.chunks+c)*130;float a=exp(partial[o+128]-m);\n"
"  s+=a*partial[o+129];acc+=a*float4(partial[o+lane],partial[o+lane+32],partial[o+lane+64],partial[o+lane+96]);\n"
" }\n"
" out[head*128+lane]=acc.x/s;out[head*128+lane+32]=acc.y/s;out[head*128+lane+64]=acc.z/s;out[head*128+lane+96]=acc.w/s;\n"
"}\n"
"struct DecWinner { float value; uint index; };\n"
"inline bool dec_better(DecWinner a, DecWinner b) {\n"
" return a.value>b.value || (a.value==b.value && a.index<b.index);\n"
"}\n"
"inline DecWinner dec_simd_winner(DecWinner best) {\n"
" float value=simd_max(best.value);\n"
" return DecWinner{value,simd_min(best.value==value?best.index:0xffffffffu)};\n"
"}\n"
"inline DecWinner dec_reduce_winner(DecWinner best,threadgroup DecWinner* scratch,uint lane,uint sg) {\n"
" best=dec_simd_winner(best);\n"
" if(lane==0)scratch[sg]=best;\n"
" threadgroup_barrier(mem_flags::mem_threadgroup);\n"
" if(sg!=0)return best;\n"
" best=lane<8?scratch[lane]:DecWinner{-INFINITY,0};\n"
" return dec_simd_winner(best);\n"
"}\n"
"kernel void dec_argmax_part(device float* values [[buffer(0)]],device DecWinner* partial [[buffer(1)]],constant uint& n [[buffer(2)]],const device uint* recent [[buffer(3)]],constant uint& count [[buffer(4)]],constant float& penalty [[buffer(5)]],uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {\n"
" uint begin=group*4096,end=min(begin+4096,n);\n"
" // Each group owns a disjoint range, including its repeated penalty updates.\n"
" if(count!=0 && penalty!=1.0f) {\n"
"  if(tid==0)for(uint j=0;j<count;j++) {\n"
"   uint i=recent[j];\n"
"   if(i>=begin && i<end) {\n"
"    float v=values[i];\n"
"    values[i]=isfinite(v)?(v>0.0f?v/penalty:v*penalty):-INFINITY;\n"
"   }\n"
"  }\n"
"  threadgroup_barrier(mem_flags::mem_device);\n"
" }\n"
" DecWinner best={-INFINITY,0};\n"
" for(uint i=begin+tid;i<end;i+=256) {\n"
"  float v=values[i];\n"
"  DecWinner candidate={isfinite(v)?v:-INFINITY,i};\n"
"  if(dec_better(candidate,best))best=candidate;\n"
" }\n"
" threadgroup DecWinner scratch[8];\n"
" best=dec_reduce_winner(best,scratch,lane,sg);\n"
" if(tid==0)partial[group]=best;\n"
"}\n"
"kernel void dec_argmax_merge(const device DecWinner* partial [[buffer(0)]],device DecWinner* result [[buffer(1)]],constant uint& count [[buffer(2)]],uint lane [[thread_index_in_simdgroup]]) {\n"
" DecWinner best={-INFINITY,0};\n"
" for(uint i=lane;i<count;i+=32)if(dec_better(partial[i],best))best=partial[i];\n"
" best=dec_simd_winner(best);\n"
" if(lane==0)result[0]=best;\n"
"}\n"
"struct MV { uint rows,cols,row_bytes,rows_per_group; };\n"
"constant bool dec_independent_sums [[function_constant(0)]];\n"
"constant bool dec_q4_word_header [[function_constant(1)]];\n"
"constant bool dec_ministral [[function_constant(5)]];\n"
"inline bool dec_ministral_kernels() { return is_function_constant_defined(dec_ministral) && dec_ministral; }\n"
"inline bool dec_split_sums() { return !is_function_constant_defined(dec_independent_sums) || dec_independent_sums; }\n"
"// Independent low/high sums shorten the Q4 accumulation dependency chain.\n"
"// This reassociates FP32 additions; the control keeps the previous order.\n"
"inline float dec_q4_sum(float4 sum) {\n"
" if(dec_ministral_kernels())return simd_sum(dot(sum,float4(1)));\n"
" return simd_sum(dec_split_sums()?sum.x+sum.y:sum.x);\n"
"}\n"
"// Both callers unroll the four fixed subgroups of a Q4_K block so the\n"
"// compiler can resolve their scale/min selection at compile time.\n"
"inline bool dec_q4_uses_word_header() { return is_function_constant_defined(dec_q4_word_header) && dec_q4_word_header; }\n"
"struct DecQ4Header { float d,dm; uint2 scales,mins; };\n"
"inline DecQ4Header dec_q4_header(const device uchar* v) {\n"
" if(!dec_q4_uses_word_header())return DecQ4Header{float(*((const device half*)v)),float(*((const device half*)(v+2))),uint2(0),uint2(0)};\n"
" // The specialized pipeline requires a 16-byte aligned tensor offset.\n"
" // Q4_K's 144-byte block stride preserves that alignment for every row.\n"
" uint4 packed=*((const device uint4*)v);\n"
" half2 factors=as_type<half2>(packed.x);\n"
" uint2 first=packed.yz&uint2(0x3f3f3f3f);\n"
" uint2 last=(uint2(packed.w,packed.w>>4)&uint2(0x0f0f0f0f))|((packed.yz>>2)&uint2(0x30303030));\n"
" return DecQ4Header{float(factors.x),float(factors.y),uint2(first.x,last.x),uint2(first.y,last.y)};\n"
"}\n"
"inline void dec_q4_accumulate(const device uchar* v,DecQ4Header header,uint step,uint sub,float4 a,float4 z,thread float4& sum) {\n"
" uint s0,m0,s1,m1;\n"
" if(dec_q4_uses_word_header()){\n"
"  uint shift=(step&1u)*16,s=header.scales[step>>1]>>shift,m=header.mins[step>>1]>>shift;\n"
"  s0=s&63;m0=m&63;s1=(s>>8)&63;m1=(m>>8)&63;\n"
" }else{\n"
"  const device uchar* sc=v+4;uint j=step*2;\n"
"  if(j<4){s0=sc[j]&63;m0=sc[j+4]&63;s1=sc[j+1]&63;m1=sc[j+5]&63;}\n"
"  else{s0=(sc[j+4]&15)|((sc[j-4]>>6)<<4);m0=(sc[j+4]>>4)|((sc[j]>>6)<<4);s1=(sc[j+5]&15)|((sc[j-3]>>6)<<4);m1=(sc[j+5]>>4)|((sc[j+1]>>6)<<4);}\n"
" }\n"
" uchar4 packed=*((const device uchar4*)(v+16+step*32+sub*4));\n"
" if(dec_ministral_kernels()){\n"
"  // Alternate pairs of accumulators. The six-bit factors fit exactly in half.\n"
"  // Keep the high nibble in place and compensate in the FP32 block scale.\n"
"  uint i=(step&1u)*2;\n"
"  sum[i]+=dot(header.d*float(half(s0))*float4(packed&uchar4(15))-header.dm*float(half(m0)),a);\n"
"  sum[i+1]+=dot((header.d*0.0625f)*float(half(s1))*float4(packed&uchar4(240))-header.dm*float(half(m1)),z);\n"
"  return;\n"
" }\n"
" sum.x+=dot(header.d*float(s0)*float4(packed&uchar4(15))-header.dm*float(m0),a);\n"
" sum[dec_split_sums()?1:0]+=dot(header.d*float(s1)*float4(packed>>uchar4(4))-header.dm*float(m1),z);\n"
"}\n"
"kernel void dec_q4(const device uchar* data [[buffer(0)]],const device float* x [[buffer(1)]],device float* y [[buffer(2)]],constant MV& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+sg; if(row>=p.rows)return;\n"
" float4 sum=0; uint sub=lane%8;\n"
" for(uint b=lane/8;b<p.cols/256;b+=4) {\n"
"  const device uchar* v=data+ulong(row)*p.row_bytes+b*144;\n"
"  DecQ4Header header=dec_q4_header(v);\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint step=0;step<4;step++) {\n"
"   float4 a=*((const device float4*)(x+b*256+step*64+sub*4));\n"
"   float4 z=*((const device float4*)(x+b*256+step*64+sub*4+32));\n"
"   dec_q4_accumulate(v,header,step,sub,a,z,sum);\n"
"  }\n"
" }\n"
" float value=dec_q4_sum(sum);if(lane==0)y[row]=value;\n"
"}\n"
"// Share activation loads across two independent dot products. The lane\n"
"// assignment and reduction order within each row match dec_q4.\n"
"inline float2 dec_q4_pair(const device uchar* first,const device uchar* second,const device float* x,uint cols,uint lane) {\n"
" float4 g=0,u=0;uint sub=lane%8;\n"
" for(uint b=lane/8;b<cols/256;b+=4) {\n"
"  const device uchar* gv=first+b*144;\n"
"  const device uchar* uv=second+b*144;\n"
"  DecQ4Header gh=dec_q4_header(gv),uh=dec_q4_header(uv);\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint step=0;step<4;step++) {\n"
"   float4 a=*((const device float4*)(x+b*256+step*64+sub*4));\n"
"   float4 z=*((const device float4*)(x+b*256+step*64+sub*4+32));\n"
"   dec_q4_accumulate(gv,gh,step,sub,a,z,g);\n"
"   dec_q4_accumulate(uv,uh,step,sub,a,z,u);\n"
"  }\n"
" }\n"
" return float2(dec_q4_sum(g),dec_q4_sum(u));\n"
"}\n"
"kernel void dec_q4_gate_up(const device uchar* gate [[buffer(0)]],const device uchar* up [[buffer(1)]],const device float* x [[buffer(2)]],device float* hidden [[buffer(3)]],constant MV& p [[buffer(4)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+sg;if(row>=p.rows)return;\n"
" ulong off=ulong(row)*p.row_bytes;\n"
" float2 gu=dec_q4_pair(gate+off,up+off,x,p.cols,lane);\n"
" if(lane==0)hidden[row]=(gu.x/(1.0f+precise::exp(-gu.x)))*gu.y;\n"
"}\n"
"kernel void dec_q4_rows2(const device uchar* data [[buffer(0)]],const device float* x [[buffer(1)]],device float* y [[buffer(2)]],constant MV& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+2*sg;if(row>=p.rows)return;\n"
" const device uchar* first=data+ulong(row)*p.row_bytes;\n"
" const device uchar* second=data+ulong(row+1)*p.row_bytes;\n"
" float2 values=dec_q4_pair(first,second,x,p.cols,lane);\n"
" if(lane==0){y[row]=values.x;y[row+1]=values.y;}\n"
"}\n"
"struct DecQ6Slice { uchar4 q[4]; };\n"
"inline DecQ6Slice dec_q6_slice(const device uchar* v,uint h,uint sub) {\n"
" uint off=h*64+sub*4;uchar4 a=*((const device packed_uchar4*)(v+off));\n"
" uchar4 z=*((const device packed_uchar4*)(v+off+32));\n"
" uint ho=128+h*32+sub*4;uchar4 hi=*((const device packed_uchar4*)(v+ho));\n"
" return DecQ6Slice{{(a&uchar4(15))|((hi&uchar4(3))<<uchar4(4)),(z&uchar4(15))|((hi&uchar4(12))<<uchar4(2)),(a>>uchar4(4))|(hi&uchar4(48)),(z>>uchar4(4))|((hi&uchar4(192))>>uchar4(2))}};\n"
"}\n"
"kernel void dec_q6(const device uchar* data [[buffer(0)]],const device float* x [[buffer(1)]],device float* y [[buffer(2)]],constant MV& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+sg;if(row>=p.rows)return;\n"
" float sum=0;uint sub=lane%8;\n"
" for(uint b=lane/8;b<p.cols/256;b+=4) {\n"
"  const device uchar* v=data+ulong(row)*p.row_bytes+b*210;\n"
"  float d=float(*((const device half*)(v+208)));\n"
"  for(uint h=0;h<2;h++) {\n"
"   DecQ6Slice values=dec_q6_slice(v,h,sub);\n"
"   for(uint part=0;part<4;part++) {\n"
"    float scale=d*float(as_type<char>(v[192+h*8+part*2+sub/4]));\n"
"    float4 a=*((const device float4*)(x+b*256+h*128+part*32+sub*4));\n"
"    sum+=scale*dot(float4(values.q[part])-32.0f,a);\n"
"   }\n"
"  }\n"
" }\n"
" sum=simd_sum(sum);if(lane==0)y[row]=sum;\n"
"}\n"
"// Each half of a Q6_K block now belongs to a separate group of eight lanes.\n"
"kernel void dec_ministral_q6(const device uchar* data [[buffer(0)]],const device float4* x [[buffer(1)]],device float* y [[buffer(2)]],constant MV& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+sg;if(row>=p.rows)return;\n"
" uint sub=lane%8,h=(lane/8)%2;float sum=0;\n"
" for(uint b=lane/16;b<p.cols/256;b+=2) {\n"
"  const device uchar* v=data+ulong(row)*p.row_bytes+b*210;\n"
"  float d=float(*((const device half*)(v+208)));\n"
"  DecQ6Slice values=dec_q6_slice(v,h,sub);\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint part=0;part<4;part++) {\n"
"   float scale=d*float(as_type<char>(v[192+h*8+part*2+sub/4]));\n"
"   sum+=scale*dot(float4(values.q[part])-32.0f,x[b*64+h*32+part*8+sub]);\n"
"  }\n"
" }\n"
" sum=simd_sum(sum);if(lane==0)y[row]=sum;\n"
"}\n"
// Each Q4_1 block holds a half2 (scale, offset) and four packed code words.
"inline void dec_q41_accumulate(const device uint* block,uint part,float4 lo,float4 hi,thread float& sum) {\n"
" float2 dm=float2(as_type<half2>(block[0]));\n"
" uchar4 q=as_type<uchar4>(block[1+part]);\n"
" sum+=dot(dm.x*float4(q&15)+dm.y,lo);\n"
" sum+=dot((dm.x*0.0625f)*float4(q&240)+dm.y,hi);\n"
"}\n"
"constant uint dec_q41_rows [[function_constant(6)]];\n"
"kernel void dec_q41(const device uint* data [[buffer(0)]],const device float4* x [[buffer(1)]],device float* y [[buffer(2)]],constant MV& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint rows=is_function_constant_defined(dec_q41_rows)?dec_q41_rows:4;\n"
" uint row=group*p.rows_per_group+rows*sg;\n"
" if(row>=p.rows)return;\n"
" uint stride=p.row_bytes/4,part=lane%4;\n"
" const device uint* w=data+ulong(row)*stride;\n"
" float sum[4]={0};\n"
" for(uint b=lane/4;b<p.cols/32;b+=8){\n"
"  float4 lo=x[b*8+part],hi=x[b*8+part+4];\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint j=0;j<rows;j++){\n"
"   const device uint* block=w+j*stride+b*5;\n"
"   dec_q41_accumulate(block,part,lo,hi,sum[j]);\n"
"  }\n"
" }\n"
" #pragma clang loop unroll(full)\n"
" for(uint j=0;j<rows;j++){\n"
"  float value=simd_sum(sum[j]);\n"
"  if(lane==0)y[row+j]=value;\n"
" }\n"
"}\n"
// Two gate/up pairs keep four accumulators per SIMD group, just like dec_q41.
"kernel void dec_q41_gate_up(const device uint* gate [[buffer(0)]],const device uint* up [[buffer(1)]],const device float4* x [[buffer(2)]],device float* hidden [[buffer(3)]],constant MV& p [[buffer(4)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+2*sg;\n"
" if(row>=p.rows)return;\n"
" uint stride=p.row_bytes/4,part=lane%4;\n"
" float g[2]={0},u[2]={0};\n"
" for(uint b=lane/4;b<p.cols/32;b+=8){\n"
"  float4 lo=x[b*8+part],hi=x[b*8+part+4];\n"
"  #pragma clang loop unroll(full)\n"
"  for(uint j=0;j<2;j++){\n"
"   ulong offset=ulong(row+j)*stride+b*5;\n"
"   dec_q41_accumulate(gate+offset,part,lo,hi,g[j]);\n"
"   dec_q41_accumulate(up+offset,part,lo,hi,u[j]);\n"
"  }\n"
" }\n"
" #pragma clang loop unroll(full)\n"
" for(uint j=0;j<2;j++){\n"
"  float gv=simd_sum(g[j]),uv=simd_sum(u[j]);\n"
"  if(lane==0)hidden[row+j]=(gv/(1.0f+precise::exp(-gv)))*uv;\n"
" }\n"
"}\n"
"inline float dec_q8_block_dot(const device uchar* block,uint part,float4 lo,float4 hi) {\n"
" float scale=float(*((const device half*)block));\n"
" const device packed_char4* q=reinterpret_cast<const device packed_char4*>(block+2);\n"
" return scale*(dot(float4(q[part]),lo)+dot(float4(q[part+4]),hi));\n"
"}\n"
"kernel void dec_q8(const device uchar* data [[buffer(0)]],const device float* x [[buffer(1)]],device float* y [[buffer(2)]],constant MV& p [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+sg;if(row>=p.rows)return;\n"
" const device uchar* weights=data+ulong(row)*p.row_bytes;\n"
" const device float4* input=reinterpret_cast<const device float4*>(x);\n"
" float sum=0;\n"
" uint part=lane%4;\n"
// Overlap loads from two Q8_0 blocks. Keep one ordered sum per projection
// in both kernels, including the last iteration on odd block counts.
" #pragma clang loop unroll_count(2)\n"
" for(uint b=lane/4;b<p.cols/32;b+=8) {\n"
"  uint i=b*8+part;\n"
"  sum+=dec_q8_block_dot(weights+b*34,part,input[i],input[i+4]);\n"
" }\n"
" sum=simd_sum(sum);if(lane==0)y[row]=sum;\n"
"}\n"
"kernel void dec_q8_gate_up(const device uchar* gate [[buffer(0)]],const device uchar* up [[buffer(1)]],const device float4* x [[buffer(2)]],device float* hidden [[buffer(3)]],constant MV& p [[buffer(4)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+sg;if(row>=p.rows)return;\n"
" ulong start=ulong(row)*p.row_bytes;\n"
" uint part=lane%4;\n"
" float g=0,u=0;\n"
" #pragma clang loop unroll_count(2)\n"
" for(uint b=lane/4;b<p.cols/32;b+=8) {\n"
"  uint i=b*8+part;\n"
"  float4 lo=x[i],hi=x[i+4];\n"
"  g+=dec_q8_block_dot(gate+start+b*34,part,lo,hi);\n"
"  u+=dec_q8_block_dot(up+start+b*34,part,lo,hi);\n"
" }\n"
" g=simd_sum(g);u=simd_sum(u);\n"
" if(lane==0)hidden[row]=(g/(1.0f+precise::exp(-g)))*u;\n"
"}\n"
"kernel void dec_q6_gate_up(const device uchar* gate [[buffer(0)]],const device uchar* up [[buffer(1)]],const device float* x [[buffer(2)]],device float* hidden [[buffer(3)]],constant MV& p [[buffer(4)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group*p.rows_per_group+sg;if(row>=p.rows)return;\n"
" float g=0,u=0;uint sub=lane%8;\n"
" for(uint b=lane/8;b<p.cols/256;b+=4) {\n"
"  const device uchar* gv=gate+ulong(row)*p.row_bytes+b*210;\n"
"  const device uchar* uv=up+ulong(row)*p.row_bytes+b*210;\n"
"  float gd=float(*((const device half*)(gv+208))),ud=float(*((const device half*)(uv+208)));\n"
"  for(uint h=0;h<2;h++) {\n"
"   DecQ6Slice gq=dec_q6_slice(gv,h,sub),uq=dec_q6_slice(uv,h,sub);\n"
"   for(uint part=0;part<4;part++) {\n"
"    uint si=192+h*8+part*2+sub/4;\n"
"    float gs=gd*float(as_type<char>(gv[si])),us=ud*float(as_type<char>(uv[si]));\n"
"    float4 a=*((const device float4*)(x+b*256+h*128+part*32+sub*4));\n"
"    g+=gs*dot(float4(gq.q[part])-32.0f,a);u+=us*dot(float4(uq.q[part])-32.0f,a);\n"
"   }\n"
"  }\n"
" }\n"
" g=simd_sum(g);u=simd_sum(u);\n"
" if(lane==0)hidden[row]=(g/(1.0f+precise::exp(-g)))*u;\n"
"}\n"
"struct BAP { uint heads; uint kvheads; uint stride; uint start_pos; uint window; float scale; };\n"
"kernel void dec_batch_attention(const device float* q [[buffer(0)]],const device float* k [[buffer(1)]],const device float* v [[buffer(2)]],device float* out [[buffer(3)]],constant BAP& p [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint token=group.x,head=group.y;\n"
" uint kv=head/(p.heads/p.kvheads),pos=p.start_pos+token;\n"
" uint start=(p.window>0 && pos>p.window)?pos-p.window:0;\n"
" ulong qo=ulong(token)*p.heads*128+ulong(head)*128;\n"
" float4 query=float4(q[qo+lane],q[qo+lane+32],q[qo+lane+64],q[qo+lane+96]);\n"
" float m=-INFINITY;float s=0;float4 acc=0;\n"
" for(uint t=start;t<=pos;t++) {\n"
"  ulong i=ulong(t)*p.stride+kv*128+lane;\n"
"  float4 key=float4(k[i],k[i+32],k[i+64],k[i+96]);\n"
"  float score=simd_sum(dot(query,key))*p.scale;\n"
"  float nm=max(m,score);\n"
"  float corr=exp(m-nm);\n"
"  float w=exp(score-nm);\n"
"  float4 value=float4(v[i],v[i+32],v[i+64],v[i+96]);\n"
"  acc=acc*corr+w*value;s=s*corr+w;m=nm;\n"
" }\n"
" ulong o=qo+lane;\n"
" out[o]=acc.x/s;out[o+32]=acc.y/s;out[o+64]=acc.z/s;out[o+96]=acc.w/s;\n"
"}\n"
"struct BAP2 { uint heads; uint kvheads; uint stride; uint start_pos; uint window; uint chunks; float scale; };\n"
"kernel void dec_batch_attention_part(const device float* q [[buffer(0)]],const device float* k [[buffer(1)]],const device float* v [[buffer(2)]],device float* partial [[buffer(3)]],constant BAP2& p [[buffer(4)]],uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint token=group.x,head=group.y,chunkIdx=group.z;\n"
" uint kv=head/(p.heads/p.kvheads),pos=p.start_pos+token;\n"
" uint lo=(p.window>0 && pos>p.window)?pos-p.window:0;\n"
" uint start=lo+chunkIdx*32,end=min(start+32,pos+1);\n"
" ulong po=((ulong(token)*p.heads+head)*p.chunks+chunkIdx)*130;\n"
" if(start>=end) {\n"
"  partial[po+lane]=0;partial[po+lane+32]=0;partial[po+lane+64]=0;partial[po+lane+96]=0;\n"
"  if(lane==0){partial[po+128]=-INFINITY;partial[po+129]=0;}\n"
"  return;\n"
" }\n"
" ulong qo=ulong(token)*p.heads*128+ulong(head)*128;\n"
" float4 query=float4(q[qo+lane],q[qo+lane+32],q[qo+lane+64],q[qo+lane+96]);\n"
" float m=-INFINITY;float s=0;float4 acc=0;\n"
" for(uint t=start;t<end;t++) {\n"
"  ulong i=ulong(t)*p.stride+kv*128+lane;\n"
"  float4 key=float4(k[i],k[i+32],k[i+64],k[i+96]);\n"
"  float score=simd_sum(dot(query,key))*p.scale;\n"
"  float nm=max(m,score);\n"
"  float corr=exp(m-nm);\n"
"  float w=exp(score-nm);\n"
"  float4 value=float4(v[i],v[i+32],v[i+64],v[i+96]);\n"
"  acc=acc*corr+w*value;s=s*corr+w;m=nm;\n"
" }\n"
" partial[po+lane]=acc.x;partial[po+lane+32]=acc.y;partial[po+lane+64]=acc.z;partial[po+lane+96]=acc.w;\n"
" if(lane==0){partial[po+128]=m;partial[po+129]=s;}\n"
"}\n"
"kernel void dec_batch_attention_merge(const device float* partial [[buffer(0)]],device float* out [[buffer(1)]],constant BAP2& p [[buffer(2)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint token=group.x,head=group.y;\n"
" float m=-INFINITY;\n"
" for(uint c=0;c<p.chunks;c++) {\n"
"  ulong o=((ulong(token)*p.heads+head)*p.chunks+c)*130;\n"
"  m=max(m,partial[o+128]);\n"
" }\n"
" float s=0;float4 acc=0;\n"
" for(uint c=0;c<p.chunks;c++) {\n"
"  ulong o=((ulong(token)*p.heads+head)*p.chunks+c)*130;\n"
"  float a=exp(partial[o+128]-m);\n"
"  s+=a*partial[o+129];\n"
"  acc+=a*float4(partial[o+lane],partial[o+lane+32],partial[o+lane+64],partial[o+lane+96]);\n"
" }\n"
" ulong oo=ulong(token)*p.heads*128+ulong(head)*128+lane;\n"
" out[oo]=acc.x/s;out[oo+32]=acc.y/s;out[oo+64]=acc.z/s;out[oo+96]=acc.w/s;\n"
"}\n"
;
typedef struct { uint32_t n; float eps; } GLLMNormParams;
typedef struct { uint32_t heads,hd,pairs,pos,stride,interleaved;float temperature; } GLLMRopeParams;
typedef struct { uint32_t heads,kvheads,hd,stride,pos,start,chunks;float scale; } GLLMAttentionParams;
typedef struct { uint32_t heads,kvheads,stride,start_pos,window;float scale; } GLLMBatchAttnParams;
typedef struct { uint32_t heads,kvheads,stride,start_pos,window,chunks;float scale; } GLLMBatchAttnParams2;
typedef struct {
 GLLMMetalWeight* w[7]; uint32_t quant[7];
 GLLMMetalWeight* attentionGate;
 uint32_t gateQuant;
 bool noRoPE;
 id<MTLBuffer> postAttention,postFFN;
 GLLMInklingGraphMoE* moe;
 GLLMLittleBitWeight* littleBit[7];
 id<MTLBuffer> norm,ffnNorm,qNorm,kNorm,k,v;
 int window; bool sharedKV;
} GLLMDecodeLayer;
typedef struct {
 int dim,hidden,heads,kvheads,layers,maxlen;
 bool halfKV;
 void* prefill;
 float eps,scale;
 GLLMMetalWeight* outputWeight; uint32_t outputQuant; id<MTLBuffer> logits,recent,argmax,argmaxPartials;
 GLLMDecodeLayer* layer;
 GLLMInklingGraphMoEScratch* expertScratch;
 id<MTLBuffer> littleBitZ; NSUInteger littleBitStride;
 id<MTLBuffer> x,xn,q,qr,k,kr,v,attn,proj,gate,up,hid,sn,cs,partial,outputNorm;
} GLLMDecoder;
static NSString* const gllm_dec_names[]={@"dec_norm",@"dec_rope",@"dec_copy_kv",@"dec_add",@"dec_attention_part",@"dec_attention_merge",@"dec_q4",@"dec_q6",@"dec_q8",@"dec_batch_attention",@"dec_batch_attention_part",@"dec_batch_attention_merge",@"dec_q4_gate_up",@"dec_argmax_part",@"dec_argmax_merge",@"dec_attention_short",@"dec_attention_medium",@"dec_attention_long",@"dec_q6_gate_up",@"dec_add_norm",@"dec_rope_kv",@"dec_q8_gate_up",@"dec_norm_rope_kv",@"dec_attention_paired_part",@"dec_attention_single",@"dec_attention_gate",@"dec_post_add_norm"};
enum { GLLMDecodePairedAttention=23, GLLMDecodeSingleAttention=24, GLLMDecodeAttentionGate=25, GLLMDecodePostAddNorm=26, GLLMDecodePipelineCount=sizeof(gllm_dec_names)/sizeof(gllm_dec_names[0]) };
static id<MTLComputePipelineState> gllm_dec_pipes[GLLMDecodePipelineCount]={nil};
// Retained until the decoder first needs the FP16 KV specialization.
static id<MTLLibrary> gllm_dec_library=nil;
// Two small control pipelines share the shader source and all model buffers.
static id<MTLComputePipelineState> gllm_dec_q4_reference[2]={nil};
static id<MTLComputePipelineState> gllm_dec_q4_words[2]={nil};
typedef enum { GLLMDecDefault, GLLMDecWords, GLLMDecMinistral, GLLMDecQwen3Small } GLLMDecProjection;
static id<MTLComputePipelineState> gllm_dec_q4_rows2=nil;
static id<MTLComputePipelineState> gllm_dec_ministral_q4, gllm_dec_ministral_gate, gllm_dec_ministral_q6;
static id<MTLComputePipelineState> gllm_dec_fixed_norm[21]={nil},gllm_dec_unrolled_attention[2]={nil};
static id<MTLComputePipelineState> gllm_dec_unrolled_single=nil;
static id<MTLComputePipelineState> gllm_dec_q41=nil,gllm_dec_q41_gate=nil,gllm_dec_q41_short=nil;
static id<MTLComputePipelineState> gllm_dec_parallel_max=nil;
static id<MTLComputePipelineState> gllm_dec_mid_attention=nil;
static id<MTLComputePipelineState> gllm_dec_wide_attention=nil;
static id<MTLComputePipelineState> gllm_dec_half_pipes[GLLMDecodePipelineCount]={nil};
static id<MTLComputePipelineState> gllm_dec_half_mid_attention=nil;
static id<MTLComputePipelineState> gllm_dec_half_attention128=nil;
static id<MTLComputePipelineState> gllm_dec_half_wide_attention=nil;
enum { GLLMDecodeMidAttentionSpan=64, GLLMDecodeAttentionSpan128=128, GLLMDecodeWideAttentionSpan=256 };
static void gllm_prefill_release(void* ptr);
static id<MTLComputePipelineState> gllm_decode_specialization(id<MTLLibrary> lib,NSString* name,MTLFunctionConstantValues* options,int threads) {
 id<MTLFunction> fn=[lib newFunctionWithName:name constantValues:options error:NULL];
 id<MTLComputePipelineState> pipe=fn!=nil?[gllm_device newComputePipelineStateWithFunction:fn error:NULL]:nil;
 [fn release];
 if([pipe threadExecutionWidth]==32 && [pipe maxTotalThreadsPerThreadgroup]>=threads)return pipe;
 [pipe release];
 return nil;
}
static id<MTLComputePipelineState> gllm_decode_kv_specialization(id<MTLLibrary> lib,int index,MTLFunctionConstantValues* options,int threads) {
 return gllm_decode_specialization(lib,gllm_dec_names[index],options,threads);
}
static id<MTLComputePipelineState> gllm_decode_attention_span(id<MTLLibrary> lib,MTLFunctionConstantValues* options,uint32_t width) {
 [options setConstantValue:&width type:MTLDataTypeUInt atIndex:3];
 return gllm_decode_kv_specialization(lib,GLLMDecodePairedAttention,options,128);
}
static bool gllm_decode_init(void) {
 if(!gllm_metal_init())return false;
 @synchronized(gllm_queue) {
  // SiLU is shared with the Q4 library, even for a decoder with only Q6 weights.
  if(!gllm_metal_init_q4k())return false;
  if(gllm_dec_pipes[0]!=nil)return true;
  NSError* error=nil;
  id<MTLLibrary> lib=[gllm_device newLibraryWithSource:[NSString stringWithUTF8String:gllm_decode_source] options:nil error:&error];
  if(lib==nil){gllm_set_error(@"decode shader compilation failed",error);return false;}
  id<MTLComputePipelineState> pipes[GLLMDecodePipelineCount]={nil};
  bool ok=true;
  MTLFunctionConstantValues* defaults=[MTLFunctionConstantValues new];
  for(int i=0;i<GLLMDecodePipelineCount;i++) {
   id<MTLFunction> fn=[lib newFunctionWithName:gllm_dec_names[i] constantValues:defaults error:&error];
   pipes[i]=fn!=nil?[gllm_device newComputePipelineStateWithFunction:fn error:&error]:nil;
   [fn release];
   int threads=i==GLLMDecodeSingleAttention?32:256;
   if(pipes[i]==nil || [pipes[i] threadExecutionWidth]!=32 || [pipes[i] maxTotalThreadsPerThreadgroup]<threads){
    if(i==GLLMDecodePairedAttention || i==GLLMDecodeSingleAttention){[pipes[i] release];pipes[i]=nil;}
    else ok=false;
   }
  }
  [defaults release];
  id<MTLComputePipelineState> reference[2]={nil};
  MTLFunctionConstantValues* values=[MTLFunctionConstantValues new];bool separate=false;
  [values setConstantValue:&separate type:MTLDataTypeBool atIndex:0];
  for(int i=0;i<2;i++) {
   id<MTLFunction> fn=[lib newFunctionWithName:gllm_dec_names[i==0?6:12] constantValues:values error:&error];
   reference[i]=fn!=nil?[gllm_device newComputePipelineStateWithFunction:fn error:&error]:nil;
   [fn release];
   if(reference[i]==nil || [reference[i] threadExecutionWidth]!=32 || [reference[i] maxTotalThreadsPerThreadgroup]<256)ok=false;
  }
  [values release];
  if(ok){
   bool specialize=true;
   MTLFunctionConstantValues* options=[MTLFunctionConstantValues new];
   [options setConstantValue:&specialize type:MTLDataTypeBool atIndex:1];
   gllm_dec_q4_words[0]=gllm_decode_specialization(lib,@"dec_q4",options,256);
   gllm_dec_q4_words[1]=gllm_decode_specialization(lib,@"dec_q4_gate_up",options,256);
   // Compile the optional Ministral pipelines before FP16 KV setup can
   // release the shared library. Keep the generic path if any is missing.
   [options setConstantValue:&specialize type:MTLDataTypeBool atIndex:5];
   gllm_dec_ministral_q4=gllm_decode_specialization(lib,@"dec_q4",options,256);
   gllm_dec_q4_rows2=gllm_decode_specialization(lib,@"dec_q4_rows2",options,256);
   gllm_dec_ministral_gate=gllm_decode_specialization(lib,@"dec_q4_gate_up",options,256);
   [options reset];
   gllm_dec_ministral_q6=gllm_decode_specialization(lib,@"dec_ministral_q6",options,256);
   // One 256-thread group per residual. Only specialize widths with
   // integral per-thread work that fits in dec_add_norm's register array.
   const uint32_t steps[]={4,10,12,16,20};
   for(size_t i=0;i<sizeof(steps)/sizeof(steps[0]);i++){
    [options setConstantValue:&steps[i] type:MTLDataTypeUInt atIndex:7];
    gllm_dec_fixed_norm[steps[i]]=gllm_decode_specialization(lib,@"dec_add_norm",options,256);
   }
   [options reset];
   [options setConstantValue:&specialize type:MTLDataTypeBool atIndex:8];
   gllm_dec_unrolled_single=gllm_decode_specialization(lib,@"dec_attention_single",options,32);
   gllm_dec_unrolled_attention[0]=gllm_decode_specialization(lib,@"dec_attention_short",options,128);
   gllm_dec_unrolled_attention[1]=gllm_decode_specialization(lib,@"dec_attention_medium",options,256);
   [options reset];
   gllm_dec_q41=gllm_decode_specialization(lib,@"dec_q41",options,256);
   gllm_dec_q41_gate=gllm_decode_specialization(lib,@"dec_q41_gate_up",options,256);
   uint32_t rows=2;
   [options setConstantValue:&rows type:MTLDataTypeUInt atIndex:6];
   gllm_dec_q41_short=gllm_decode_specialization(lib,@"dec_q41",options,256);
   [options reset];
   [options setConstantValue:&specialize type:MTLDataTypeBool atIndex:2];
   gllm_dec_parallel_max=gllm_decode_specialization(lib,gllm_dec_names[5],options,32);
   [options reset];
   gllm_dec_mid_attention=gllm_decode_attention_span(lib,options,GLLMDecodeMidAttentionSpan);
   gllm_dec_wide_attention=gllm_decode_attention_span(lib,options,GLLMDecodeWideAttentionSpan);
   [options release];
  }
  if(!ok){[lib release];for(int i=0;i<2;i++)[reference[i] release];for(int i=0;i<GLLMDecodePipelineCount;i++)[pipes[i] release];gllm_set_error(@"decode pipelines unavailable",error);return false;}
  gllm_dec_library=lib;
  for(int i=0;i<GLLMDecodePipelineCount;i++)gllm_dec_pipes[i]=pipes[i];
  for(int i=0;i<2;i++)gllm_dec_q4_reference[i]=reference[i];
  return true;
 }
 return false;
}
static bool gllm_decode_init_half(void) {
 @synchronized(gllm_queue) {
  static bool attempted=false;
  if(attempted)return gllm_dec_half_pipes[4]!=nil;
  attempted=true;
  // gllm_decode_init has already published the library under this lock.
  id<MTLLibrary> lib=gllm_dec_library;
  gllm_dec_library=nil;
  bool half=true,ok=true;
  MTLFunctionConstantValues* options=[MTLFunctionConstantValues new];
  [options setConstantValue:&half type:MTLDataTypeBool atIndex:4];
  // Match the ordinary schedule and let short/paired attention use the
  // generic split kernel if an optional geometry is unavailable.
  const int required[]={1,2,4,20,22};
  for(int i=0;i<sizeof(required)/sizeof(required[0]);i++){
   int index=required[i],threads=(index==4 || index==22)?128:256;
   gllm_dec_half_pipes[index]=gllm_decode_kv_specialization(lib,index,options,threads);
   if(gllm_dec_half_pipes[index]==nil)ok=false;
  }
  if(ok){
   for(int index=15;index<=17;index++){
    gllm_dec_half_pipes[index]=gllm_decode_kv_specialization(lib,index,options,128<<(index-15));
   }
   if(gllm_dec_pipes[GLLMDecodePairedAttention]!=nil){
    gllm_dec_half_pipes[GLLMDecodePairedAttention]=gllm_decode_kv_specialization(lib,GLLMDecodePairedAttention,options,128);
   }
   if(gllm_dec_pipes[GLLMDecodeSingleAttention]!=nil)
    gllm_dec_half_pipes[GLLMDecodeSingleAttention]=gllm_decode_kv_specialization(lib,GLLMDecodeSingleAttention,options,32);
   if(gllm_dec_mid_attention!=nil)
    gllm_dec_half_mid_attention=gllm_decode_attention_span(lib,options,GLLMDecodeMidAttentionSpan);
   if(gllm_dec_pipes[GLLMDecodePairedAttention]!=nil)
    gllm_dec_half_attention128=gllm_decode_attention_span(lib,options,GLLMDecodeAttentionSpan128);
   if(gllm_dec_wide_attention!=nil)
    gllm_dec_half_wide_attention=gllm_decode_attention_span(lib,options,GLLMDecodeWideAttentionSpan);
  }else{
   for(int i=0;i<GLLMDecodePipelineCount;i++){[gllm_dec_half_pipes[i] release];gllm_dec_half_pipes[i]=nil;}
   gllm_set_error(@"FP16 KV decode pipelines unavailable",nil);
  }
  [options release];[lib release];return ok;
 }
 return false;
}
static id<MTLComputePipelineState> gllm_decode_kv_pipeline(GLLMDecoder* d,int index) {
 return d->halfKV?gllm_dec_half_pipes[index]:gllm_dec_pipes[index];
}
static id<MTLBuffer> gllm_dec_buffer(NSUInteger n) {
 return [gllm_device newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
}
static void gllm_decode_release(void* ptr) {
 if(ptr==NULL)return;
 GLLMDecoder* d=ptr;
 gllm_prefill_release(d->prefill);
 gllm_inkling_graph_moe_scratch_release(d->expertScratch);
 if(d->layer!=NULL)for(int i=0;i<d->layers;i++) {
  GLLMDecodeLayer* l=&d->layer[i];
  [l->postAttention release];[l->postFFN release];
  gllm_inkling_graph_moe_release(l->moe);
  [l->norm release];[l->ffnNorm release];[l->qNorm release];[l->kNorm release];[l->k release];[l->v release];
 }
 free(d->layer);
 [d->x release];[d->xn release];[d->q release];[d->qr release];[d->k release];[d->kr release];[d->v release];
 [d->attn release];[d->proj release];[d->gate release];[d->up release];[d->hid release];
 [d->littleBitZ release];
 [d->sn release];[d->cs release];[d->partial release];[d->outputNorm release];[d->logits release];[d->recent release];[d->argmax release];[d->argmaxPartials release];free(d);
}
static void* gllm_decode_new(int dim,int hidden,int heads,int kvheads,int layers,int maxlen,float eps,float scale,const float* norm,bool halfKV) {
 @autoreleasepool {
 if(!gllm_decode_init() || (halfKV && !gllm_decode_init_half()))return NULL;
 GLLMDecoder* d=calloc(1,sizeof(GLLMDecoder));if(d==NULL)return NULL;
 d->dim=dim;d->hidden=hidden;d->heads=heads;d->kvheads=kvheads;d->layers=layers;d->maxlen=maxlen;d->eps=eps;d->scale=scale;
 d->halfKV=halfKV;
 d->layer=calloc(layers,sizeof(GLLMDecodeLayer));
 d->x=gllm_dec_buffer(dim);d->xn=gllm_dec_buffer(dim);d->q=gllm_dec_buffer(heads*128);d->qr=gllm_dec_buffer(heads*128);
 d->k=gllm_dec_buffer(kvheads*128);d->kr=gllm_dec_buffer(kvheads*128);d->v=gllm_dec_buffer(kvheads*128);
 d->attn=gllm_dec_buffer(heads*128);d->proj=gllm_dec_buffer(dim);
 d->gate=gllm_dec_buffer(hidden);d->up=gllm_dec_buffer(hidden);d->hid=gllm_dec_buffer(hidden);
 d->sn=gllm_dec_buffer(64);d->cs=gllm_dec_buffer(64);d->partial=gllm_dec_buffer((NSUInteger)heads*((maxlen+31)/32)*130);
 d->outputNorm=gllm_dec_buffer(dim);
 if(d->layer==NULL || d->x==nil || d->xn==nil || d->q==nil || d->qr==nil || d->k==nil || d->kr==nil || d->v==nil || d->attn==nil || d->proj==nil || d->gate==nil || d->up==nil || d->hid==nil || d->sn==nil || d->cs==nil || d->partial==nil || d->outputNorm==nil) {gllm_decode_release(d);return NULL;}
 memcpy([d->outputNorm contents],norm,dim*sizeof(float));return d;
 }
}
// The gate and the FFN use disjoint phases of the same workspace. Muse
// likewise reuses the up buffer for the two post-projection RMS norms.
static bool gllm_decode_bind_gate(void* ptr,int index,void* gate,uint32_t quant,bool noRoPE,
 const float* postAttention,const float* postFFN) {
 @autoreleasepool {
  GLLMDecoder* d=ptr;
  GLLMDecodeLayer* l=&d->layer[index];
  if(l->norm==nil || l->attentionGate!=NULL || d->hidden<d->heads*128 || d->hidden<d->dim)return false;
  l->attentionGate=gate;l->gateQuant=quant;l->noRoPE=noRoPE;
  if(postAttention!=NULL && postFFN!=NULL) {
   l->postAttention=gllm_dec_buffer(d->dim);l->postFFN=gllm_dec_buffer(d->dim);
   if(l->postAttention==nil || l->postFFN==nil)return false;
   memcpy([l->postAttention contents],postAttention,d->dim*sizeof(float));
   memcpy([l->postFFN contents],postFFN,d->dim*sizeof(float));
  }
  return true;
 }
}

// Bind MiniCPM5's routed experts alongside the ordinary shared SwiGLU
// projections. One bounded scratch allocation serves every sparse layer.
static bool gllm_decode_bind_experts(void* ptr,int index,void* bank,const float* router,
 const float* correction,uint32_t topK,float scale,float minSum) {
 GLLMDecoder* d=ptr;
 GLLMDecodeLayer* l=&d->layer[index];
 GLLMInklingExperts* w=bank;
 if(l->moe!=NULL || l->attentionGate==NULL || w->separate_up==nil || w->params.dim!=d->dim ||
    w->params.gate_up_type!=12 || (w->params.down_type!=12 && w->params.down_type!=14))return false;
 if(d->expertScratch==NULL) {
  d->expertScratch=gllm_inkling_graph_moe_scratch_new(d->dim,w->params.hidden,w->experts,topK,
   MIN(d->maxlen,GLLM_INKLING_GROUP_BATCH));
 }
 GLLMInklingGraphMoEScratch* s=d->expertScratch;
 if(s==NULL || s->hidden_width!=w->params.hidden || s->experts!=w->experts || s->count!=topK)return false;
 l->moe=gllm_inkling_graph_moe_new(w,router,correction,NULL,NULL,topK,scale);
 if(l->moe==NULL)return false;
 l->moe->params.min_sum=minSum;
 l->moe->minicpm5=true;
 return true;
}

static bool gllm_decode_experts(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,GLLMDecodeLayer* l,
 id<MTLBuffer> x,id<MTLBuffer> out,int rows) {
 GLLMInklingGraphMoEScratch* s=d->expertScratch;
 for(int first=0;first<rows;first+=s->batch) {
  NSUInteger offset=(NSUInteger)first*d->dim*sizeof(float);
  if(!gllm_inkling_graph_moe_encode_rows(e,l->moe,s,x,offset,out,offset,MIN(rows-first,s->batch),false,false))return false;
 }
 return true;
}

static void gllm_decode_attention_gate(id<MTLComputeCommandEncoder> e,id<MTLBuffer> out,id<MTLBuffer> gate,
 NSUInteger gateOffset,int heads,int rows) {
 [e setComputePipelineState:gllm_dec_pipes[GLLMDecodeAttentionGate]];
 [e setBuffer:out offset:0 atIndex:0];[e setBuffer:gate offset:gateOffset atIndex:1];
 [e dispatchThreadgroups:MTLSizeMake(heads*rows,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static bool gllm_decode_layer(void* ptr,int index,void* q,void* k,void* v,void* o,void* gate,void* up,void* down,
 const uint32_t* quant,const float* norm,const float* ffn,const float* qnorm,const float* knorm,int window) {
 @autoreleasepool {
 GLLMDecoder* d=ptr;GLLMDecodeLayer* l=&d->layer[index];
 if(l->norm!=nil)return false;
 l->w[0]=q;l->w[1]=k;l->w[2]=v;l->w[3]=o;l->w[4]=gate;l->w[5]=up;l->w[6]=down;
 for(int i=0;i<7;i++){
  if(l->w[i]!=NULL && (quant[i]==GLLMDecodeQ41 ? l->w[i]->packed_bits!=4 : l->w[i]->packed_bits!=0))return false;
  l->quant[i]=quant[i];
 }
 l->window=window;l->norm=gllm_dec_buffer(d->dim);l->ffnNorm=gllm_dec_buffer(d->dim);
 // A shared cache may already be bound by the caller. Allocate staging
 // storage only when this layer will need its own K/V rows.
 if(!d->halfKV && !l->sharedKV){
  l->k=gllm_dec_buffer((NSUInteger)d->maxlen*d->kvheads*128);l->v=gllm_dec_buffer((NSUInteger)d->maxlen*d->kvheads*128);
  if(l->k==nil || l->v==nil)return false;
 }
 if(l->norm==nil || l->ffnNorm==nil)return false;
 memcpy([l->norm contents],norm,d->dim*sizeof(float));memcpy([l->ffnNorm contents],ffn,d->dim*sizeof(float));
 if(qnorm!=NULL){l->qNorm=gllm_dec_buffer(128);if(l->qNorm==nil)return false;memcpy([l->qNorm contents],qnorm,128*sizeof(float));}
 if(knorm!=NULL){l->kNorm=gllm_dec_buffer(128);if(l->kNorm==nil)return false;memcpy([l->kNorm contents],knorm,128*sizeof(float));}
 return true;
 }
}
static bool gllm_decode_littlebit_layer(void* ptr,int index,void* q,void* k,void* v,void* o,void* gate,void* up,void* down,
 const float* norm,const float* ffn,const float* qnorm,const float* knorm,int window) {
 @autoreleasepool {
 GLLMDecoder* d=ptr;
 if(d->halfKV || !gllm_metal_init_littlebit() || gllm_littlebit_swiglu_pipeline==nil)return false;
 GLLMLittleBitWeight* weights[7]={q,k,v,o,gate,up,down};
 NSUInteger stride=d->littleBitStride;
 for(int i=0;i<7;i++) {
  if(weights[i]==NULL)return false;
  NSUInteger bytes=(NSUInteger)gllm_littlebit_rank(weights[i])*sizeof(float);
  if(bytes>stride)stride=bytes;
 }
 // Independent Q/K/V latents occupy disjoint slices of this private decoder
 // workspace. A barrier allows the same slices to serve the later FFN.
 if(stride>d->littleBitStride) {
  if(stride>[gllm_device maxBufferLength]/3)return false;
  id<MTLBuffer> z=[gllm_device newBufferWithLength:3*stride options:MTLResourceStorageModePrivate];
  if(z==nil)return false;
  [d->littleBitZ release];d->littleBitZ=z;d->littleBitStride=stride;
 }
 uint32_t quant[7]={0};
 if(!gllm_decode_layer(ptr,index,NULL,NULL,NULL,NULL,NULL,NULL,NULL,quant,norm,ffn,qnorm,knorm,window))return false;
 for(int i=0;i<7;i++)d->layer[index].littleBit[i]=weights[i];
 return true;
 }
}
static bool gllm_decode_output(void* ptr,void* weight,uint32_t quant) {
 @autoreleasepool {
 GLLMDecoder* d=ptr; GLLMMetalWeight* w=weight;
 if(quant==GLLMDecodeQ41 ? w->packed_bits!=4 : w->packed_bits!=0)return false;
 if((quant==16 && !gllm_metal_init_bf16_head()) || !gllm_metal_init_q6k())return false;
 if(d->recent==nil)d->recent=gllm_dec_buffer(GLLM_REPEAT_WINDOW);
 if(d->argmax==nil)d->argmax=gllm_dec_buffer(2);
 if(d->recent==nil || d->argmax==nil)return false;
 id<MTLBuffer> logits=gllm_dec_buffer(w->rows); if(logits==nil)return false;
 id<MTLBuffer> partials=gllm_dec_buffer(2*(((NSUInteger)w->rows+4095)/4096));
 if(partials==nil){[logits release];return false;}
 [d->logits release];[d->argmaxPartials release];d->logits=logits;d->argmaxPartials=partials;d->outputWeight=w;d->outputQuant=quant;return true;
 }
}
// The Go caller pins these pointer-free allocations until decoder release.
static bool gllm_decode_bind_cache(void* ptr,int index,void* k,void* v,NSUInteger bytes) {
 @autoreleasepool {
 GLLMDecoder* d=ptr;GLLMDecodeLayer* l=&d->layer[index];
 id<MTLBuffer> kb=[gllm_device newBufferWithBytesNoCopy:k length:bytes options:MTLResourceStorageModeShared deallocator:nil];
 id<MTLBuffer> vb=[gllm_device newBufferWithBytesNoCopy:v length:bytes options:MTLResourceStorageModeShared deallocator:nil];
 if(kb==nil || vb==nil){[kb release];[vb release];return false;}
 [l->k release];[l->v release];l->k=kb;l->v=vb;l->sharedKV=true;return true;
 }
}
static void gllm_decode_cache(void* ptr,int layer,int pos,void* k,void* v,bool upload) {
 GLLMDecoder* d=ptr;GLLMDecodeLayer* l=&d->layer[layer];NSUInteger stride=d->kvheads*128*sizeof(float);
 if(l->sharedKV)return;
 if(upload){if(pos>0){memcpy([l->k contents],k,pos*stride);memcpy([l->v contents],v,pos*stride);}}
 else {memcpy(k,(char*)[l->k contents]+pos*stride,stride);memcpy(v,(char*)[l->v contents]+pos*stride,stride);}
}
// gllm_decode_cache_append uploads only the [from,pos) suffix instead of the
// whole [0,pos) prefix, letting chunked prefill amortize to O(n) total bytes
// copied per layer instead of O(n^2) when re-syncing every chunk boundary.
static bool gllm_decode_cache_append(void* ptr,int layer,int from,int pos,const float* k,const float* v) {
 GLLMDecoder* d=ptr;GLLMDecodeLayer* l=&d->layer[layer];NSUInteger stride=d->kvheads*128*sizeof(float);
 if(l->sharedKV)return true;
 if(pos>from){
  NSUInteger off=(NSUInteger)from*stride,len=(NSUInteger)(pos-from)*stride;
  memcpy((char*)[l->k contents]+off,(const char*)k+off,len);
  memcpy((char*)[l->v contents]+off,(const char*)v+off,len);
 }
 return true;
}
static bool gllm_decode_shift_cache(void* ptr,int length,int drop) {
 GLLMDecoder* d=ptr;NSUInteger stride=d->kvheads*128*sizeof(float);
 if(d->halfKV)return false;
 for(int i=0;i<d->layers;i++){if(d->layer[i].sharedKV)return false;}
 for(int i=0;i<d->layers;i++){
  GLLMDecodeLayer* l=&d->layer[i];
  memmove([l->k contents],(char*)[l->k contents]+drop*stride,(length-drop)*stride);
  memmove([l->v contents],(char*)[l->v contents]+drop*stride,(length-drop)*stride);
 }
 return true;
}
// Grow owned caches one layer at a time to avoid holding two complete KV
// sets. On allocation failure, every live row remains valid at the old maxlen;
// already enlarged layers can be reused by a retry and are released by Close.
static bool gllm_decode_grow_cache(void* ptr,int length,int capacity) {
 @autoreleasepool {
 GLLMDecoder* d=ptr;
 for(int i=0;i<d->layers;i++)if(d->layer[i].sharedKV || d->layer[i].k==nil || d->layer[i].v==nil)return false;
 id<MTLBuffer> partial=gllm_dec_buffer((NSUInteger)d->heads*((capacity+31)/32)*130);
 if(partial==nil)return false;
 NSUInteger size=(NSUInteger)capacity*d->kvheads*128*sizeof(float),bytes=(NSUInteger)length*d->kvheads*128*sizeof(float);
 for(int i=0;i<d->layers;i++) {
  GLLMDecodeLayer* l=&d->layer[i];
  if([l->k length]>=size && [l->v length]>=size)continue;
  id<MTLBuffer> k=gllm_dec_buffer((NSUInteger)capacity*d->kvheads*128),v=gllm_dec_buffer((NSUInteger)capacity*d->kvheads*128);
  if(k==nil || v==nil){[k release];[v release];[partial release];return false;}
  memcpy([k contents],[l->k contents],bytes);memcpy([v contents],[l->v contents],bytes);
  [l->k release];[l->v release];l->k=k;l->v=v;
 }
 [d->partial release];d->partial=partial;d->maxlen=capacity;return true;
 }
}
static void gllm_decode_norm(id<MTLComputeCommandEncoder> e,id<MTLBuffer> x,id<MTLBuffer> w,id<MTLBuffer> out,int n,int groups,float eps) {
 [e setComputePipelineState:gllm_dec_pipes[0]];[e setBuffer:x offset:0 atIndex:0];[e setBuffer:w offset:0 atIndex:1];[e setBuffer:out offset:0 atIndex:2];
 GLLMNormParams p={(uint32_t)n,eps};[e setBytes:&p length:sizeof(p) atIndex:3];
 [e dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}
// Only independent SIMD groups move between threadgroups; lane-to-column
// assignment and each row's floating-point reduction remain unchanged.
static _Atomic int gllm_decode_calibrated_rows = 0;
static void gllm_decode_set_rows_per_group(int rows) {
 atomic_store_explicit(&gllm_decode_calibrated_rows,rows,memory_order_relaxed);
}
static int gllm_decode_schedule(void) {
 const char* setting=getenv("GOPHERLLM_METAL_DENSE_VECTOR");
 if(setting!=NULL && strcmp(setting,"0")==0)return -1;
 setting=getenv("GOPHERLLM_METAL_DENSE_ROWS_PER_GROUP");
 if(setting!=NULL && strcmp(setting,"2")==0)return 2;
 if(setting!=NULL && strcmp(setting,"4")==0)return 4;
 if(setting!=NULL && strcmp(setting,"8")==0)return 8;
 return atomic_load_explicit(&gllm_decode_calibrated_rows,memory_order_relaxed);
}
static uint32_t gllm_decode_rows_per_group(GLLMMetalWeight* w,int schedule) {
 if(schedule>0)return (uint32_t)schedule;
 // Smaller groups help measured M2 Max workloads, but another GPU need not
 // share that optimum. Auto mode measures 2/4/8 on the actual model/device.
 (void)w;
 return 4;
}
static void gllm_decode_quantized_with_pipe(id<MTLComputeCommandEncoder> e,GLLMMetalWeight* w,uint32_t quant,id<MTLBuffer> x,id<MTLBuffer> out,int schedule,id<MTLComputePipelineState> pipe) {
 if(quant==GLLMDecodeQ41 && (schedule<0 || pipe==nil)){
  gllm_metal_encode_packed(e,w,x,out,1);
  return;
 }
 if(schedule>=0) {
  [e setComputePipelineState:pipe];
  [e setBuffer:w->weights offset:w->weight_offset atIndex:0];[e setBuffer:x offset:0 atIndex:1];[e setBuffer:out offset:0 atIndex:2];
  uint32_t simds=gllm_decode_rows_per_group(w,schedule);
  uint32_t rows=pipe==gllm_dec_q4_rows2?2*simds:simds;
  if(quant==GLLMDecodeQ41)rows*=pipe==gllm_dec_q41_short?2:4;
  uint32_t p[4]={(uint32_t)w->rows,(uint32_t)w->cols,(uint32_t)w->row_bytes,rows};[e setBytes:p length:sizeof(p) atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake((w->rows+rows-1)/rows,1,1) threadsPerThreadgroup:MTLSizeMake(32*simds,1,1)];
 } else if(quant==4)gllm_metal_encode_q4k_to(e,w,x,out,1,4);
 else if(quant==6)gllm_metal_encode_q6k_to(e,w,x,out,1,4);
 else gllm_metal_encode_q8_0_to(e,w,x,out,1);
}
static id<MTLComputePipelineState> gllm_decode_matvec_pipe(GLLMMetalWeight* w,uint32_t quant,bool separate,GLLMDecProjection mode) {
 if(quant==GLLMDecodeQ41){
  if((w->weight_offset&3)!=0 || w->rows%4!=0)return nil;
  // Keep four rows per SIMD group for the large vocabulary projection.
  if(mode==GLLMDecQwen3Small && w->rows<=3072 && gllm_dec_q41_short!=nil)return gllm_dec_q41_short;
  return gllm_dec_q41;
 }
 if(quant==4 && !separate)return gllm_dec_q4_reference[0];
 if(quant==4 && mode!=GLLMDecDefault && (w->weight_offset&15)==0) {
  if(mode!=GLLMDecMinistral)return gllm_dec_q4_words[0];
  // Muse Glimmer's wide projections reuse the same input for adjacent
  // rows. Keep full parallelism on its narrow K/V projections.
  if((w->cols==6656 || w->rows==6656) && w->rows>256 && w->rows%2==0 && gllm_dec_q4_rows2!=nil)
   return gllm_dec_q4_rows2;
  return gllm_dec_ministral_q4;
 }
 if(quant==6 && mode==GLLMDecMinistral)return gllm_dec_ministral_q6;
 return gllm_dec_pipes[quant==4?6:(quant==6?7:8)];
}
static void gllm_decode_quantized_with_schedule(id<MTLComputeCommandEncoder> e,GLLMMetalWeight* w,uint32_t quant,id<MTLBuffer> x,id<MTLBuffer> out,int schedule) {
 gllm_decode_quantized_with_pipe(e,w,quant,x,out,schedule,gllm_decode_matvec_pipe(w,quant,true,GLLMDecDefault));
}
static void gllm_decode_quantized(id<MTLComputeCommandEncoder> e,GLLMMetalWeight* w,uint32_t quant,id<MTLBuffer> x,id<MTLBuffer> out) {
 gllm_decode_quantized_with_schedule(e,w,quant,x,out,gllm_decode_schedule());
}
static void gllm_decode_matvec(id<MTLComputeCommandEncoder> e,GLLMDecodeLayer* l,int i,id<MTLBuffer> x,id<MTLBuffer> out,int schedule,bool separate,GLLMDecProjection mode) {
 // Keep separate Q6 gate/up reductions identical to the fused Q6 kernel.
 if(l->quant[i]==6 && (i==4 || i==5))mode=GLLMDecDefault;
 gllm_decode_quantized_with_pipe(e,l->w[i],l->quant[i],x,out,schedule,gllm_decode_matvec_pipe(l->w[i],l->quant[i],separate,mode));
}
static bool gllm_decode_gate_up(id<MTLComputeCommandEncoder> e,GLLMDecodeLayer* l,id<MTLBuffer> x,id<MTLBuffer> hidden,int schedule,bool separate,GLLMDecProjection mode) {
 uint32_t quant=l->quant[4];
 if(schedule<0 || quant!=l->quant[5] || (quant!=4 && quant!=6 && quant!=8 && quant!=GLLMDecodeQ41))return false;
 GLLMMetalWeight* gate=l->w[4];GLLMMetalWeight* up=l->w[5];
 id<MTLComputePipelineState> pipe=quant==8?gllm_dec_pipes[21]:quant==6?gllm_dec_pipes[18]:(separate?gllm_dec_pipes[12]:gllm_dec_q4_reference[1]);
 if(quant==GLLMDecodeQ41){
  if(mode!=GLLMDecQwen3Small || gllm_dec_q41_gate==nil || ((gate->weight_offset|up->weight_offset)&3)!=0 || gate->rows%2!=0)return false;
  pipe=gllm_dec_q41_gate;
 }
 if(quant==4 && separate && mode!=GLLMDecDefault) {
  if(((gate->weight_offset|up->weight_offset)&15)==0)pipe=mode==GLLMDecMinistral?gllm_dec_ministral_gate:gllm_dec_q4_words[1];
  else if(mode==GLLMDecMinistral)return false; // Each view needs its own alignment check.
 }
 [e setComputePipelineState:pipe];
 [e setBuffer:gate->weights offset:gate->weight_offset atIndex:0];[e setBuffer:up->weights offset:up->weight_offset atIndex:1];
 [e setBuffer:x offset:0 atIndex:2];[e setBuffer:hidden offset:0 atIndex:3];
 uint32_t simds=gllm_decode_rows_per_group(gate,schedule);
 uint32_t rows=quant==GLLMDecodeQ41?2*simds:simds;
 uint32_t p[4]={(uint32_t)gate->rows,(uint32_t)gate->cols,(uint32_t)gate->row_bytes,rows};[e setBytes:p length:sizeof(p) atIndex:4];
 [e dispatchThreadgroups:MTLSizeMake((gate->rows+rows-1)/rows,1,1) threadsPerThreadgroup:MTLSizeMake(32*simds,1,1)];
 return true;
}
static void gllm_decode_add(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,id<MTLBuffer> update) {
 [e setComputePipelineState:gllm_dec_pipes[3]];[e setBuffer:d->x offset:0 atIndex:0];[e setBuffer:update offset:0 atIndex:1];
 uint32_t n=d->dim;[e setBytes:&n length:sizeof(n) atIndex:2];[e dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}
static void gllm_decode_post_add_norm(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,id<MTLBuffer> x,NSUInteger xOffset,
 id<MTLBuffer> proj,id<MTLBuffer> post,id<MTLBuffer> w,id<MTLBuffer> out,int rows) {
 [e setComputePipelineState:gllm_dec_pipes[GLLMDecodePostAddNorm]];
 [e setBuffer:x offset:xOffset atIndex:0];[e setBuffer:proj offset:0 atIndex:1];
 [e setBuffer:post offset:0 atIndex:2];[e setBuffer:w offset:0 atIndex:3];[e setBuffer:out offset:0 atIndex:4];
 GLLMNormParams p={(uint32_t)d->dim,d->eps};[e setBytes:&p length:sizeof(p) atIndex:5];
 [e dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}
static void gllm_decode_add_norm(id<MTLComputeCommandEncoder> e,id<MTLBuffer> x,id<MTLBuffer> proj,id<MTLBuffer> w,id<MTLBuffer> out,int n,float eps,id<MTLComputePipelineState> pipe) {
 [e setComputePipelineState:pipe];[e setBuffer:x offset:0 atIndex:0];[e setBuffer:proj offset:0 atIndex:1];
 [e setBuffer:w offset:0 atIndex:2];[e setBuffer:out offset:0 atIndex:3];
 GLLMNormParams p={(uint32_t)n,eps};[e setBytes:&p length:sizeof(p) atIndex:4];
 [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}
static void gllm_decode_rope_kv(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,id<MTLBuffer> q_in,id<MTLBuffer> q_out,id<MTLBuffer> k_in,id<MTLBuffer> k_cache,id<MTLBuffer> v_in,id<MTLBuffer> v_cache,id<MTLBuffer> sn,id<MTLBuffer> cs,int heads,int kvheads,int pairs,int pos,bool interleaved,float temperature) {
 [e setComputePipelineState:gllm_decode_kv_pipeline(d,20)];
 [e setBuffer:q_in offset:0 atIndex:0];[e setBuffer:q_out offset:0 atIndex:1];
 [e setBuffer:k_in offset:0 atIndex:2];[e setBuffer:k_cache offset:0 atIndex:3];
 [e setBuffer:v_in offset:0 atIndex:4];[e setBuffer:v_cache offset:0 atIndex:5];
 [e setBuffer:sn offset:0 atIndex:6];[e setBuffer:cs offset:0 atIndex:7];
 struct RKP { uint32_t q_elems, kv_elems, pairs, pos, interleaved; float temperature; } p = {
  (uint32_t)(heads * 128), (uint32_t)(kvheads * 128), (uint32_t)pairs, (uint32_t)pos, (uint32_t)interleaved, temperature
 };
 [e setBytes:&p length:sizeof(p) atIndex:8];
 uint32_t total = p.q_elems + p.kv_elems * 2;
 [e dispatchThreadgroups:MTLSizeMake((total + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
// Concurrent dispatch is limited to independent Q/K/V, Q/K norms and gate/up.
// Every producer/consumer boundary has an explicit buffer barrier.
static void gllm_decode_barrier(id<MTLComputeCommandEncoder> e,bool concurrent) {
 if(concurrent)[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
static void gllm_encode_littlebit_gate_up(id<MTLComputeCommandEncoder> e,GLLMLittleBitWeight* gate,GLLMLittleBitWeight* up,id<MTLBuffer> x,id<MTLBuffer> z,NSUInteger stride,id<MTLBuffer> hidden,NSUInteger batch,bool concurrent) {
 gllm_encode_littlebit_latent(e,gate,x,z,0,batch);
 gllm_encode_littlebit_latent(e,up,x,z,stride,batch);
 gllm_decode_barrier(e,concurrent);
 gllm_encode_littlebit_swiglu(e,gate,up,z,stride,hidden,batch);
}
static void gllm_encode_littlebit_matvec(id<MTLComputeCommandEncoder> e,GLLMLittleBitWeight* w,id<MTLBuffer> x,id<MTLBuffer> z,id<MTLBuffer> out,NSUInteger batch,bool concurrent) {
 gllm_encode_littlebit_latent(e,w,x,z,0,batch);
 gllm_decode_barrier(e,concurrent);
 gllm_encode_littlebit_output(e,w,z,0,out,0,batch);
}
// Shared by dense and native Gemma vocabulary selection. Producers must have
// completed before entry; concurrent encoders need the explicit merge barrier.
static void gllm_parallel_argmax(id<MTLComputeCommandEncoder> e,id<MTLBuffer> logits,id<MTLBuffer> partials,id<MTLBuffer> result,id<MTLBuffer> recent,uint32_t rows,uint32_t recent_count,float penalty,bool concurrent) {
 uint32_t parts=(rows+4095)/4096;
  [e setComputePipelineState:gllm_dec_pipes[13]];
  [e setBuffer:logits offset:0 atIndex:0];[e setBuffer:partials offset:0 atIndex:1];
  [e setBytes:&rows length:sizeof(rows) atIndex:2];[e setBuffer:recent offset:0 atIndex:3];
  [e setBytes:&recent_count length:sizeof(recent_count) atIndex:4];[e setBytes:&penalty length:sizeof(penalty) atIndex:5];
  [e dispatchThreadgroups:MTLSizeMake(parts,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
  gllm_decode_barrier(e,concurrent);
  [e setComputePipelineState:gllm_dec_pipes[14]];
  [e setBuffer:partials offset:0 atIndex:0];[e setBuffer:result offset:0 atIndex:1];
  [e setBytes:&parts length:sizeof(parts) atIndex:2];
  [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
}
// Large vocabularies use independent 4096-value reductions, then merge their
// winners. The scratch belongs to this decoder, including when weights are shared.
static void gllm_decode_argmax(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,uint32_t recent_count,float penalty,bool concurrent) {
 const char* setting=getenv("GOPHERLLM_METAL_DENSE_PARALLEL_ARGMAX");
 uint32_t rows=d->outputWeight->rows;
 if(rows>=16384 && (setting==NULL || strcmp(setting,"0")!=0)) {
  gllm_parallel_argmax(e,d->logits,d->argmaxPartials,d->argmax,d->recent,rows,recent_count,penalty,concurrent);
 } else {
  GLLMMetalWeight output=*d->outputWeight;output.recent=d->recent;
  gllm_metal_encode_argmax_to(e,&output,d->logits,0,d->argmax,0,recent_count,penalty);
 }
}
// One group per Q/K head preserves the four SIMD reductions of the 128-wide
// RMS norm. The rotated K and V are written into the current cache row.
static void gllm_decode_norm_rope_kv(id<MTLComputeCommandEncoder> e,GLLMDecoder* d,GLLMDecodeLayer* l,int pairs,int pos,bool interleaved,float temperature) {
 [e setComputePipelineState:gllm_decode_kv_pipeline(d,22)];
 [e setBuffer:d->q offset:0 atIndex:0];[e setBuffer:d->qr offset:0 atIndex:1];
 [e setBuffer:d->k offset:0 atIndex:2];[e setBuffer:l->k offset:0 atIndex:3];
 [e setBuffer:d->v offset:0 atIndex:4];[e setBuffer:l->v offset:0 atIndex:5];
 [e setBuffer:d->sn offset:0 atIndex:6];[e setBuffer:d->cs offset:0 atIndex:7];
 uint32_t mask=(l->qNorm!=nil?1u:0u)|(l->kNorm!=nil?2u:0u);
 struct { uint32_t heads,kvheads,pairs,pos,interleaved,normMask; float temperature,eps; } p = {
  d->heads,d->kvheads,pairs,pos,interleaved,mask,temperature,d->eps
 };
 [e setBytes:&p length:sizeof(p) atIndex:8];
 [e setBuffer:l->qNorm ?: d->q offset:0 atIndex:9];
 [e setBuffer:l->kNorm ?: d->k offset:0 atIndex:10];
 [e dispatchThreadgroups:MTLSizeMake(d->heads+2*d->kvheads,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
// Ministral 14B and Mistral Small 24B share the same attention geometry
// but have different FFN widths. Match the complete shape for projections.
static bool gllm_ministral_kernel_shape(GLLMDecoder* d) {
 // MiniCPM5 and Muse both benefit from the independent accumulators
 // and packed Q4 headers on Apple Silicon. Keep other shapes unchanged.
 if(d->heads==32 && d->kvheads==2) {
  if(d->dim==2048 && d->layers==28 && d->hidden==8192 && d->expertScratch!=NULL)return true;
  if(d->dim==6656 && d->layers==52 && d->hidden==19968 && d->layer[0].postAttention!=nil)return true;
 }
 if(d->heads!=32 || d->kvheads!=8)return false;
 return (d->dim==3072 && d->layers==26 && d->hidden==9216) ||
        (d->dim==5120 && d->layers==40 && (d->hidden==16384 || d->hidden==32768));
}
static bool gllm_decode_split_sum(void) {
 const char* setting=getenv("GOPHERLLM_METAL_DENSE_Q4_SPLIT_SUM");
 return setting==NULL || strcmp(setting,"0")!=0;
}
static GLLMDecProjection gllm_decode_projection(GLLMDecoder* d,int schedule,bool separate) {
 const char* setting=getenv("GOPHERLLM_METAL_DENSE_Q4_WORD_HEADER");
 bool words=gllm_dec_q4_words[0]!=nil && gllm_dec_q4_words[1]!=nil && (setting==NULL || strcmp(setting,"0")!=0);
 GLLMDecProjection projection=words?GLLMDecWords:GLLMDecDefault;
 setting=getenv("GOPHERLLM_METAL_MINISTRAL_DECODE");
 bool ministral_enabled=(setting==NULL || !*setting)?gllm_ministral_kernel_shape(d):strcmp(setting,"1")==0;
 if(ministral_enabled && schedule>=0 && separate && words && d->littleBitZ==nil &&
    gllm_dec_ministral_q4!=nil && gllm_dec_ministral_gate!=nil && gllm_dec_ministral_q6!=nil)
  projection=GLLMDecMinistral;
 return projection;
}
// Share the graph default with auto-tuning. An explicit schedule (including
// the legacy path) always takes precedence over a shape-specific default.
static int gllm_decode_model_schedule(GLLMDecoder* d,int schedule,bool separate,GLLMDecProjection* mode) {
 GLLMDecProjection projection=gllm_decode_projection(d,schedule,separate);
 if(schedule>=0 && d->outputQuant==GLLMDecodeQ41 && d->layer[0].quant[0]==GLLMDecodeQ41){
  const char* setting=getenv("GOPHERLLM_METAL_QWEN3_DECODE");
  bool small=d->dim==1024 && d->hidden==3072 && d->heads==16 && d->kvheads==8 && d->layers==28;
  if((setting==NULL || !*setting)?small:strcmp(setting,"1")==0)projection=GLLMDecQwen3Small;
 }
 if(mode!=NULL)*mode=projection;
 if(schedule!=0)return schedule;
 if(projection==GLLMDecQwen3Small)return 2;
 if(projection==GLLMDecMinistral && (d->outputQuant==6 || (d->dim==6656 && gllm_dec_q4_rows2!=nil)))return 2;
 return 4;
}
static int gllm_decode_default_rows(void* ptr) {
 return gllm_decode_model_schedule((GLLMDecoder*)ptr,0,gllm_decode_split_sum(),NULL);
}
static bool gllm_decode_step(void* ptr,const float* input,const float* sn,const float* cs,int pairs,int pos,bool interleaved,float temperature,float* residual,float* output,float* logits,const uint32_t* recent,uint32_t recent_count,float penalty,uint32_t* next) {
 @autoreleasepool {
 GLLMDecoder* d=ptr;
 if((logits!=NULL || next!=NULL) && d->outputWeight==NULL)return false;
 bool need_output=output!=NULL || logits!=NULL || next!=NULL;
 bool cache_only=!need_output && residual==NULL;
 if(next!=NULL && recent_count>0)memcpy([d->recent contents],recent,recent_count*sizeof(uint32_t));
 memcpy([d->x contents],input,d->dim*sizeof(float));memcpy([d->sn contents],sn,pairs*sizeof(float));memcpy([d->cs contents],cs,pairs*sizeof(float));
 // Keep one schedule for the submission instead of reading environment
 // overrides for every projection in every decoder layer.
 int schedule=gllm_decode_schedule();
 const char* setting=getenv("GOPHERLLM_METAL_DENSE_CONCURRENT");
 bool concurrent=setting==NULL || strcmp(setting,"0")!=0;
 setting=getenv("GOPHERLLM_METAL_DENSE_FUSED_GATE");
 bool fused_gate=setting==NULL || strcmp(setting,"0")!=0;
 setting=getenv("GOPHERLLM_METAL_DENSE_FUSED_ATTENTION");
 bool fused_attention=setting==NULL || strcmp(setting,"0")!=0;
 const char* paired_setting=getenv("GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION");
 bool force_paired=paired_setting!=NULL && strcmp(paired_setting,"1")==0;
 bool gqa32x8=d->heads==32 && d->kvheads==8;
 bool paired_attention=gllm_decode_kv_pipeline(d,GLLMDecodePairedAttention)!=nil && (d->heads/d->kvheads)%2==0 &&
  (force_paired || (gqa32x8 && (paired_setting==NULL || strcmp(paired_setting,"0")!=0)));
 setting=getenv("GOPHERLLM_METAL_DENSE_WIDE_ATTENTION");
 bool force_wide=setting!=NULL && strcmp(setting,"1")==0;
 // At long spans the wider split reduces partial writes and merge work.
 id<MTLComputePipelineState> wide_pipe=d->halfKV?gllm_dec_half_wide_attention:gllm_dec_wide_attention;
 bool ministral14=d->dim==5120 && d->layers==40;
 bool ministral3=d->dim==3072 && d->layers==26;
 bool littlebit_qwen3=d->littleBitZ!=nil && !d->halfKV && d->dim==4096 && d->hidden==12288 && d->layers==36;
 const char* single_setting=getenv("GOPHERLLM_METAL_DENSE_SINGLE_ATTENTION_TILE");
 bool force_single=single_setting!=NULL && strcmp(single_setting,"1")==0;
 bool single_attention_tile=force_single || (gqa32x8 && (ministral3 || ministral14) &&
  (single_setting==NULL || strcmp(single_setting,"0")!=0));
 bool wide_shape=gqa32x8 && (d->littleBitZ!=nil?littlebit_qwen3:(d->dim==3072 || ministral14));
 uint32_t wide_start=ministral14 && !d->halfKV?6144:8192;
 bool wide_attention=wide_pipe!=nil &&
  (force_wide || (wide_shape && (setting==NULL || strcmp(setting,"0")!=0)));
 setting=getenv("GOPHERLLM_METAL_DENSE_MID_ATTENTION");
 bool force_mid=setting!=NULL && strcmp(setting,"1")==0;
 bool force_128=d->halfKV && setting!=NULL && strcmp(setting,"128")==0;
 bool mid_shape=gqa32x8 && (d->littleBitZ!=nil?littlebit_qwen3:(d->dim==3072 || ministral14)) &&
  (setting==NULL || strcmp(setting,"0")!=0);
 id<MTLComputePipelineState> mid_pipe=d->halfKV?gllm_dec_half_mid_attention:gllm_dec_mid_attention;
 id<MTLComputePipelineState> medium_pipe=d->halfKV?gllm_dec_half_attention128:nil;
 // LittleBit gained at 4096 positions in the checkpoint sweep. At
 // shorter spans the original tiles already keep the GPU busy.
 // Both KV formats benefit from paired 64-position tiles on 14B.
 uint32_t mid_start=littlebit_qwen3?4096:((ministral14 || d->halfKV)?2560:1536);
 uint32_t mid_end=ministral14?4607:4352;
 bool separate=gllm_decode_split_sum();
 GLLMDecProjection projection;
 schedule=gllm_decode_model_schedule(d,schedule,separate,&projection);
 setting=getenv("GOPHERLLM_METAL_DENSE_PARALLEL_MAX");
 bool parallel_max=gllm_dec_parallel_max!=nil && (setting==NULL || strcmp(setting,"0")!=0);
 setting=getenv("GOPHERLLM_METAL_DENSE_FUSED_RESIDUAL_NORM");
 bool fused_norm=setting==NULL || strcmp(setting,"0")!=0;
 setting=getenv("GOPHERLLM_METAL_DENSE_FUSED_ROPE_KV");
 bool fused_rope_kv=setting==NULL || strcmp(setting,"0")!=0;
 // The compact Q4_1 and Ministral schedules already submit early.
 // Extend this to full steps on other deep decoders. Cache-only steps
 // and small fixtures stay in one command buffer.
 setting=getenv("GOPHERLLM_METAL_DENSE_OVERLAP");
 bool overlap=setting==NULL || strcmp(setting,"0")!=0;
 int split=-1;
 if(logits!=NULL || next!=NULL){
  if(projection==GLLMDecQwen3Small)split=3;
  else if((projection==GLLMDecMinistral && d->outputQuant==6) || (overlap && d->layers>=8))split=1;
 }
 setting=getenv("GOPHERLLM_METAL_DENSE_UNROLL");
 bool unroll=projection==GLLMDecQwen3Small || setting==NULL || strcmp(setting,"0")!=0;
 id<MTLComputePipelineState> norm_pipe=nil;
 if(unroll && d->dim%256==0 && d->dim/256<sizeof(gllm_dec_fixed_norm)/sizeof(gllm_dec_fixed_norm[0]))
  norm_pipe=gllm_dec_fixed_norm[d->dim/256];
 if(norm_pipe==nil)norm_pipe=gllm_dec_pipes[19];
 id<MTLCommandBuffer> first=nil;
 id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
 id<MTLComputeCommandEncoder> e=[cb computeCommandEncoderWithDispatchType:concurrent?MTLDispatchTypeConcurrent:MTLDispatchTypeSerial];
 if(e==nil)return false;
 if(fused_norm) {
  gllm_decode_norm(e,d->x,d->layer[0].norm,d->xn,d->dim,1,d->eps);
  gllm_decode_barrier(e,concurrent);
 }
 for(int layer=0;layer<d->layers;layer++) {
  // Submit enough layers to overlap GPU work with encoding the rest.
  // Both submissions use the same queue and tracked buffers.
  if(layer==split) {
   [e endEncoding];[cb commit];first=cb;
   cb=gllm_metal_new_command_buffer();
   e=[cb computeCommandEncoderWithDispatchType:concurrent?MTLDispatchTypeConcurrent:MTLDispatchTypeSerial];
   if(e==nil){[first waitUntilCompleted];return false;}
  }
  GLLMDecodeLayer* l=&d->layer[layer];
  if(!fused_norm) {
   gllm_decode_norm(e,d->x,l->norm,d->xn,d->dim,1,d->eps);
   gllm_decode_barrier(e,concurrent);
  }
  bool littleBit=l->littleBit[0]!=NULL;
  // Only the final layer's new K/V row can affect later positions when the
  // caller discards the token's output.
  bool cache_tail=cache_only && fused_rope_kv && layer==d->layers-1 && !littleBit && l->kNorm==nil;
  if(littleBit) {
   id<MTLBuffer> qkv[3]={d->q,d->k,d->v};
   for(int i=0;i<3;i++)gllm_encode_littlebit_latent(e,l->littleBit[i],d->xn,d->littleBitZ,i*d->littleBitStride,1);
   gllm_decode_barrier(e,concurrent);
   for(int i=0;i<3;i++)gllm_encode_littlebit_output(e,l->littleBit[i],d->littleBitZ,i*d->littleBitStride,qkv[i],0,1);
  } else {
   if(l->attentionGate!=NULL && !cache_tail)
    gllm_decode_quantized_with_pipe(e,l->attentionGate,l->gateQuant,d->xn,d->gate,schedule,
     gllm_decode_matvec_pipe(l->attentionGate,l->gateQuant,separate,projection));
   if(!cache_tail)gllm_decode_matvec(e,l,0,d->xn,d->q,schedule,separate,projection);
   gllm_decode_matvec(e,l,1,d->xn,d->k,schedule,separate,projection);
   gllm_decode_matvec(e,l,2,d->xn,d->v,schedule,separate,projection);
  }
  gllm_decode_barrier(e,concurrent);
  int layerPairs=l->noRoPE?0:pairs;
  if(cache_tail) {
   gllm_decode_rope_kv(e,d,d->q,d->qr,d->k,l->k,d->v,l->v,d->sn,d->cs,0,d->kvheads,layerPairs,pos,interleaved,1);
   break;
  }
  uint32_t stride=d->kvheads*128;
  id<MTLBuffer> q=d->qr;
  if(fused_rope_kv && (l->qNorm!=nil || l->kNorm!=nil)) {
   gllm_decode_norm_rope_kv(e,d,l,layerPairs,pos,interleaved,temperature);
  } else {
   q=d->q;id<MTLBuffer> k=d->k;
   if(l->qNorm!=nil){gllm_decode_norm(e,q,l->qNorm,d->qr,128,d->heads,d->eps);q=d->qr;}
   if(l->kNorm!=nil){gllm_decode_norm(e,k,l->kNorm,d->kr,128,d->kvheads,d->eps);k=d->kr;}
   if(l->qNorm!=nil || l->kNorm!=nil)gllm_decode_barrier(e,concurrent);
   // RoPE reads both members of a pair; rotate into the unused Q buffer.
   id<MTLBuffer> rotatedQ=q==d->q?d->qr:d->q;
   if(fused_rope_kv) {
    gllm_decode_rope_kv(e,d,q,rotatedQ,k,l->k,d->v,l->v,d->sn,d->cs,d->heads,d->kvheads,layerPairs,pos,interleaved,temperature);
   } else {
    for(int isK=0;isK<2;isK++) {
     uint32_t heads=isK?d->kvheads:d->heads;
     GLLMRopeParams p={heads,128,(uint32_t)layerPairs,isK?(uint32_t)pos:0,isK?heads*128:0,(uint32_t)interleaved,isK?1.0f:temperature};
     [e setComputePipelineState:isK?gllm_decode_kv_pipeline(d,1):gllm_dec_pipes[1]];[e setBuffer:isK?k:q offset:0 atIndex:0];
     [e setBuffer:isK?l->k:rotatedQ offset:0 atIndex:1];
     [e setBuffer:d->sn offset:0 atIndex:2];[e setBuffer:d->cs offset:0 atIndex:3];[e setBytes:&p length:sizeof(p) atIndex:4];
     [e dispatchThreadgroups:MTLSizeMake((heads*128+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }
    uint32_t position=pos;
    [e setComputePipelineState:gllm_decode_kv_pipeline(d,2)];[e setBuffer:d->v offset:0 atIndex:0];[e setBuffer:l->v offset:0 atIndex:1];
    [e setBytes:&stride length:sizeof(stride) atIndex:2];[e setBytes:&position length:sizeof(position) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((stride+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
   }
   q=rotatedQ;
  }
  gllm_decode_barrier(e,concurrent);
  uint32_t start=l->window>0 && pos>l->window?pos-l->window:0;
  uint32_t chunks=(pos-start+32)/32;
  GLLMAttentionParams ap={(uint32_t)d->heads,(uint32_t)d->kvheads,128,stride,(uint32_t)pos,start,chunks,d->scale};
  id<MTLComputePipelineState> short_pipe=gllm_decode_kv_pipeline(d,chunks<=4?15:(chunks<=8?16:17));
  if(unroll && !d->halfKV && chunks<=8){
   id<MTLComputePipelineState> small=gllm_dec_unrolled_attention[chunks<=4?0:1];
   if(small!=nil)short_pipe=small;
  }
  uint32_t threads=chunks<=4?128:(chunks<=8?256:512);
  // One SIMD group already has the complete weighted sum and denominator.
  if(chunks==1 && single_attention_tile) {
   id<MTLComputePipelineState> single_pipe=gllm_decode_kv_pipeline(d,GLLMDecodeSingleAttention);
   if(unroll && !d->halfKV && gllm_dec_unrolled_single!=nil)single_pipe=gllm_dec_unrolled_single;
   if(single_pipe!=nil){short_pipe=single_pipe;threads=32;}
  }
  if(fused_attention && chunks<=16 && short_pipe!=nil && (chunks<=8 || [short_pipe maxTotalThreadsPerThreadgroup]>=512)) {
   [e setComputePipelineState:short_pipe];
   [e setBuffer:q offset:0 atIndex:0];[e setBuffer:l->k offset:0 atIndex:1];[e setBuffer:l->v offset:0 atIndex:2];
   [e setBuffer:d->attn offset:0 atIndex:3];[e setBytes:&ap length:sizeof(ap) atIndex:4];
   [e dispatchThreadgroups:MTLSizeMake(d->heads,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
  } else {
   bool paired=paired_attention && chunks>(force_paired?16:128);
   uint32_t visible=pos-start+1;
   id<MTLComputePipelineState> split_pipe;
   if(paired && wide_attention && (force_wide || (!force_mid && !force_128 && visible>=wide_start))) {
    chunks=(visible+GLLMDecodeWideAttentionSpan-1)/GLLMDecodeWideAttentionSpan;
    split_pipe=wide_pipe;
   } else if(!littleBit && paired_attention && medium_pipe!=nil &&
             (force_128 || (!force_mid && mid_shape && visible>=4608 && visible<wide_start))) {
    chunks=(visible+GLLMDecodeAttentionSpan128-1)/GLLMDecodeAttentionSpan128;
    split_pipe=medium_pipe;
    paired=true;
   } else if(paired_attention && mid_pipe!=nil &&
             (force_mid || (mid_shape && visible>=mid_start && visible<=mid_end))) {
    // At medium spans, 64 rows per tile reduce dispatch and merge work
    // while leaving enough SIMD groups active for the 32:8 geometry.
    chunks=(visible+GLLMDecodeMidAttentionSpan-1)/GLLMDecodeMidAttentionSpan;
    split_pipe=mid_pipe;
    paired=true;
   } else {
    split_pipe=gllm_decode_kv_pipeline(d,paired?GLLMDecodePairedAttention:4);
   }
   ap.chunks=chunks;
   uint32_t jobs=(paired?d->heads/2:d->heads)*chunks;
   [e setComputePipelineState:split_pipe];
   [e setBuffer:q offset:0 atIndex:0];[e setBuffer:l->k offset:0 atIndex:1];[e setBuffer:l->v offset:0 atIndex:2];[e setBuffer:d->partial offset:0 atIndex:3];[e setBytes:&ap length:sizeof(ap) atIndex:4];
   [e dispatchThreadgroups:MTLSizeMake((jobs+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
   gllm_decode_barrier(e,concurrent);
   [e setComputePipelineState:parallel_max && chunks>=32 ? gllm_dec_parallel_max : gllm_dec_pipes[5]];
   [e setBuffer:d->partial offset:0 atIndex:0];[e setBuffer:d->attn offset:0 atIndex:1];[e setBytes:&ap length:sizeof(ap) atIndex:2];
   [e dispatchThreadgroups:MTLSizeMake(d->heads,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
  }
  gllm_decode_barrier(e,concurrent);
  if(l->attentionGate!=NULL) {
   gllm_decode_attention_gate(e,d->attn,d->gate,0,d->heads,1);
   gllm_decode_barrier(e,concurrent);
  }
  if(littleBit)gllm_encode_littlebit_matvec(e,l->littleBit[3],d->attn,d->littleBitZ,d->proj,1,concurrent);
  else gllm_decode_matvec(e,l,3,d->attn,d->proj,schedule,separate,projection);
  gllm_decode_barrier(e,concurrent);
  if(fused_norm) {
   if(l->postAttention!=nil)gllm_decode_post_add_norm(e,d,d->x,0,d->proj,l->postAttention,l->ffnNorm,d->xn,1);
   else gllm_decode_add_norm(e,d->x,d->proj,l->ffnNorm,d->xn,d->dim,d->eps,norm_pipe);
   gllm_decode_barrier(e,concurrent);
  } else {
   if(l->postAttention!=nil) {
    gllm_decode_norm(e,d->proj,l->postAttention,d->up,d->dim,1,1e-8f);
    gllm_decode_barrier(e,concurrent);
   }
   gllm_decode_add(e,d,l->postAttention!=nil?d->up:d->proj);
   gllm_decode_barrier(e,concurrent);
   gllm_decode_norm(e,d->x,l->ffnNorm,d->xn,d->dim,1,d->eps);
   gllm_decode_barrier(e,concurrent);
  }
  if(littleBit) {
   gllm_encode_littlebit_gate_up(e,l->littleBit[4],l->littleBit[5],d->xn,d->littleBitZ,d->littleBitStride,d->hid,1,concurrent);
  } else if(!fused_gate || !gllm_decode_gate_up(e,l,d->xn,d->hid,schedule,separate,projection)) {
   gllm_decode_matvec(e,l,4,d->xn,d->gate,schedule,separate,projection);gllm_decode_matvec(e,l,5,d->xn,d->up,schedule,separate,projection);
   gllm_decode_barrier(e,concurrent);
   gllm_metal_encode_silu(e,d->gate,d->up,d->hid,l->w[4]->rows);
  }
  gllm_decode_barrier(e,concurrent);
  if(littleBit)gllm_encode_littlebit_matvec(e,l->littleBit[6],d->hid,d->littleBitZ,d->proj,1,concurrent);
  else gllm_decode_matvec(e,l,6,d->hid,d->proj,schedule,separate,projection);
  gllm_decode_barrier(e,concurrent);
  if(l->moe!=NULL && !gllm_decode_experts(e,d,l,d->xn,d->proj,1)) {
   [e endEncoding];[first waitUntilCompleted];return false;
  }
  if(fused_norm) {
   id<MTLBuffer> nextNorm=layer+1<d->layers?d->layer[layer+1].norm:d->outputNorm;
   if(l->postFFN!=nil)gllm_decode_post_add_norm(e,d,d->x,0,d->proj,l->postFFN,nextNorm,d->xn,1);
   else gllm_decode_add_norm(e,d->x,d->proj,nextNorm,d->xn,d->dim,d->eps,norm_pipe);
   gllm_decode_barrier(e,concurrent);
  } else {
   if(l->postFFN!=nil) {
    gllm_decode_norm(e,d->proj,l->postFFN,d->up,d->dim,1,1e-8f);
    gllm_decode_barrier(e,concurrent);
   }
   gllm_decode_add(e,d,l->postFFN!=nil?d->up:d->proj);
   gllm_decode_barrier(e,concurrent);
  }
 }
 if(!fused_norm && need_output)gllm_decode_norm(e,d->x,d->outputNorm,d->xn,d->dim,1,d->eps);
 if(logits!=NULL || next!=NULL) {
  gllm_decode_barrier(e,concurrent);
  if(d->outputQuant==16) {
   if(!gllm_metal_encode_bf16_head(e,d->outputWeight,d->xn,d->logits)){
    [e endEncoding];[first waitUntilCompleted];return false;
   }
  } else {
   gllm_decode_quantized_with_pipe(e,d->outputWeight,d->outputQuant,d->xn,d->logits,schedule,gllm_decode_matvec_pipe(d->outputWeight,d->outputQuant,separate,projection));
  }
 }
 if(next!=NULL) {
  gllm_decode_barrier(e,concurrent);
  gllm_decode_argmax(e,d,recent_count,penalty,concurrent);
 }
 [e endEncoding];[cb commit];[cb waitUntilCompleted];
 if(first!=nil && [first status]!=MTLCommandBufferStatusCompleted){
  [first waitUntilCompleted];
  if([first status]!=MTLCommandBufferStatusCompleted){gllm_set_error(@"first decode submission failed",[first error]);return false;}
 }
 if([cb status]!=MTLCommandBufferStatusCompleted){gllm_set_error(@"dense decode command failed",[cb error]);return false;}
 if(next!=NULL) {
  GLLMArgmaxResult result;memcpy(&result,[d->argmax contents],sizeof(result));
  if(result.index>=(uint32_t)d->outputWeight->rows)return false;*next=result.index;
 }
 if(logits!=NULL)memcpy(logits,[d->logits contents],d->outputWeight->rows*sizeof(float));
 if(residual!=NULL)memcpy(residual,[d->x contents],d->dim*sizeof(float));
 if(output!=NULL)memcpy(output,[d->xn contents],d->dim*sizeof(float));
 return true;
 }
}

// Bounded attention projections reuse the prepared decoder weights and the
// serialized prefill workspace. CPU RoPE/attention keep the public KV authoritative.
static bool gllm_decode_project(void* ptr,int layer,int matrix,const float* x,float* out,int batch) {
 @autoreleasepool {
 GLLMDecoder* d=ptr;
 if(d==NULL || layer<0 || layer>=d->layers || matrix<0 || matrix>3 || batch<16 || batch>256)return false;
 GLLMDecodeLayer* l=&d->layer[layer];GLLMMetalWeight* w=l->w[matrix];
 @synchronized(gllm_queue) {
  NSUInteger inBytes=(NSUInteger)batch*w->cols*sizeof(float),outBytes=(NSUInteger)batch*w->rows*sizeof(float);
  if(!gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.x,inBytes) || !gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.out,outBytes))return false;
  memcpy([gllm_batch_workspace.x contents],x,inBytes);
  id<MTLCommandBuffer> cb=gllm_metal_new_command_buffer();
  id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
  gllm_metal_encode_quantized_to(e,w,l->quant[matrix],gllm_batch_workspace.x,gllm_batch_workspace.out,batch,4);
  [e endEncoding];[cb commit];[cb waitUntilCompleted];
  bool ok=[cb status]==MTLCommandBufferStatusCompleted;
  if(ok)memcpy(out,[gllm_batch_workspace.out contents],outBytes);
  return ok;
 }
 }
}
