//go:build darwin && cgo && metal

package metal

/*
#cgo CFLAGS: -x objective-c
#cgo LDFLAGS: -framework Foundation -framework Metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <mach/mach.h>

typedef struct {
	id<MTLBuffer> weights;
	id<MTLBuffer> x;
	id<MTLBuffer> out;
	id<MTLBuffer> argmax;
	id<MTLBuffer> recent;
	int rows;
	int cols;
	int row_bytes;
	NSUInteger weight_offset;
	uint32_t packed_bits;
} GLLMMetalWeight;

typedef struct {
	uint32_t rows;
	uint32_t cols;
	uint32_t row_bytes;
	uint32_t n_blocks;
	uint32_t rows_per_group;
	uint32_t batch;
} GLLMMetalParams;

typedef struct {
	float value;
	uint32_t index;
} GLLMArgmaxResult;

enum {
	GLLM_REPEAT_WINDOW = 64,
	// Exact multi-position verification only needs a short draft window. Keeping
	// the GPU workspace bounded avoids retaining a second vocabulary-sized slab
	// for arbitrary caller-provided batches.
	// Keep in sync with gopherllm.metalBatchArgmaxMaxTokens.
	GLLM_BATCH_ARGMAX_MAX_TOKENS = 8,
	// Keep the shared workspace bounded even when callers invoke the exported
	// ForwardBatchInto with an arbitrarily large custom slice. The runtime's
	// production prefill candidates already top out at 256; larger batches
	// safely fall back to the established CPU path.
	GLLM_BATCH_FFN_MAX_TOKENS = 256,
	// Qwen hybrid prefill retains at most 32 positions per recurrent chunk.
	GLLM_BATCH_PROJECTION_MAX_TOKENS = 32,
};

// One reusable workspace serves all transformer layers. Retaining batch
// buffers on every Gate/Up/Down descriptor would multiply prompt scratch by
// the layer count (hundreds of MiB for Ministral); the FFN command buffer is
// synchronous, so one workspace is sufficient.
typedef struct {
	id<MTLBuffer> x;
	id<MTLBuffer> gate;
	id<MTLBuffer> up;
	id<MTLBuffer> hidden;
	id<MTLBuffer> out;
	id<MTLBuffer> argmax;
	id<MTLBuffer> argmaxPartials;
	id<MTLBuffer> q;
	id<MTLBuffer> k;
	id<MTLBuffer> v;
	id<MTLBuffer> attnOut;
	id<MTLBuffer> attnPartial;
	id<MTLBuffer> recent;
} GLLMMetalBatchWorkspace;

static id<MTLDevice> gllm_device = nil;
static id<MTLCommandQueue> gllm_queue = nil;
static id<MTLComputePipelineState> gllm_q4k_pipeline = nil;
static id<MTLComputePipelineState> gllm_q5k_pipeline = nil;
static id<MTLComputePipelineState> gllm_q5k_vector = nil;
static id<MTLComputePipelineState> gllm_q6k_pipeline = nil;
static id<MTLComputePipelineState> gllm_silu_pipeline = nil;
static id<MTLComputePipelineState> gllm_argmax_pipeline = nil;
static GLLMMetalBatchWorkspace gllm_batch_workspace = {0};
static char gllm_error[1024];

static bool gllm_process_memory(uint64_t* resident, uint64_t* footprint, uint64_t* faults, uint64_t* pageins) {
	task_vm_info_data_t vm = {0};
	mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
	if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) != KERN_SUCCESS) return false;
	task_events_info_data_t events = {0};
	count = TASK_EVENTS_INFO_COUNT;
	if (task_info(mach_task_self(), TASK_EVENTS_INFO, (task_info_t)&events, &count) != KERN_SUCCESS) return false;
	*resident = vm.resident_size;
	*footprint = vm.phys_footprint;
	*faults = events.faults;
	*pageins = events.pageins;
	return true;
}

// Retained shared activation bytes, excluding model weights and driver overhead.
static NSUInteger gllm_batch_scratch_bytes(void) {
	@synchronized(gllm_queue) {
		GLLMMetalBatchWorkspace* b = &gllm_batch_workspace;
		return [b->x length] + [b->gate length] + [b->up length] + [b->hidden length] + [b->out length] + [b->argmax length] + [b->argmaxPartials length] +
			[b->q length] + [b->k length] + [b->v length] + [b->attnOut length] + [b->attnPartial length] + [b->recent length];
	}
	return 0;
}

static void gllm_set_error(NSString* prefix, NSError* error) {
	const char* p = prefix ? [prefix UTF8String] : "Metal error";
	const char* e = error ? [[error localizedDescription] UTF8String] : "";
	snprintf(gllm_error, sizeof(gllm_error), "%s%s%s", p, e[0] ? ": " : "", e);
}

static const char* gllm_q4k_source =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Params { uint rows; uint cols; uint row_bytes; uint n_blocks; uint rows_per_group; uint batch; };\n"
"kernel void gllm_q4k_matvec(\n"
"    const device uchar* data [[buffer(0)]],\n"
"    const device float* x [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant Params& p [[buffer(3)]],\n"
"    uint2 group [[threadgroup_position_in_grid]],\n"
"    uint sg [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"  uint row_half = lane >> 4;\n"
"  uint sublane = lane & 15;\n"
"  uint row = group.x * p.rows_per_group + sg * 2 + row_half;\n"
"  if (row >= p.rows) { return; }\n"
"  const device float* x_batch = x + group.y * p.cols;\n"
"  device float* out_batch = out + group.y * p.rows;\n"
"  const device uchar* row_base = data + row * p.row_bytes;\n"
"  float sum = 0.0f;\n"
"  for (uint b = sublane; b < p.n_blocks; b += 16) {\n"
"    const device uchar* block = row_base + b * 144;\n"
"    ushort db = ushort(block[0]) | (ushort(block[1]) << 8);\n"
"    ushort dmb = ushort(block[2]) | (ushort(block[3]) << 8);\n"
"    float d = float(as_type<half>(db));\n"
"    float dmin = float(as_type<half>(dmb));\n"
"    const device uchar* scales = block + 4;\n"
"    const device uchar* q = block + 16;\n"
"    uint xoff = b * 256;\n"
"    #pragma unroll\n"
"    for (uint step = 0; step < 4; ++step) {\n"
"      uint is = step * 2;\n"
"      uint sc1, m1, sc2, m2;\n"
"      if (is < 4) {\n"
"        sc1 = uint(scales[is] & 63);\n"
"        m1 = uint(scales[is + 4] & 63);\n"
"        sc2 = uint(scales[is + 1] & 63);\n"
"        m2 = uint(scales[is + 5] & 63);\n"
"      } else {\n"
"        sc1 = uint(scales[is + 4] & 15) | (uint(scales[is - 4] >> 6) << 4);\n"
"        m1 = uint(scales[is + 4] >> 4) | (uint(scales[is] >> 6) << 4);\n"
"        sc2 = uint(scales[is + 5] & 15) | (uint(scales[is - 3] >> 6) << 4);\n"
"        m2 = uint(scales[is + 5] >> 4) | (uint(scales[is + 1] >> 6) << 4);\n"
"      }\n"
"      const device uchar* qsub = q + step * 32;\n"
"      uint y = xoff + step * 64;\n"
"      float qd1 = 0.0f, qd2 = 0.0f, xs1 = 0.0f, xs2 = 0.0f;\n"
"      #pragma unroll(32)\n"
"      for (uint l = 0; l < 32; ++l) {\n"
"        uchar packed = qsub[l];\n"
"        float xv1 = x_batch[y + l];\n"
"        float xv2 = x_batch[y + 32 + l];\n"
"        qd1 += float(packed & 15) * xv1;\n"
"        qd2 += float(packed >> 4) * xv2;\n"
"        xs1 += xv1;\n"
"        xs2 += xv2;\n"
"      }\n"
"      sum += d * (float(sc1) * qd1 + float(sc2) * qd2)\n"
"           - dmin * (float(m1) * xs1 + float(m2) * xs2);\n"
"    }\n"
"  }\n"
"  for (ushort offset = 8; offset > 0; offset >>= 1) {\n"
"    sum += simd_shuffle_xor(sum, offset);\n"
"  }\n"
"  if (sublane == 0) { out_batch[row] = sum; }\n"
"}\n"
"kernel void gllm_silu_mul(\n"
"    const device float* gate [[buffer(0)]],\n"
"    const device float* up [[buffer(1)]],\n"
"    device float* hidden [[buffer(2)]],\n"
"    constant uint& n [[buffer(3)]],\n"
"    uint i [[thread_position_in_grid]]) {\n"
"  if (i < n) {\n"
"    float g = gate[i];\n"
"    hidden[i] = (g / (1.0f + precise::exp(-g))) * up[i];\n"
"  }\n"
"}\n";

static const char* gllm_q6k_source =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Params { uint rows; uint cols; uint row_bytes; uint n_blocks; uint rows_per_group; uint batch; };\n"
"static inline int gllm_i8(uchar v) {\n"
"  int x = int(v);\n"
"  return x >= 128 ? x - 256 : x;\n"
"}\n"
"kernel void gllm_q6k_matvec(\n"
"    const device uchar* data [[buffer(0)]],\n"
"    const device float* x [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant Params& p [[buffer(3)]],\n"
"    uint2 group [[threadgroup_position_in_grid]],\n"
"    uint sg [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"  uint row_half = lane >> 4;\n"
"  uint sublane = lane & 15;\n"
"  uint row = group.x * p.rows_per_group + sg * 2 + row_half;\n"
"  if (row >= p.rows) { return; }\n"
"  const device float* x_batch = x + group.y * p.cols;\n"
"  device float* out_batch = out + group.y * p.rows;\n"
"  const device uchar* row_base = data + row * p.row_bytes;\n"
"  float sum = 0.0f;\n"
"  for (uint b = sublane; b < p.n_blocks; b += 16) {\n"
"    const device uchar* block = row_base + b * 210;\n"
"    const device uchar* ql = block;\n"
"    const device uchar* qh = block + 128;\n"
"    const device uchar* sc = block + 192;\n"
"    ushort db = ushort(block[208]) | (ushort(block[209]) << 8);\n"
"    float d = float(as_type<half>(db));\n"
"    uint xoff = b * 256;\n"
"    #pragma unroll\n"
"    for (uint step = 0; step < 2; ++step) {\n"
"      const device uchar* ql_sub = ql + step * 64;\n"
"      const device uchar* qh_sub = qh + step * 32;\n"
"      const device uchar* sc_sub = sc + step * 8;\n"
"      uint y = xoff + step * 128;\n"
"      float dsc0 = d * float(gllm_i8(sc_sub[0]));\n"
"      float dsc2 = d * float(gllm_i8(sc_sub[2]));\n"
"      float dsc4 = d * float(gllm_i8(sc_sub[4]));\n"
"      float dsc6 = d * float(gllm_i8(sc_sub[6]));\n"
"      #pragma unroll(16)\n"
"      for (uint l = 0; l < 16; ++l) {\n"
"        uchar ql0 = ql_sub[l];\n"
"        uchar ql32 = ql_sub[l + 32];\n"
"        uchar qh0 = qh_sub[l];\n"
"        sum += dsc0 * float(int((ql0 & 15) | ((qh0 & 3) << 4)) - 32) * x_batch[y + l];\n"
"        sum += dsc2 * float(int((ql32 & 15) | (((qh0 >> 2) & 3) << 4)) - 32) * x_batch[y + 32 + l];\n"
"        sum += dsc4 * float(int((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32) * x_batch[y + 64 + l];\n"
"        sum += dsc6 * float(int((ql32 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32) * x_batch[y + 96 + l];\n"
"      }\n"
"      float dsc1 = d * float(gllm_i8(sc_sub[1]));\n"
"      float dsc3 = d * float(gllm_i8(sc_sub[3]));\n"
"      float dsc5 = d * float(gllm_i8(sc_sub[5]));\n"
"      float dsc7 = d * float(gllm_i8(sc_sub[7]));\n"
"      #pragma unroll(16)\n"
"      for (uint l = 16; l < 32; ++l) {\n"
"        uchar ql0 = ql_sub[l];\n"
"        uchar ql32 = ql_sub[l + 32];\n"
"        uchar qh0 = qh_sub[l];\n"
"        sum += dsc1 * float(int((ql0 & 15) | ((qh0 & 3) << 4)) - 32) * x_batch[y + l];\n"
"        sum += dsc3 * float(int((ql32 & 15) | (((qh0 >> 2) & 3) << 4)) - 32) * x_batch[y + 32 + l];\n"
"        sum += dsc5 * float(int((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32) * x_batch[y + 64 + l];\n"
"        sum += dsc7 * float(int((ql32 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32) * x_batch[y + 96 + l];\n"
"      }\n"
"    }\n"
"  }\n"
"  for (ushort offset = 8; offset > 0; offset >>= 1) {\n"
"    sum += simd_shuffle_xor(sum, offset);\n"
"  }\n"
"  if (sublane == 0) { out_batch[row] = sum; }\n"
"}\n"
"struct ArgmaxResult { float value; uint index; };\n"
"static inline bool gllm_argmax_better(float candidate, uint candidate_index, float best, uint best_index) {\n"
"  return candidate > best || (candidate == best && candidate_index < best_index);\n"
"}\n"
"kernel void gllm_argmax_f32(\n"
"    device float* values [[buffer(0)]],\n"
"    device ArgmaxResult* result [[buffer(1)]],\n"
"    constant uint& n [[buffer(2)]],\n"
"    const device uint* recent [[buffer(3)]],\n"
"    constant uint& recent_count [[buffer(4)]],\n"
"    constant float& repeat_penalty [[buffer(5)]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
"  // One winner per hardware SIMD group replaces the old 256-way shared-memory\n"
"  // tree. Vocabulary argmax runs once per decoded token, so removing seven\n"
"  // threadgroup barriers is material for the 128K-token Ministral vocabularies.\n"
"  threadgroup float simd_values[8];\n"
"  threadgroup uint simd_indices[8];\n"
"  if (tid == 0 && repeat_penalty != 1.0f) {\n"
"    for (uint j = 0; j < recent_count; ++j) {\n"
"      uint i = recent[j];\n"
"      if (i < n) {\n"
"        float v = values[i];\n"
"        values[i] = isfinite(v) ? (v > 0.0f ? v / repeat_penalty : v * repeat_penalty) : -INFINITY;\n"
"      }\n"
"    }\n"
"  }\n"
"  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"  float best = -INFINITY;\n"
"  uint best_index = 0;\n"
"  for (uint i = tid; i < n; i += 256) {\n"
"    float v = values[i];\n"
"    if (!isfinite(v)) { v = -INFINITY; }\n"
"    if (gllm_argmax_better(v, i, best, best_index)) { best = v; best_index = i; }\n"
"  }\n"
"  for (uint offset = 16; offset > 0; offset >>= 1) {\n"
"    float other = simd_shuffle_down(best, offset);\n"
"    uint other_index = simd_shuffle_down(best_index, offset);\n"
"    if (lane < offset && gllm_argmax_better(other, other_index, best, best_index)) {\n"
"      best = other;\n"
"      best_index = other_index;\n"
"    }\n"
"  }\n"
"  if (lane == 0) {\n"
"    simd_values[simdgroup] = best;\n"
"    simd_indices[simdgroup] = best_index;\n"
"  }\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  if (simdgroup == 0) {\n"
"    if (lane < 8) {\n"
"      best = simd_values[lane];\n"
"      best_index = simd_indices[lane];\n"
"    } else {\n"
"      best = -INFINITY;\n"
"      best_index = 0;\n"
"    }\n"
"    for (uint offset = 16; offset > 0; offset >>= 1) {\n"
"      float other = simd_shuffle_down(best, offset);\n"
"      uint other_index = simd_shuffle_down(best_index, offset);\n"
"      if (lane < offset && gllm_argmax_better(other, other_index, best, best_index)) {\n"
"        best = other;\n"
"        best_index = other_index;\n"
"      }\n"
"    }\n"
"    if (lane == 0) { result[0].value = best; result[0].index = best_index; }\n"
"  }\n"
"}\n";

static int gllm_metal_rows_per_group(int rows, int fallback) {
	const char* value = getenv("GOPHERLLM_METAL_ROWS_PER_GROUP");
	if (value == NULL || value[0] == '\0') {
		value = getenv("GOPHERLLM_METAL_Q6K_ROWS_PER_GROUP");
	}
	if (value != NULL && value[0] != '\0') {
		char* end = NULL;
		long parsed = strtol(value, &end, 10);
		if (end != value && parsed >= 2 && parsed <= 8 && (parsed % 2) == 0) {
			return (int)parsed;
		}
	}
	(void)rows;
	return fallback;
}

static bool gllm_metal_init(void) {
	@autoreleasepool {
		if (gllm_device != nil && gllm_queue != nil) {
			return true;
		}
		gllm_device = MTLCreateSystemDefaultDevice();
		if (gllm_device == nil) {
			strncpy(gllm_error, "no Metal device available", sizeof(gllm_error) - 1);
			return false;
		}
		gllm_queue = [gllm_device newCommandQueue];
		if (gllm_queue == nil) {
			strncpy(gllm_error, "failed to create Metal command queue", sizeof(gllm_error) - 1);
			return false;
		}
		return true;
	}
}

// Q5_K is the Q4_K superblock plus a fifth-bit plane, and it matters here out
// of proportion to its share of any single model: it is the recommended mix
// for the hybrid Mamba-2/MoE families this engine supports natively, so a
// Q5_K_M checkpoint previously ran its whole matvec workload on the CPU while
// the GPU sat idle.
//
// The scale/min decode below is byte-identical to gllm_q4k_source's — Q5_K
// reuses Q4_K's 12-byte packed 6-bit format unchanged. Only three things
// differ: the superblock stride is 176 rather than 144, the nibbles start at
// +48 instead of +16 to make room for the 32-byte qh plane at +16, and each
// quant gains its fifth bit from that plane. qh is indexed by the element
// index l ALONE and reused across all four steps — sub-block 2*step takes bit
// 2*step of qh[l], sub-block 2*step+1 takes bit 2*step+1 — which is the same
// reuse the NEON kernel relies on in q5kQ8Dots8Asm.
static const char* gllm_q5k_source =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Params { uint rows; uint cols; uint row_bytes; uint n_blocks; uint rows_per_group; uint batch; };\n"
"kernel void gllm_q5k_matvec(\n"
"    const device uchar* data [[buffer(0)]],\n"
"    const device float* x [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant Params& p [[buffer(3)]],\n"
"    uint2 group [[threadgroup_position_in_grid]],\n"
"    uint sg [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"  uint row_half = lane >> 4;\n"
"  uint sublane = lane & 15;\n"
"  uint row = group.x * p.rows_per_group + sg * 2 + row_half;\n"
"  if (row >= p.rows) { return; }\n"
"  x += group.y * p.cols; out += group.y * p.rows;\n"
"  const device uchar* row_base = data + row * p.row_bytes;\n"
"  float sum = 0.0f;\n"
"  for (uint b = sublane; b < p.n_blocks; b += 16) {\n"
"    const device uchar* block = row_base + b * 176;\n"
"    ushort db = ushort(block[0]) | (ushort(block[1]) << 8);\n"
"    ushort dmb = ushort(block[2]) | (ushort(block[3]) << 8);\n"
"    float d = float(as_type<half>(db));\n"
"    float dmin = float(as_type<half>(dmb));\n"
"    const device uchar* scales = block + 4;\n"
"    const device uchar* qh = block + 16;\n"
"    const device uchar* q = block + 48;\n"
"    uint xoff = b * 256;\n"
"    #pragma unroll\n"
"    for (uint step = 0; step < 4; ++step) {\n"
"      uint is = step * 2;\n"
"      uint sc1, m1, sc2, m2;\n"
"      if (is < 4) {\n"
"        sc1 = uint(scales[is] & 63);\n"
"        m1 = uint(scales[is + 4] & 63);\n"
"        sc2 = uint(scales[is + 1] & 63);\n"
"        m2 = uint(scales[is + 5] & 63);\n"
"      } else {\n"
"        sc1 = uint(scales[is + 4] & 15) | (uint(scales[is - 4] >> 6) << 4);\n"
"        m1 = uint(scales[is + 4] >> 4) | (uint(scales[is] >> 6) << 4);\n"
"        sc2 = uint(scales[is + 5] & 15) | (uint(scales[is - 3] >> 6) << 4);\n"
"        m2 = uint(scales[is + 5] >> 4) | (uint(scales[is + 1] >> 6) << 4);\n"
"      }\n"
"      const device uchar* qsub = q + step * 32;\n"
"      uint y = xoff + step * 64;\n"
"      uint lo_bit = step * 2;\n"
"      uint hi_bit = step * 2 + 1;\n"
"      float qd1 = 0.0f, qd2 = 0.0f, xs1 = 0.0f, xs2 = 0.0f;\n"
"      #pragma unroll(32)\n"
"      for (uint l = 0; l < 32; ++l) {\n"
"        uchar packed = qsub[l];\n"
"        uchar h = qh[l];\n"
"        float xv1 = x[y + l];\n"
"        float xv2 = x[y + 32 + l];\n"
"        uint q1 = uint(packed & 15) | (((uint(h) >> lo_bit) & 1u) << 4);\n"
"        uint q2 = uint(packed >> 4) | (((uint(h) >> hi_bit) & 1u) << 4);\n"
"        qd1 += float(q1) * xv1;\n"
"        qd2 += float(q2) * xv2;\n"
"        xs1 += xv1;\n"
"        xs2 += xv2;\n"
"      }\n"
"      sum += d * (float(sc1) * qd1 + float(sc2) * qd2)\n"
"           - dmin * (float(m1) * xs1 + float(m2) * xs2);\n"
"    }\n"
"  }\n"
"  for (ushort offset = 8; offset > 0; offset >>= 1) {\n"
"    sum += simd_shuffle_xor(sum, offset);\n"
"  }\n"
"  if (sublane == 0) { out[row] = sum; }\n"
"}\n"
"kernel void gllm_q5k_matvec_vector(const device uchar* weights [[buffer(0)]],\n"
" const device float4* x [[buffer(1)]],device float* out [[buffer(2)]],constant Params& p [[buffer(3)]],\n"
" uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
" uint row=group.x*p.rows_per_group+sg;if(row>=p.rows)return;\n"
" const device uchar* data=weights+ulong(row)*p.row_bytes;\n"
" x+=group.y*(p.cols/4);out+=group.y*p.rows;uint part=lane%8;float sum=0;\n"
// Eight lanes cover a block. Each lane keeps its four fifth-bit bytes
// while visiting all eight sub-blocks.
" for(uint b=lane/8;b<p.n_blocks;b+=4) {\n"
"  const device uchar* block=data+b*176;\n"
"  ushort db=ushort(block[0]) | (ushort(block[1])<<8),mb=ushort(block[2]) | (ushort(block[3])<<8);\n"
"  float d=float(as_type<half>(db)),dm=float(as_type<half>(mb));\n"
"  uchar4 bits=*reinterpret_cast<const device packed_uchar4*>(block+16+part*4);\n"
"  const device uchar* sc=block+4;\n"
"  for(uint j=0;j<8;j++) {\n"
"   uint scale=j<4?sc[j]&63:(sc[j+4]&15)|((sc[j-4]>>6)<<4);\n"
"   uint minimum=j<4?sc[j+4]&63:(sc[j+4]>>4)|((sc[j]>>6)<<4);\n"
"   uchar4 code=*reinterpret_cast<const device packed_uchar4*>(block+48+(j/2)*32+part*4);\n"
"   code=((j&1)?code>>4:code&15)|(((bits>>j)&1)<<4);\n"
"   float4 a=x[b*64+j*8+part];\n"
"   float4 w=d*float(scale)*float4(code)-dm*float(minimum);\n"
"   sum+=dot(w,a);\n"
"  }\n"
" }\n"
" sum=simd_sum(sum);if(lane==0)out[row]=sum;\n"
"}\n";

static bool gllm_metal_available(void) {
	return gllm_metal_init();
}

static const char* gllm_metal_last_error(void) {
	return gllm_error;
}

static bool gllm_metal_init_q4k(void) {
	@autoreleasepool {
		if (!gllm_metal_init()) {
			return false;
		}
		if (gllm_q4k_pipeline != nil && gllm_silu_pipeline != nil) {
			return true;
		}
		NSError* error = nil;
		NSString* source = [NSString stringWithUTF8String:gllm_q4k_source];
		id<MTLLibrary> library = [gllm_device newLibraryWithSource:source options:nil error:&error];
		if (library == nil) {
			gllm_set_error(@"failed to compile Q4_K Metal library", error);
			return false;
		}
		id<MTLFunction> q4_fn = [library newFunctionWithName:@"gllm_q4k_matvec"];
		id<MTLFunction> silu_fn = [library newFunctionWithName:@"gllm_silu_mul"];
		if (q4_fn == nil || silu_fn == nil) {
			strncpy(gllm_error, "failed to load Q4_K/SiLU Metal functions", sizeof(gllm_error) - 1);
			if (q4_fn != nil) [q4_fn release];
			if (silu_fn != nil) [silu_fn release];
			[library release];
			return false;
		}
		id<MTLComputePipelineState> q4_pipeline = [gllm_device newComputePipelineStateWithFunction:q4_fn error:&error];
		id<MTLComputePipelineState> silu_pipeline = nil;
		if (q4_pipeline != nil) {
			silu_pipeline = [gllm_device newComputePipelineStateWithFunction:silu_fn error:&error];
		}
		[q4_fn release];
		[silu_fn release];
		[library release];
		if (q4_pipeline == nil || silu_pipeline == nil) {
			if (q4_pipeline != nil) [q4_pipeline release];
			if (silu_pipeline != nil) [silu_pipeline release];
			gllm_set_error(@"failed to create Q4_K/SiLU Metal pipelines", error);
			return false;
		}
		gllm_q4k_pipeline = q4_pipeline;
		gllm_silu_pipeline = silu_pipeline;
		return true;
	}
}

static bool gllm_metal_init_q5k(void) {
	@autoreleasepool {
		if (!gllm_metal_init()) {
			return false;
		}
		if (gllm_q5k_pipeline != nil) {
			return true;
		}
		NSError* error = nil;
		NSString* source = [NSString stringWithUTF8String:gllm_q5k_source];
		id<MTLLibrary> library = [gllm_device newLibraryWithSource:source options:nil error:&error];
		if (library == nil) {
			gllm_set_error(@"failed to compile Q5_K Metal library", error);
			return false;
		}
		id<MTLFunction> q5_fn = [library newFunctionWithName:@"gllm_q5k_matvec"];
		if (q5_fn == nil) {
			strncpy(gllm_error, "failed to load Q5_K Metal function", sizeof(gllm_error) - 1);
			[library release];
			return false;
		}
		id<MTLComputePipelineState> q5_pipeline = [gllm_device newComputePipelineStateWithFunction:q5_fn error:&error];
		[q5_fn release];
		if (q5_pipeline == nil) {
			gllm_set_error(@"failed to create Q5_K Metal pipeline", error);
			[library release];
			return false;
		}
		id<MTLFunction> vector_fn = [library newFunctionWithName:@"gllm_q5k_matvec_vector"];
		id<MTLComputePipelineState> vector = vector_fn != nil ? [gllm_device newComputePipelineStateWithFunction:vector_fn error:NULL] : nil;
		[vector_fn release];
		[library release];
		if ([vector threadExecutionWidth] == 32 && [vector maxTotalThreadsPerThreadgroup] >= 128) {
			gllm_q5k_vector = vector;
		} else {
			[vector release];
		}
		gllm_q5k_pipeline = q5_pipeline;
		return true;
	}
}

static bool gllm_metal_init_q6k(void) {
	@autoreleasepool {
		if (!gllm_metal_init()) {
			return false;
		}
		if (gllm_q6k_pipeline != nil && gllm_argmax_pipeline != nil) {
			return true;
		}
		NSError* error = nil;
		NSString* source = [NSString stringWithUTF8String:gllm_q6k_source];
		id<MTLLibrary> library = [gllm_device newLibraryWithSource:source options:nil error:&error];
		if (library == nil) {
			gllm_set_error(@"failed to compile Q6_K Metal library", error);
			return false;
		}
		id<MTLFunction> q6_fn = [library newFunctionWithName:@"gllm_q6k_matvec"];
		id<MTLFunction> argmax_fn = [library newFunctionWithName:@"gllm_argmax_f32"];
		if (q6_fn == nil || argmax_fn == nil) {
			strncpy(gllm_error, "failed to load Q6_K/argmax Metal functions", sizeof(gllm_error) - 1);
			if (q6_fn != nil) [q6_fn release];
			if (argmax_fn != nil) [argmax_fn release];
			[library release];
			return false;
		}
		id<MTLComputePipelineState> q6_pipeline = [gllm_device newComputePipelineStateWithFunction:q6_fn error:&error];
		id<MTLComputePipelineState> argmax_pipeline = nil;
		if (q6_pipeline != nil) {
			argmax_pipeline = [gllm_device newComputePipelineStateWithFunction:argmax_fn error:&error];
		}
		[q6_fn release];
		[argmax_fn release];
		[library release];
		if (q6_pipeline == nil || argmax_pipeline == nil) {
			if (q6_pipeline != nil) [q6_pipeline release];
			if (argmax_pipeline != nil) [argmax_pipeline release];
			gllm_set_error(@"failed to create Q6_K/argmax Metal pipelines", error);
			return false;
		}
		gllm_q6k_pipeline = q6_pipeline;
		gllm_argmax_pipeline = argmax_pipeline;
		return true;
	}
}

// Distinguish affine 32-value blocks from 256-value Q4_K blocks.
enum { GLLMDecodeQ41 = 41 };
#include "matrix.h"
#include "verify.h"
#include "coalesced.h"

static id<MTLCommandBuffer> gllm_metal_new_command_buffer(void) {
	// Every matvec waits before returning and weight handles outlive the wait, so
	// retaining every referenced resource per dispatch is redundant. Rollback is
	// a one-line switch back to [gllm_queue commandBuffer].
	return [gllm_queue commandBufferWithUnretainedReferences];
}

static id<MTLBuffer> gllm_metal_new_weight_buffer(const void* data, long len, bool no_copy, NSUInteger* offset) {
	*offset = 0;
	NSUInteger limit = [gllm_device maxBufferLength];
	if (len <= 0 || (NSUInteger)len > limit) {
		strncpy(gllm_error, "Metal weight exceeds maxBufferLength", sizeof(gllm_error) - 1);
		return nil;
	}
	if (no_copy) {
		NSUInteger page = (NSUInteger)getpagesize();
		uintptr_t address = (uintptr_t)data;
		uintptr_t base = address & ~((uintptr_t)page - 1);
		NSUInteger delta = (NSUInteger)(address - base);
		if ((NSUInteger)len > NSUIntegerMax - delta - (page - 1)) {
			strncpy(gllm_error, "Metal borrowed weight range overflow", sizeof(gllm_error) - 1);
			return nil;
		}
		NSUInteger span = delta + (NSUInteger)len;
		NSUInteger rounded = (span + page - 1) & ~(page - 1);
		if (rounded > limit) {
			strncpy(gllm_error, "Metal borrowed weight exceeds maxBufferLength", sizeof(gllm_error) - 1);
			return nil;
		}
		id<MTLBuffer> buffer = [gllm_device
			newBufferWithBytesNoCopy:(void*)base
			length:rounded
			options:MTLResourceStorageModeShared
			deallocator:nil];
		if (buffer != nil) {
			*offset = delta;
			return buffer;
		}
		// Borrowed weights can cover most of unified memory. A failed mapping
		// must leave the caller on its CPU path, rather than allocate a second
		// complete copy that forces the original file pages out of memory.
		strncpy(gllm_error, "failed to borrow Metal weight buffer", sizeof(gllm_error) - 1);
		return nil;
	}
	return [gllm_device newBufferWithBytes:data length:(NSUInteger)len options:MTLResourceStorageModeShared];
}

static unsigned long long gllm_metal_max_buffer_length(void) {
	@autoreleasepool {
		return gllm_metal_init() ? (unsigned long long)[gllm_device maxBufferLength] : 0;
	}
}

static void* gllm_metal_new_block_matrix(const void* data, long len, int rows, int cols, bool no_copy, int block_bytes) {
	@autoreleasepool {
		if (data == NULL || len <= 0 || rows <= 0 || cols <= 0 || (cols % 256) != 0) {
			return NULL;
		}
		switch (block_bytes) {
		case 144:
			if (!gllm_metal_init_q4k()) return NULL;
			gllm_metal_coalesced_pipeline(false);
			gllm_metal_matrix_pipeline(4);
			break;
		case 176:
			if (!gllm_metal_init_q5k()) return NULL;
			break;
		case 136: // Nano compiles its own IQ4_XS pipeline.
			if (!gllm_metal_init()) return NULL;
			break;
		default:
			return NULL;
		}
		GLLMMetalWeight* w = (GLLMMetalWeight*)calloc(1, sizeof(GLLMMetalWeight));
		if (w == NULL) {
			strncpy(gllm_error, "failed to allocate Metal weight handle", sizeof(gllm_error) - 1);
			return NULL;
		}
		w->rows = rows;
		w->cols = cols;
		w->row_bytes = (cols / 256) * block_bytes;
		w->weights = gllm_metal_new_weight_buffer(data, len, no_copy, &w->weight_offset);
		if (w->weights == nil) { free(w); return NULL; }
		w->x = [gllm_device newBufferWithLength:(NSUInteger)cols * sizeof(float) options:MTLResourceStorageModeShared];
		w->out = [gllm_device newBufferWithLength:(NSUInteger)rows * sizeof(float) options:MTLResourceStorageModeShared];
		if (w->weights == nil || w->x == nil || w->out == nil) {
			strncpy(gllm_error, "failed to allocate Metal weight buffer", sizeof(gllm_error) - 1);
			if (w->weights != nil) [w->weights release];
			if (w->x != nil) [w->x release];
			if (w->out != nil) [w->out release];
			free(w);
			return NULL;
		}
		return w;
	}
}

static void* gllm_metal_new_q6k(const void* data, long len, int rows, int cols, bool no_copy) {
	@autoreleasepool {
		if (data == NULL || len <= 0 || rows <= 0 || cols <= 0 || (cols % 256) != 0) {
			return NULL;
		}
		if (!gllm_metal_init_q6k()) {
			return NULL;
		}
		gllm_metal_coalesced_pipeline(true);
		gllm_metal_matrix_pipeline(6);
		GLLMMetalWeight* w = (GLLMMetalWeight*)calloc(1, sizeof(GLLMMetalWeight));
		if (w == NULL) {
			strncpy(gllm_error, "failed to allocate Metal weight handle", sizeof(gllm_error) - 1);
			return NULL;
		}
		w->rows = rows;
		w->cols = cols;
		w->row_bytes = (cols / 256) * 210;
		w->weights = gllm_metal_new_weight_buffer(data, len, no_copy, &w->weight_offset);
		if (w->weights == nil) { free(w); return NULL; }
		w->x = [gllm_device newBufferWithLength:(NSUInteger)cols * sizeof(float) options:MTLResourceStorageModeShared];
		w->out = [gllm_device newBufferWithLength:(NSUInteger)rows * sizeof(float) options:MTLResourceStorageModeShared];
		w->argmax = [gllm_device newBufferWithLength:sizeof(GLLMArgmaxResult) options:MTLResourceStorageModeShared];
		w->recent = [gllm_device newBufferWithLength:GLLM_REPEAT_WINDOW * sizeof(uint32_t) options:MTLResourceStorageModeShared];
		if (w->weights == nil || w->x == nil || w->out == nil || w->argmax == nil || w->recent == nil) {
			strncpy(gllm_error, "failed to allocate Metal weight buffer", sizeof(gllm_error) - 1);
			if (w->weights != nil) [w->weights release];
			if (w->x != nil) [w->x release];
			if (w->out != nil) [w->out release];
			if (w->argmax != nil) [w->argmax release];
			if (w->recent != nil) [w->recent release];
			free(w);
			return NULL;
		}
		return w;
	}
}

static void gllm_metal_encode_q4k_mode(
	id<MTLComputeCommandEncoder> enc,
	GLLMMetalWeight* w,
	id<MTLBuffer> x_buffer,
	id<MTLBuffer> out_buffer,
	int batch,
	int default_rows_per_group,
	bool decode_order
) {
	if (!decode_order && gllm_metal_encode_matrix(enc, w, x_buffer, out_buffer, batch, 4)) return;
	if (!decode_order && gllm_metal_encode_coalesced(enc, w, x_buffer, out_buffer, batch, false)) return;
	[enc setComputePipelineState:gllm_q4k_pipeline];
	[enc setBuffer:w->weights offset:w->weight_offset atIndex:0];
	[enc setBuffer:x_buffer offset:0 atIndex:1];
	[enc setBuffer:out_buffer offset:0 atIndex:2];
	int rows_per_group = gllm_metal_rows_per_group(w->rows, default_rows_per_group);
	GLLMMetalParams params = {
		.rows = (uint32_t)w->rows,
		.cols = (uint32_t)w->cols,
		.row_bytes = (uint32_t)w->row_bytes,
		.n_blocks = (uint32_t)(w->cols / 256),
		.rows_per_group = (uint32_t)rows_per_group,
		.batch = (uint32_t)batch,
	};
	[enc setBytes:&params length:sizeof(params) atIndex:3];
	MTLSize groups = MTLSizeMake(((NSUInteger)w->rows + (NSUInteger)rows_per_group - 1) / (NSUInteger)rows_per_group, (NSUInteger)batch, 1);
	MTLSize threads = MTLSizeMake(32 * ((NSUInteger)rows_per_group / 2), 1, 1);
	[enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}

static void gllm_metal_encode_q4k_to(id<MTLComputeCommandEncoder> enc,GLLMMetalWeight* w,id<MTLBuffer> x,id<MTLBuffer> out,int batch,int rows) {
	gllm_metal_encode_q4k_mode(enc,w,x,out,batch,rows,false);
}

static void gllm_metal_encode_q4k(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w, id<MTLBuffer> x_buffer, int default_rows_per_group) {
	gllm_metal_encode_q4k_to(enc, w, x_buffer, w->out, 1, default_rows_per_group);
}

static void gllm_metal_encode_q5k_to(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w, id<MTLBuffer> x_buffer,
                                    id<MTLBuffer> out, int batch) {
	if (gllm_metal_encode_matrix(enc, w, x_buffer, out, batch, 5)) return;
	const char* setting = getenv("GOPHERLLM_NO_METAL_Q5_VECTOR");
	int rows_per_group = gllm_metal_rows_per_group(w->rows, 4);
	bool vector = gllm_q5k_vector != nil && (setting == NULL || strcmp(setting, "1") != 0)
		&& [gllm_q5k_vector maxTotalThreadsPerThreadgroup] >= (NSUInteger)32 * rows_per_group;
	[enc setComputePipelineState:vector ? gllm_q5k_vector : gllm_q5k_pipeline];
	[enc setBuffer:w->weights offset:w->weight_offset atIndex:0];
	[enc setBuffer:x_buffer offset:0 atIndex:1];
	[enc setBuffer:out offset:0 atIndex:2];
	GLLMMetalParams params = {
		.rows = (uint32_t)w->rows,
		.cols = (uint32_t)w->cols,
		.row_bytes = (uint32_t)w->row_bytes,
		.n_blocks = (uint32_t)(w->cols / 256),
		.rows_per_group = (uint32_t)rows_per_group,
		.batch = (uint32_t)batch,
	};
	[enc setBytes:&params length:sizeof(params) atIndex:3];
	MTLSize groups = MTLSizeMake(((NSUInteger)w->rows + (NSUInteger)rows_per_group - 1) / (NSUInteger)rows_per_group, batch, 1);
	MTLSize threads = MTLSizeMake(32 * ((NSUInteger)rows_per_group / (vector ? 1 : 2)), 1, 1);
	[enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}

static void gllm_metal_encode_q5k(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w, id<MTLBuffer> x) {
	gllm_metal_encode_q5k_to(enc, w, x, w->out, 1);
}

static void gllm_metal_encode_q6k_mode(
	id<MTLComputeCommandEncoder> enc,
	GLLMMetalWeight* w,
	id<MTLBuffer> x_buffer,
	id<MTLBuffer> out_buffer,
	int batch,
	int default_rows_per_group,
	bool decode_order
) {
	if (!decode_order && gllm_metal_encode_matrix(enc, w, x_buffer, out_buffer, batch, 6)) return;
	if (!decode_order && gllm_metal_encode_coalesced(enc, w, x_buffer, out_buffer, batch, true)) return;
	[enc setComputePipelineState:gllm_q6k_pipeline];
	[enc setBuffer:w->weights offset:w->weight_offset atIndex:0];
	[enc setBuffer:x_buffer offset:0 atIndex:1];
	[enc setBuffer:out_buffer offset:0 atIndex:2];
	int rows_per_group = gllm_metal_rows_per_group(w->rows, default_rows_per_group);
	GLLMMetalParams params = {
		.rows = (uint32_t)w->rows,
		.cols = (uint32_t)w->cols,
		.row_bytes = (uint32_t)w->row_bytes,
		.n_blocks = (uint32_t)(w->cols / 256),
		.rows_per_group = (uint32_t)rows_per_group,
		.batch = (uint32_t)batch,
	};
	[enc setBytes:&params length:sizeof(params) atIndex:3];
	MTLSize groups = MTLSizeMake(((NSUInteger)w->rows + (NSUInteger)rows_per_group - 1) / (NSUInteger)rows_per_group, (NSUInteger)batch, 1);
	MTLSize threads = MTLSizeMake(32 * ((NSUInteger)rows_per_group / 2), 1, 1);
	[enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}

static void gllm_metal_encode_q6k_to(id<MTLComputeCommandEncoder> enc,GLLMMetalWeight* w,id<MTLBuffer> x,id<MTLBuffer> out,int batch,int rows) {
	gllm_metal_encode_q6k_mode(enc,w,x,out,batch,rows,false);
}

static void gllm_metal_encode_q6k(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w, id<MTLBuffer> x_buffer, int default_rows_per_group) {
	gllm_metal_encode_q6k_to(enc, w, x_buffer, w->out, 1, default_rows_per_group);
}

// gllm_metal_encode_argmax_to reduces one contiguous vocabulary row. The
// caller may select a slot in the shared multi-position workspace through
// byte offsets, while the ordinary decode path keeps using the descriptor's
// one-vector buffers below. A separate dispatch per position is intentional:
// the reduction needs a whole-threadgroup view of one vocabulary row, but all
// projections and reductions still share one command buffer.
static void gllm_metal_encode_argmax_recent_to(
	id<MTLComputeCommandEncoder> enc,
	GLLMMetalWeight* w,
	id<MTLBuffer> values,
	NSUInteger values_offset,
	id<MTLBuffer> result,
	NSUInteger result_offset,
	id<MTLBuffer> recent,
	NSUInteger recent_offset,
	uint32_t recent_count,
	float repeat_penalty
) {
	[enc setComputePipelineState:gllm_argmax_pipeline];
	[enc setBuffer:values offset:values_offset atIndex:0];
	[enc setBuffer:result offset:result_offset atIndex:1];
	uint32_t rows = (uint32_t)w->rows;
	[enc setBytes:&rows length:sizeof(rows) atIndex:2];
	[enc setBuffer:recent offset:recent_offset atIndex:3];
	[enc setBytes:&recent_count length:sizeof(recent_count) atIndex:4];
	[enc setBytes:&repeat_penalty length:sizeof(repeat_penalty) atIndex:5];
	[enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gllm_metal_encode_argmax_to(
	id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w,
	id<MTLBuffer> values, NSUInteger values_offset,
	id<MTLBuffer> result, NSUInteger result_offset,
	uint32_t recent_count, float repeat_penalty
) {
	gllm_metal_encode_argmax_recent_to(enc,w,values,values_offset,result,result_offset,w->recent,0,recent_count,repeat_penalty);
}

static void gllm_metal_encode_argmax(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w, uint32_t recent_count, float repeat_penalty) {
	gllm_metal_encode_argmax_to(enc, w, w->out, 0, w->argmax, 0, recent_count, repeat_penalty);
}

static void gllm_metal_encode_silu(
	id<MTLComputeCommandEncoder> enc,
	id<MTLBuffer> gate,
	id<MTLBuffer> up,
	id<MTLBuffer> hidden,
	uint32_t n
) {
	[enc setComputePipelineState:gllm_silu_pipeline];
	[enc setBuffer:gate offset:0 atIndex:0];
	[enc setBuffer:up offset:0 atIndex:1];
	[enc setBuffer:hidden offset:0 atIndex:2];
	[enc setBytes:&n length:sizeof(n) atIndex:3];
	NSUInteger threads = MIN((NSUInteger)256, [gllm_silu_pipeline maxTotalThreadsPerThreadgroup]);
	MTLSize groups = MTLSizeMake(((NSUInteger)n + threads - 1) / threads, 1, 1);
	[enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

// gllm_metal_ensure_batch_buffer retains the largest prefill chunk seen. The
// caller holds @synchronized(gllm_queue), so the shared workspace cannot be
// overwritten by a concurrent runner before its command buffer completes.
static bool gllm_metal_ensure_batch_buffer(id<MTLBuffer>* buffer, NSUInteger length) {
	if (*buffer != nil && [*buffer length] >= length) {
		return true;
	}
	id<MTLBuffer> replacement = [gllm_device newBufferWithLength:length options:MTLResourceStorageModeShared];
	if (replacement == nil) {
		strncpy(gllm_error, "failed to allocate Metal prefill buffer", sizeof(gllm_error) - 1);
		return false;
	}
	if (*buffer != nil) {
		[*buffer release];
	}
	*buffer = replacement;
	return true;
}

#include "littlebit.h"

// gllm_metal_ensure_batch_argmax_buffers owns only the input, projected
// vocabulary values, and one tiny result record per draft position. Unlike a
// materialized [batch][vocab] readback, the projected values stay on device;
// only batch GLLMArgmaxResults are copied back after the command buffer.
static bool gllm_metal_ensure_batch_argmax_buffers(GLLMMetalWeight* w, int batch) {
	if (w == NULL || batch <= 0 || batch > GLLM_BATCH_ARGMAX_MAX_TOKENS || w->cols <= 0 || w->rows <= 0) {
		return false;
	}
	NSUInteger count = (NSUInteger)batch;
	if (count > NSUIntegerMax / sizeof(float) / (NSUInteger)w->cols ||
		count > NSUIntegerMax / sizeof(float) / (NSUInteger)w->rows ||
		count > NSUIntegerMax / sizeof(GLLMArgmaxResult)) {
		strncpy(gllm_error, "Metal batch argmax is too large", sizeof(gllm_error) - 1);
		return false;
	}
	return gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.x, count * (NSUInteger)w->cols * sizeof(float)) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.out, count * (NSUInteger)w->rows * sizeof(float)) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.argmax, count * sizeof(GLLMArgmaxResult)) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.recent, count * GLLM_REPEAT_WINDOW * sizeof(uint32_t));
}

static bool gllm_metal_ensure_batch_ffn_buffers(GLLMMetalWeight* gate, GLLMMetalWeight* up, GLLMMetalWeight* down, int batch, bool reuse_gate) {
	if (gate == NULL || up == NULL || down == NULL || batch <= 0 || batch > GLLM_BATCH_FFN_MAX_TOKENS || gate->cols <= 0 || gate->rows <= 0 || down->rows <= 0) {
		return false;
	}
	NSUInteger count = (NSUInteger)batch;
	if (count > NSUIntegerMax / sizeof(float) / (NSUInteger)gate->cols ||
		count > NSUIntegerMax / sizeof(float) / (NSUInteger)gate->rows ||
		count > NSUIntegerMax / sizeof(float) / (NSUInteger)down->rows ||
		count > UINT32_MAX / (NSUInteger)gate->rows) {
		strncpy(gllm_error, "Metal prefill batch is too large", sizeof(gllm_error) - 1);
		return false;
	}
	NSUInteger gate_x_len = count * (NSUInteger)gate->cols * sizeof(float);
	NSUInteger hidden_len = count * (NSUInteger)gate->rows * sizeof(float);
	NSUInteger out_len = count * (NSUInteger)down->rows * sizeof(float);
	return gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.x, gate_x_len) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.gate, hidden_len) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.up, hidden_len) &&
		(reuse_gate || gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.hidden, hidden_len)) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.out, out_len);
}

static bool gllm_metal_reuse_ffn_gate(bool qwen_decode_order) {
	const char* setting = getenv("GOPHERLLM_METAL_FFN_INPLACE");
	if (setting && strcmp(setting, "0") == 0) return false;
	// Preserve the existing Qwen-only opt-out for reproducible comparisons.
	setting = qwen_decode_order ? getenv("GOPHERLLM_METAL_QWEN_INPLACE_SILU") : NULL;
	return !(setting && strcmp(setting, "0") == 0);
}

static int gllm_metal_q4k_matvec(void* handle, const float* x, float* out) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		if (w == NULL || w->weights == nil || x == NULL || out == NULL || !gllm_metal_init_q4k()) {
			return 0;
		}
		NSUInteger x_len = (NSUInteger)w->cols * sizeof(float);
		NSUInteger out_len = (NSUInteger)w->rows * sizeof(float);
		if (w->x == nil || w->out == nil) {
			strncpy(gllm_error, "missing Metal matvec buffers", sizeof(gllm_error) - 1);
			return 0;
		}
		memcpy([w->x contents], x, x_len);

		id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		gllm_metal_encode_q4k(enc, w, w->x, 4);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int ok = [cb status] == MTLCommandBufferStatusCompleted;
		if (ok) {
			memcpy(out, [w->out contents], out_len);
		} else {
			strncpy(gllm_error, "Metal command buffer failed", sizeof(gllm_error) - 1);
		}
		return ok;
	}
}

static int gllm_metal_q4k_matvec2(void* a_handle, void* b_handle, const float* x, float* a_out, float* b_out) {
	@autoreleasepool {
		GLLMMetalWeight* a = (GLLMMetalWeight*)a_handle;
		GLLMMetalWeight* b = (GLLMMetalWeight*)b_handle;
		if (a == NULL || b == NULL || a->weights == nil || b->weights == nil ||
			x == NULL || a_out == NULL || b_out == NULL || a->cols != b->cols || !gllm_metal_init_q4k()) {
			return 0;
		}
		if (a->x == nil || a->out == nil || b->out == nil) {
			strncpy(gllm_error, "missing Metal matvec buffers", sizeof(gllm_error) - 1);
			return 0;
		}
		memcpy([a->x contents], x, (NSUInteger)a->cols * sizeof(float));

		id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		gllm_metal_encode_q4k(enc, a, a->x, 4);
		gllm_metal_encode_q4k(enc, b, a->x, 4);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int ok = [cb status] == MTLCommandBufferStatusCompleted;
		if (ok) {
			memcpy(a_out, [a->out contents], (NSUInteger)a->rows * sizeof(float));
			memcpy(b_out, [b->out contents], (NSUInteger)b->rows * sizeof(float));
		} else {
			strncpy(gllm_error, "Metal command buffer failed", sizeof(gllm_error) - 1);
		}
		return ok;
	}
}

static int gllm_metal_q4k2_q6k_matvec3(
	void* q_handle,
	void* k_handle,
	void* v_handle,
	const float* x,
	float* q_out,
	float* k_out,
	float* v_out
) {
	@autoreleasepool {
		GLLMMetalWeight* q = (GLLMMetalWeight*)q_handle;
		GLLMMetalWeight* k = (GLLMMetalWeight*)k_handle;
		GLLMMetalWeight* v = (GLLMMetalWeight*)v_handle;
		if (q == NULL || k == NULL || v == NULL || q->weights == nil || k->weights == nil || v->weights == nil ||
			x == NULL || q_out == NULL || k_out == NULL || v_out == NULL ||
			q->cols != k->cols || q->cols != v->cols ||
			q->row_bytes != (q->cols / 256) * 144 || k->row_bytes != (k->cols / 256) * 144 ||
			v->row_bytes != (v->cols / 256) * 210 ||
			!gllm_metal_init_q4k() || !gllm_metal_init_q6k()) {
			return 0;
		}
		if (q->x == nil || q->out == nil || k->out == nil || v->out == nil) {
			strncpy(gllm_error, "missing Metal matvec buffers", sizeof(gllm_error) - 1);
			return 0;
		}
		memcpy([q->x contents], x, (NSUInteger)q->cols * sizeof(float));

		id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		gllm_metal_encode_q4k(enc, q, q->x, 4);
		gllm_metal_encode_q4k(enc, k, q->x, 4);
		gllm_metal_encode_q6k(enc, v, q->x, 4);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int ok = [cb status] == MTLCommandBufferStatusCompleted;
		if (ok) {
			memcpy(q_out, [q->out contents], (NSUInteger)q->rows * sizeof(float));
			memcpy(k_out, [k->out contents], (NSUInteger)k->rows * sizeof(float));
			memcpy(v_out, [v->out contents], (NSUInteger)v->rows * sizeof(float));
		} else {
			strncpy(gllm_error, "Metal command buffer failed", sizeof(gllm_error) - 1);
		}
		return ok;
	}
}

static int gllm_metal_q4k2_silu_q6k(
	void* gate_handle,
	void* up_handle,
	void* down_handle,
	const float* x,
	float* out
) {
	@autoreleasepool {
		GLLMMetalWeight* gate = (GLLMMetalWeight*)gate_handle;
		GLLMMetalWeight* up = (GLLMMetalWeight*)up_handle;
		GLLMMetalWeight* down = (GLLMMetalWeight*)down_handle;
		if (gate == NULL || up == NULL || down == NULL ||
			gate->weights == nil || up->weights == nil || down->weights == nil ||
			x == NULL || out == NULL || gate->cols != up->cols || gate->rows != up->rows ||
			down->cols != gate->rows ||
			gate->row_bytes != (gate->cols / 256) * 144 || up->row_bytes != (up->cols / 256) * 144 ||
			down->row_bytes != (down->cols / 256) * 210 ||
			!gllm_metal_init_q4k() || !gllm_metal_init_q6k()) {
			return 0;
		}
		if (gate->x == nil || gate->out == nil || up->out == nil || down->x == nil || down->out == nil) {
			strncpy(gllm_error, "missing Metal fused FFN buffers", sizeof(gllm_error) - 1);
			return 0;
		}
		memcpy([gate->x contents], x, (NSUInteger)gate->cols * sizeof(float));

		id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		// The 3B Ministral FFN (3072 -> 9216 -> 3072) is ~3% faster with
		// three two-row SIMD groups per threadgroup. Larger 14B shapes lose
		// about 1-2% at that occupancy, so retain four rows there. An explicit
		// GOPHERLLM_METAL_ROWS_PER_GROUP value still overrides this default.
		int ffn_rows_per_group =
			gate->cols <= 3072 && gate->rows <= 9216 && down->rows <= 3072 ? 6 : 4;
		gllm_metal_encode_q4k(enc, gate, gate->x, ffn_rows_per_group);
		gllm_metal_encode_q4k(enc, up, gate->x, ffn_rows_per_group);
		// These dispatches have explicit buffer dependencies, so Metal executes
		// them in order within one compute encoder. Keeping the complete SwiGLU
		// path in that encoder avoids two encoder-finalization/scheduling points
		// per transformer layer. This is especially relevant for Ministral and
		// Devstral, whose 26+ FFNs dominate decode once narrow GQA projections
		// correctly stay on the CPU path.
		gllm_metal_encode_silu(enc, gate->out, up->out, down->x, (uint32_t)gate->rows);
		gllm_metal_encode_q6k(enc, down, down->x, ffn_rows_per_group);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int ok = [cb status] == MTLCommandBufferStatusCompleted;
		if (ok) {
			memcpy(out, [down->out contents], (NSUInteger)down->rows * sizeof(float));
		} else {
			strncpy(gllm_error, "Metal fused FFN command buffer failed", sizeof(gllm_error) - 1);
		}
		return ok;
	}
}

// gllm_metal_q4k2_silu_q6k_batch is the prefill counterpart to the
// single-vector fused FFN above. Its two-dimensional Q4_K/Q6_K grids process
// every activation vector in one command buffer; Gate, Up, and Hidden never
// cross the CPU/GPU boundary. Only the final [batch][model_dim] projection is
// copied back for the residual path.
static int gllm_metal_q4k2_silu_batch(
	void* gate_handle,
	void* up_handle,
	void* down_handle,
	const float* x,
	float* out,
	int batch,
	bool down_q4,
	bool decode_order
) {
	@autoreleasepool {
		GLLMMetalWeight* gate = (GLLMMetalWeight*)gate_handle;
		GLLMMetalWeight* up = (GLLMMetalWeight*)up_handle;
		GLLMMetalWeight* down = (GLLMMetalWeight*)down_handle;
		if (gate == NULL || up == NULL || down == NULL || batch <= 0 ||
			gate->weights == nil || up->weights == nil || down->weights == nil ||
			x == NULL || out == NULL || gate->cols != up->cols || gate->rows != up->rows ||
			down->cols != gate->rows ||
			gate->row_bytes != (gate->cols / 256) * 144 || up->row_bytes != (up->cols / 256) * 144 ||
			down->row_bytes != (down->cols / 256) * (down_q4 ? 144 : 210) ||
			!gllm_metal_init_q4k() || !gllm_metal_init_q6k()) {
			return 0;
		}
		// gllm_queue is process-global. Locking its small reusable workspace
		// avoids retaining five prompt slabs for every layer and protects two
		// concurrent runners from overlapping writes; the command buffer is
		// already synchronous, so this does not add a GPU synchronization point.
		@synchronized(gllm_queue) {
			// Generic Q4_K prefill was slower with the aliased activation on
			// the measured Ministral shape. Keep its separate hidden buffer.
			bool reuse_gate = decode_order && gllm_metal_reuse_ffn_gate(true);
			if (!gllm_metal_ensure_batch_ffn_buffers(gate, up, down, batch, reuse_gate)) {
				return 0;
			}
			// Each SiLU thread reads and replaces only its own gate element.
			// The gate is dead after activation; no third hidden slab is needed.
			id<MTLBuffer> hidden = reuse_gate ? gllm_batch_workspace.gate : gllm_batch_workspace.hidden;
			NSUInteger count = (NSUInteger)batch;
			NSUInteger x_len = count * (NSUInteger)gate->cols * sizeof(float);
			NSUInteger out_len = count * (NSUInteger)down->rows * sizeof(float);
			memcpy([gllm_batch_workspace.x contents], x, x_len);

			id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			int ffn_rows_per_group =
				gate->cols <= 3072 && gate->rows <= 9216 && down->rows <= 3072 ? 6 : 4;
			if(!(decode_order ? gllm_metal_encode_qwen_ffn_vector(enc,gate,gllm_batch_workspace.x,gllm_batch_workspace.gate,batch,4) : gllm_metal_encode_verify(enc,gate,gllm_batch_workspace.x,gllm_batch_workspace.gate,batch,4)))
				gllm_metal_encode_q4k_mode(enc, gate, gllm_batch_workspace.x, gllm_batch_workspace.gate, batch, ffn_rows_per_group, decode_order);
			if(!(decode_order ? gllm_metal_encode_qwen_ffn_vector(enc,up,gllm_batch_workspace.x,gllm_batch_workspace.up,batch,4) : gllm_metal_encode_verify(enc,up,gllm_batch_workspace.x,gllm_batch_workspace.up,batch,4)))
				gllm_metal_encode_q4k_mode(enc, up, gllm_batch_workspace.x, gllm_batch_workspace.up, batch, ffn_rows_per_group, decode_order);
			gllm_metal_encode_silu(enc, gllm_batch_workspace.gate, gllm_batch_workspace.up, hidden, (uint32_t)(count * (NSUInteger)gate->rows));
			if(!(decode_order ? gllm_metal_encode_qwen_ffn_vector(enc,down,hidden,gllm_batch_workspace.out,batch,down_q4?4:6) : gllm_metal_encode_verify(enc,down,hidden,gllm_batch_workspace.out,batch,down_q4?4:6))) {
				if (down_q4) gllm_metal_encode_q4k_mode(enc, down, hidden, gllm_batch_workspace.out, batch, ffn_rows_per_group, decode_order);
				else gllm_metal_encode_q6k_mode(enc, down, hidden, gllm_batch_workspace.out, batch, ffn_rows_per_group, decode_order);
			}
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			int ok = [cb status] == MTLCommandBufferStatusCompleted;
			if (ok) {
				memcpy(out, [gllm_batch_workspace.out contents], out_len);
			} else {
				strncpy(gllm_error, "Metal batched fused FFN command buffer failed", sizeof(gllm_error) - 1);
			}
			return ok;
		}
		return 0; // unreachable, keeps C's control-flow analysis explicit.
	}
}

static int gllm_metal_q5k_matvec(void* handle, const float* x, float* out) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		if (w == NULL || w->weights == nil || x == NULL || out == NULL || !gllm_metal_init_q5k()) {
			return 0;
		}
		NSUInteger x_len = (NSUInteger)w->cols * sizeof(float);
		NSUInteger out_len = (NSUInteger)w->rows * sizeof(float);
		if (w->x == nil || w->out == nil) {
			strncpy(gllm_error, "missing Metal matvec buffers", sizeof(gllm_error) - 1);
			return 0;
		}
		memcpy([w->x contents], x, x_len);

		id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		gllm_metal_encode_q5k(enc, w, w->x);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int ok = [cb status] == MTLCommandBufferStatusCompleted;
		if (ok) {
			memcpy(out, [w->out contents], out_len);
		} else {
			strncpy(gllm_error, "Metal command buffer failed", sizeof(gllm_error) - 1);
		}
		return ok;
	}
}

static int gllm_metal_q6k_matvec(void* handle, const float* x, float* out) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		if (w == NULL || w->weights == nil || x == NULL || out == NULL || !gllm_metal_init_q6k()) {
			return 0;
		}
		NSUInteger x_len = (NSUInteger)w->cols * sizeof(float);
		NSUInteger out_len = (NSUInteger)w->rows * sizeof(float);
		if (w->x == nil || w->out == nil) {
			strncpy(gllm_error, "missing Metal matvec buffers", sizeof(gllm_error) - 1);
			return 0;
		}
		memcpy([w->x contents], x, x_len);

		id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		gllm_metal_encode_q6k(enc, w, w->x, 4);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int ok = [cb status] == MTLCommandBufferStatusCompleted;
		if (ok) {
			memcpy(out, [w->out contents], out_len);
		} else {
			strncpy(gllm_error, "Metal command buffer failed", sizeof(gllm_error) - 1);
		}
		return ok;
	}
}

// The input is copied before returning; no Go memory is retained by the GPU.
// The caller must finish the submission before reusing or freeing this weight.
static void* gllm_metal_q6k_begin(void* handle, const float* x) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		if (w == NULL || w->weights == nil || w->x == nil || w->out == nil ||
			x == NULL || !gllm_metal_init_q6k()) return NULL;
		memcpy([w->x contents], x, (NSUInteger)w->cols * sizeof(float));
		id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
		if (cb == nil) return NULL;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil) return NULL;
		gllm_metal_encode_q6k(enc, w, w->x, 4);
		[enc endEncoding];
		[cb commit];
		return (void*)[cb retain];
	}
}

static bool gllm_metal_q6k_finish(void* handle, void* submission, float* out) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)submission;
		[cb waitUntilCompleted];
		bool ok = [cb status] == MTLCommandBufferStatusCompleted;
		if (ok && out != NULL) memcpy(out, [w->out contents], (NSUInteger)w->rows * sizeof(float));
		[cb release];
		return ok;
	}
}

// Use the scalar projection's pipeline and reduction for each position.
// Matrix/coalesced prefill kernels can change rounding before the CPU's Q8
// activation quantization, so this schedule batches only submission/readback.
static int gllm_metal_q6k_decode_batch(void* handle, const float* x, float* out, int batch) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		if (w == NULL || w->weights == nil || x == NULL || out == NULL ||
			batch <= 0 || batch > GLLM_BATCH_PROJECTION_MAX_TOKENS || w->rows <= 0 ||
			w->cols <= 0 || w->cols % 256 != 0 || w->row_bytes != (w->cols / 256) * 210 ||
			!gllm_metal_init_q6k()) {
			return 0;
		}
		NSUInteger count = (NSUInteger)batch;
		if (count > NSUIntegerMax / sizeof(float) / (NSUInteger)w->cols ||
			count > NSUIntegerMax / sizeof(float) / (NSUInteger)w->rows ||
			count > UINT32_MAX / (NSUInteger)w->cols || count > UINT32_MAX / (NSUInteger)w->rows) {
			return 0;
		}
		@synchronized(gllm_queue) {
			NSUInteger x_len = count * (NSUInteger)w->cols * sizeof(float);
			NSUInteger out_len = count * (NSUInteger)w->rows * sizeof(float);
			if (!gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.x, x_len) ||
				!gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.out, out_len)) {
				return 0;
			}
			memcpy([gllm_batch_workspace.x contents], x, x_len);
			id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
			if (cb == nil) return 0;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil) return 0;
			gllm_metal_encode_q6k_mode(enc, w, gllm_batch_workspace.x, gllm_batch_workspace.out, batch, 4, true);
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				strncpy(gllm_error, "Metal batched Q6_K projection failed", sizeof(gllm_error) - 1);
				return 0;
			}
			memcpy(out, [gllm_batch_workspace.out contents], out_len);
			return 1;
		}
		return 0;
	}
}

static int gllm_metal_q6k_argmax(void* handle, const float* x, const uint32_t* recent, uint32_t recent_count, float repeat_penalty, uint32_t* token) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		if (w == NULL || w->weights == nil || x == NULL || token == NULL || recent_count > GLLM_REPEAT_WINDOW ||
			(recent_count > 0 && recent == NULL) || !isfinite(repeat_penalty) || repeat_penalty <= 0.0f || !gllm_metal_init_q6k()) {
			return 0;
		}
		if (w->x == nil || w->out == nil || w->argmax == nil || w->recent == nil || w->rows <= 0) {
			strncpy(gllm_error, "missing Metal argmax buffers", sizeof(gllm_error) - 1);
			return 0;
		}
		memcpy([w->x contents], x, (NSUInteger)w->cols * sizeof(float));
		if (recent_count > 0) {
			memcpy([w->recent contents], recent, (NSUInteger)recent_count * sizeof(uint32_t));
		}

		id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		gllm_metal_encode_q6k(enc, w, w->x, 4);
		// The reduction consumes w->out written by the preceding dispatch.
		// A compute encoder preserves that ordering, and avoiding a second
		// encoder matters on every greedy decode token for large vocabularies.
		gllm_metal_encode_argmax(enc, w, recent_count, repeat_penalty);
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		if ([cb status] != MTLCommandBufferStatusCompleted) {
			strncpy(gllm_error, "Metal argmax command buffer failed", sizeof(gllm_error) - 1);
			return 0;
		}
		GLLMArgmaxResult result;
		memcpy(&result, [w->argmax contents], sizeof(result));
		if (result.index >= (uint32_t)w->rows || !isfinite(result.value)) {
			strncpy(gllm_error, "Metal argmax produced an invalid result", sizeof(gllm_error) - 1);
			return 0;
		}
		*token = result.index;
		return 1;
	}
}

// gllm_metal_q6k_argmax_batch is the short-window verifier primitive. It
// projects a contiguous [batch][cols] input on the GPU, then reduces each
// vocabulary row on-device. This deliberately does not expose logits: a
// speculative greedy verifier needs only one valid token per position, and
// copying [batch][vocab] floats would erase the benefit of batching.
//
// Histories are fixed-stride [batch][64] with independent lengths. Each
// reduction binds its own history offset and snapshots its count in setBytes;
// no CPU rewrite can change a position's history after command encoding.
static int gllm_metal_q6k_argmax_batch_penalized(void* handle, const float* xs, uint32_t* tokens, int batch, const uint32_t* recent, const uint32_t* counts, float penalty) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		if (w == NULL || w->weights == nil || xs == NULL || tokens == NULL || batch <= 0 || batch > GLLM_BATCH_ARGMAX_MAX_TOKENS ||
			w->rows <= 0 || w->cols <= 0 || w->row_bytes != (w->cols / 256) * 210 ||
			!isfinite(penalty) || penalty <= 0 || !gllm_metal_init_q6k()) {
			return 0;
		}
		for (int position=0;position<batch;position++) {
			if (counts!=NULL && (counts[position]>GLLM_REPEAT_WINDOW || (counts[position]>0 && recent==NULL))) return 0;
		}

		// The workspace is shared with batched FFN prefill. Every command here is
		// synchronous, so holding its short critical section prevents two runners
		// from overwriting either inputs or result records without retaining one
		// vocabulary-sized slab per output tensor.
		@synchronized(gllm_queue) {
			if (!gllm_metal_ensure_batch_argmax_buffers(w, batch)) {
				return 0;
			}
			NSUInteger count = (NSUInteger)batch;
			NSUInteger x_len = count * (NSUInteger)w->cols * sizeof(float);
			NSUInteger value_stride = (NSUInteger)w->rows * sizeof(float);
			NSUInteger result_stride = sizeof(GLLMArgmaxResult);
			memcpy([gllm_batch_workspace.x contents], xs, x_len);
			if (recent!=NULL) memcpy([gllm_batch_workspace.recent contents],recent,count*GLLM_REPEAT_WINDOW*sizeof(uint32_t));

			id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (cb==nil || enc==nil) return 0;
			gllm_metal_encode_q6k_to(enc, w, gllm_batch_workspace.x, gllm_batch_workspace.out, batch, 4);
			for (int position = 0; position < batch; ++position) {
				gllm_metal_encode_argmax_recent_to(enc, w,
					gllm_batch_workspace.out, (NSUInteger)position * value_stride,
					gllm_batch_workspace.argmax, (NSUInteger)position * result_stride,
					gllm_batch_workspace.recent, (NSUInteger)position*GLLM_REPEAT_WINDOW*sizeof(uint32_t),
					counts!=NULL?counts[position]:0, penalty);
			}
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				strncpy(gllm_error, "Metal batch argmax command buffer failed", sizeof(gllm_error) - 1);
				return 0;
			}
			const GLLMArgmaxResult* results = (const GLLMArgmaxResult*)[gllm_batch_workspace.argmax contents];
			for (int position = 0; position < batch; ++position) {
				if (results[position].index >= (uint32_t)w->rows || !isfinite(results[position].value)) {
					strncpy(gllm_error, "Metal batch argmax produced an invalid result", sizeof(gllm_error) - 1);
					return 0;
				}
			}
			for (int position = 0; position < batch; ++position) {
				tokens[position] = results[position].index;
			}
			return 1;
		}
		return 0; // unreachable, keeps C's control-flow analysis explicit.
	}
}

static int gllm_metal_q6k_argmax_batch(void* handle, const float* xs, uint32_t* tokens, int batch) {
	return gllm_metal_q6k_argmax_batch_penalized(handle,xs,tokens,batch,NULL,NULL,1.0f);
}

static void gllm_metal_release_weight(void* handle) {
	@autoreleasepool {
		GLLMMetalWeight* w = (GLLMMetalWeight*)handle;
		if (w == NULL) {
			return;
		}
		if (w->weights != nil) {
			[w->weights release];
			w->weights = nil;
		}
		if (w->x != nil) {
			[w->x release];
			w->x = nil;
		}
		if (w->out != nil) {
			[w->out release];
			w->out = nil;
		}
		if (w->argmax != nil) {
			[w->argmax release];
			w->argmax = nil;
		}
		if (w->recent != nil) {
			[w->recent release];
			w->recent = nil;
		}
		free(w);
	}
}
#include "hadamard.h"
#include "packed_projection.h"
#include "q8_0.h"
#include "inkling_experts.h"
#include "nemochonk.h"
#include "inkling_graph_moe.h"
#include "bf16_head.h"
#include "qwen4_ple.h"
#include "inkling_attention.h"
#include "inkling_graph.h"

// gllm_metal_encode_quantized_to dispatches the batched matvec kernel
// matching quant (4=Q4_K, 6=Q6_K, 8=Q8_0, GLLMDecodeQ41=Q4_1) onto an already-open encoder, so a
// caller can chain several matrices into one command buffer instead of one
// command buffer (and one CPU/GPU synchronization) per matrix.
static void gllm_metal_encode_quantized_to(id<MTLComputeCommandEncoder> enc, GLLMMetalWeight* w, uint32_t quant, id<MTLBuffer> x, id<MTLBuffer> out, int batch, int rows_per_group) {
	if (quant == 4) gllm_metal_encode_q4k_to(enc, w, x, out, batch, rows_per_group);
	else if (quant == 6) gllm_metal_encode_q6k_to(enc, w, x, out, batch, rows_per_group);
	else if (quant == GLLMDecodeQ41) gllm_metal_encode_packed(enc, w, x, out, batch);
	else gllm_metal_encode_q8_0_to(enc, w, x, out, batch);
}

#include "decode.h"
#include "qwen4_delta.h"
#include "qwen4_hc.h"
#include "qwen4_head.h"
#include "qwen4_qsa.h"
#include "qwen4_graph.h"
#include "qwen4_prefill.h"
#include "geglu.h"

static bool gllm_qwen4_residency_available(void) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
	if (@available(macOS 15.0, *)) {
		return gllm_metal_available() && [gllm_device hasUnifiedMemory];
	}
#endif
	return false;
}

// gllm_metal_ensure_batch_qkv_buffers sizes the shared workspace for a fused
// Q/K/V prefill projection: one input slab (the post-attention-norm hidden
// state, [batch][cols]) and three independently-sized output slabs -- Q, K,
// and V can have different row counts under grouped-query attention.
static bool gllm_metal_ensure_batch_qkv_buffers(GLLMMetalWeight* wq, GLLMMetalWeight* wk, GLLMMetalWeight* wv, int batch) {
	if (wq == NULL || wk == NULL || wv == NULL || batch <= 0 || batch > GLLM_BATCH_FFN_MAX_TOKENS ||
		wq->cols <= 0 || wq->rows <= 0 || wk->rows <= 0 || wv->rows <= 0 || wk->cols != wq->cols || wv->cols != wq->cols) {
		return false;
	}
	NSUInteger count = (NSUInteger)batch;
	if (count > NSUIntegerMax / sizeof(float) / (NSUInteger)wq->cols ||
		count > NSUIntegerMax / sizeof(float) / (NSUInteger)wq->rows ||
		count > NSUIntegerMax / sizeof(float) / (NSUInteger)wk->rows ||
		count > NSUIntegerMax / sizeof(float) / (NSUInteger)wv->rows) {
		strncpy(gllm_error, "Metal prefill QKV batch is too large", sizeof(gllm_error) - 1);
		return false;
	}
	NSUInteger x_len = count * (NSUInteger)wq->cols * sizeof(float);
	NSUInteger q_len = count * (NSUInteger)wq->rows * sizeof(float);
	NSUInteger k_len = count * (NSUInteger)wk->rows * sizeof(float);
	NSUInteger v_len = count * (NSUInteger)wv->rows * sizeof(float);
	return gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.x, x_len) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.q, q_len) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.k, k_len) &&
		gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.v, v_len);
}

#include "prefill.h"
#include "encoder.h"


// gllm_decode_project_qkv fuses a prompt chunk's Q, K, and V projections --
// they all read the same normalized input and are otherwise independent of
// one another -- into one command buffer and one CPU/GPU synchronization
// instead of three (gllm_decode_project called once per matrix). Prefill at
// these token counts spends much of its wall time on per-command-buffer
// submission/completion overhead rather than the matmuls themselves; this
// banks the same win gllm_metal_q4k2_silu_batch already does for the FFN's
// Gate/Up/Down, applied to the attention projections. It reuses the
// decoder's already-bound weight handles (set once by gllm_decode_layer),
// the same ones the single-token fused decode step uses -- those are
// prepared unconditionally for any dense-eligible model, unlike the
// standalone per-weight preparation path, which skips GQA-narrow attention
// projections as not worth a standalone dispatch at single-token batch size.
static int gllm_decode_project_qkv(void* ptr, int layer, const float* x, float* q_out, float* k_out, float* v_out, int batch) {
	@autoreleasepool {
		GLLMDecoder* d = ptr;
		if (d == NULL || layer < 0 || layer >= d->layers || batch < 16 || batch > 256) return 0;
		GLLMDecodeLayer* l = &d->layer[layer];
		GLLMMetalWeight* wq = l->w[0];
		GLLMMetalWeight* wk = l->w[1];
		GLLMMetalWeight* wv = l->w[2];
		uint32_t q_quant = l->quant[0], k_quant = l->quant[1], v_quant = l->quant[2];
		if (wq == NULL || wk == NULL || wv == NULL || x == NULL || q_out == NULL || k_out == NULL || v_out == NULL ||
			wq->weights == nil || wk->weights == nil || wv->weights == nil ||
			(q_quant != 4 && q_quant != 6 && q_quant != 8 && q_quant != GLLMDecodeQ41) ||
			(k_quant != 4 && k_quant != 6 && k_quant != 8 && k_quant != GLLMDecodeQ41) ||
			(v_quant != 4 && v_quant != 6 && v_quant != 8 && v_quant != GLLMDecodeQ41) ||
			!gllm_metal_init_q4k() || !gllm_metal_init_q6k() || !gllm_metal_init_q8_0()) {
			return 0;
		}
		// gllm_queue is process-global. Locking its small reusable workspace
		// here matches gllm_metal_q4k2_silu_batch: it avoids retaining Q/K/V
		// scratch per layer and protects two concurrent runners from
		// overlapping writes; the command buffer is already synchronous, so
		// this does not add a GPU synchronization point of its own.
		@synchronized(gllm_queue) {
			if (!gllm_metal_ensure_batch_qkv_buffers(wq, wk, wv, batch)) {
				return 0;
			}
			NSUInteger count = (NSUInteger)batch;
			NSUInteger x_len = count * (NSUInteger)wq->cols * sizeof(float);
			NSUInteger q_len = count * (NSUInteger)wq->rows * sizeof(float);
			NSUInteger k_len = count * (NSUInteger)wk->rows * sizeof(float);
			NSUInteger v_len = count * (NSUInteger)wv->rows * sizeof(float);
			memcpy([gllm_batch_workspace.x contents], x, x_len);

			id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			gllm_metal_encode_quantized_to(enc, wq, q_quant, gllm_batch_workspace.x, gllm_batch_workspace.q, batch, 4);
			gllm_metal_encode_quantized_to(enc, wk, k_quant, gllm_batch_workspace.x, gllm_batch_workspace.k, batch, 4);
			gllm_metal_encode_quantized_to(enc, wv, v_quant, gllm_batch_workspace.x, gllm_batch_workspace.v, batch, 4);
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			int ok = [cb status] == MTLCommandBufferStatusCompleted;
			if (ok) {
				memcpy(q_out, [gllm_batch_workspace.q contents], q_len);
				memcpy(k_out, [gllm_batch_workspace.k contents], k_len);
				memcpy(v_out, [gllm_batch_workspace.v contents], v_len);
			} else {
				strncpy(gllm_error, "Metal batched fused QKV command buffer failed", sizeof(gllm_error) - 1);
			}
			return ok;
		}
	}
}

// gllm_decode_batch_attention computes causal batched multi-head attention
// for one layer over `batch` freshly-projected query positions
// [start_pos, start_pos+batch), against that layer's persistent K/V buffers
// (l->k/l->v -- the same ones the single-token fused decode step uses).
// The caller must have already synced those buffers through position
// start_pos+batch-1 (gllm_decode_cache's existing upload, a plain memcpy for
// a non-shared-KV layer and a no-op when the layer already aliases the CPU
// cache directly). q is a [batch][heads][128] slab, already RoPE-rotated and
// temperature-scaled on the CPU exactly as the existing CPU batch path
// does; out is the same shape, ready for the O projection.
//
// Each (token, head) pair gets its own 32-lane simdgroup, computing the same
// two-pass (exact max, then exp-weighted V sum) softmax attention as the CPU
// reference (onlineAttentionGroup) rather than the chunked partial/merge
// split the single-token decode step uses -- with many independent
// (token, head) work items to parallelize over instead of just one query,
// a chunked merge buys nothing here and recomputing each score twice avoids
// needing per-thread scratch sized to the (highly variable) attended range.
static bool gllm_decode_batch_attention(void* ptr, int layer, const float* q, int start_pos, int batch, float* out) {
	@autoreleasepool {
		GLLMDecoder* d = ptr;
		if (d == NULL || layer < 0 || layer >= d->layers || batch <= 0 || batch > GLLM_BATCH_FFN_MAX_TOKENS ||
			start_pos < 0 || (NSUInteger)(start_pos + batch) > (NSUInteger)d->maxlen || q == NULL || out == NULL) {
			return false;
		}
		GLLMDecodeLayer* l = &d->layer[layer];
		@synchronized(gllm_queue) {
			NSUInteger qLen = (NSUInteger)batch * (NSUInteger)d->heads * 128 * sizeof(float);
			if (!gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.q, qLen) ||
				!gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.attnOut, qLen)) {
				return false;
			}
			memcpy([gllm_batch_workspace.q contents], q, qLen);

			id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			GLLMBatchAttnParams p = {
				(uint32_t)d->heads, (uint32_t)d->kvheads, (uint32_t)(d->kvheads * 128),
				(uint32_t)start_pos, (uint32_t)(l->window > 0 ? l->window : 0), d->scale,
			};
			[enc setComputePipelineState:gllm_dec_pipes[9]];
			[enc setBuffer:gllm_batch_workspace.q offset:0 atIndex:0];
			[enc setBuffer:l->k offset:0 atIndex:1];
			[enc setBuffer:l->v offset:0 atIndex:2];
			[enc setBuffer:gllm_batch_workspace.attnOut offset:0 atIndex:3];
			[enc setBytes:&p length:sizeof(p) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)batch, (NSUInteger)d->heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			bool ok = [cb status] == MTLCommandBufferStatusCompleted;
			if (ok) {
				memcpy(out, [gllm_batch_workspace.attnOut contents], qLen);
			} else {
				strncpy(gllm_error, "Metal batch attention command buffer failed", sizeof(gllm_error) - 1);
			}
			return ok;
		}
	}
}

// gllm_decode_batch_attention_tiled is gllm_decode_batch_attention's causal
// range split into independent 32-position chunks (a two-pass part/merge,
// mirroring dec_attention_part/dec_attention_merge's single-token design)
// instead of one simdgroup serially walking a token's whole causal range.
// For a model with no sliding window (a full prefill's last token attends
// to everything before it, its first token to just itself), that serial
// design means a dispatch's total time is set by its single longest chain
// even though the vast majority of (token, head) pairs finish almost
// immediately -- exactly the shape a long, un-windowed prompt prefill has.
// Splitting the range into chunks gives the GPU scheduler many more,
// evenly-sized independent items to fill idle cores with as short chains
// retire, at the cost of the partial-result scratch buffer's memory and a
// second (merge) dispatch.
static bool gllm_decode_batch_attention_tiled(void* ptr, int layer, const float* q, int start_pos, int batch, float* out) {
	@autoreleasepool {
		GLLMDecoder* d = ptr;
		if (d == NULL || layer < 0 || layer >= d->layers || batch <= 0 || batch > GLLM_BATCH_FFN_MAX_TOKENS ||
			start_pos < 0 || (NSUInteger)(start_pos + batch) > (NSUInteger)d->maxlen || q == NULL || out == NULL) {
			return false;
		}
		GLLMDecodeLayer* l = &d->layer[layer];
		@synchronized(gllm_queue) {
			NSUInteger qLen = (NSUInteger)batch * (NSUInteger)d->heads * 128 * sizeof(float);
			uint32_t window = (uint32_t)(l->window > 0 ? l->window : 0);
			uint32_t lastPos = (uint32_t)(start_pos + batch - 1);
			// Matches dec_batch_attention_part's lo formula exactly: when
			// windowed and lastPos>window, the widest per-token range is
			// [lastPos-window, lastPos], i.e. window+1 positions, not window.
			uint32_t span = (window > 0 && lastPos > window) ? window + 1 : lastPos + 1;
			uint32_t chunks = (span + 31) / 32;
			if (chunks < 1) chunks = 1;
			NSUInteger partialLen = (NSUInteger)batch * (NSUInteger)d->heads * (NSUInteger)chunks * 130 * sizeof(float);
			if (!gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.q, qLen) ||
				!gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.attnOut, qLen) ||
				!gllm_metal_ensure_batch_buffer(&gllm_batch_workspace.attnPartial, partialLen)) {
				return false;
			}
			memcpy([gllm_batch_workspace.q contents], q, qLen);

			id<MTLCommandBuffer> cb = gllm_metal_new_command_buffer();
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			GLLMBatchAttnParams2 p = {
				(uint32_t)d->heads, (uint32_t)d->kvheads, (uint32_t)(d->kvheads * 128),
				(uint32_t)start_pos, window, chunks, d->scale,
			};
			[enc setComputePipelineState:gllm_dec_pipes[10]];
			[enc setBuffer:gllm_batch_workspace.q offset:0 atIndex:0];
			[enc setBuffer:l->k offset:0 atIndex:1];
			[enc setBuffer:l->v offset:0 atIndex:2];
			[enc setBuffer:gllm_batch_workspace.attnPartial offset:0 atIndex:3];
			[enc setBytes:&p length:sizeof(p) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)batch, (NSUInteger)d->heads, (NSUInteger)chunks) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

			[enc setComputePipelineState:gllm_dec_pipes[11]];
			[enc setBuffer:gllm_batch_workspace.attnPartial offset:0 atIndex:0];
			[enc setBuffer:gllm_batch_workspace.attnOut offset:0 atIndex:1];
			[enc setBytes:&p length:sizeof(p) atIndex:2];
			[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)batch, (NSUInteger)d->heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			bool ok = [cb status] == MTLCommandBufferStatusCompleted;
			if (ok) {
				memcpy(out, [gllm_batch_workspace.attnOut contents], qLen);
			} else {
				strncpy(gllm_error, "Metal tiled batch attention command buffer failed", sizeof(gllm_error) - 1);
			}
			return ok;
		}
	}
}
*/
import "C"

import (
	"context"
	_ "embed"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"
	"time"
	"unsafe"
)

type Weight struct {
	ptr  unsafe.Pointer
	rows int
	cols int
}

// HadamardSigns owns one width's signed, normalized Hadamard transform.
type HadamardSigns struct {
	ptr   unsafe.Pointer
	width int
}

// PrepareHadamardSigns uploads one signed byte per input column. A block
// must be a power of two in 128 through 4096 and tile the input width.
func PrepareHadamardSigns(signs []float32, block int) *HadamardSigns {
	if block < 128 || block > 4096 || block&(block-1) != 0 ||
		len(signs) == 0 || len(signs) > math.MaxInt32 || len(signs)%block != 0 {
		return nil
	}
	compact := make([]int8, len(signs))
	for i, sign := range signs {
		if sign != 1 && sign != -1 {
			return nil
		}
		compact[i] = int8(sign)
	}
	scale := float32(1 / math.Sqrt(float64(block)))
	ptr := C.gllm_metal_new_hadamard_signs((*C.int8_t)(unsafe.Pointer(&compact[0])),
		C.uint32_t(len(compact)), C.uint32_t(block), C.float(scale))
	if ptr == nil {
		return nil
	}
	h := &HadamardSigns{ptr: ptr, width: len(signs)}
	runtime.SetFinalizer(h, ReleaseHadamardSigns)
	return h
}

// ReleaseHadamardSigns releases the GPU copy after the last projection.
func ReleaseHadamardSigns(h *HadamardSigns) {
	if h != nil && h.ptr != nil {
		C.gllm_metal_release_hadamard_signs(h.ptr)
		h.ptr = nil
		runtime.SetFinalizer(h, nil)
	}
}

//go:embed iq4_xs.metal
var iq4Source string

//go:embed nemochonk.metal
var nemoSource string

// NemoExperts owns one scratch area for the entire Nano trunk.
type NemoExperts struct {
	// Routed and shared projections can run concurrently. They use
	// disjoint buffers, and Close must wait for both submissions.
	mu, ffnMu sync.Mutex
	ptr       unsafe.Pointer
}

func NewNemoExperts(xxs *[256]uint64, xs *[512]uint64, one *[2048]uint16, two *[1024]uint64) *NemoExperts {
	tables := struct {
		XXS [256]uint64
		XS  [512]uint64
		One [2048]uint16
		Two [1024]uint64
	}{*xxs, *xs, *one, *two}
	source := C.CString(iq4Source + "\n" + nemoSource)
	defer C.free(unsafe.Pointer(source))
	p := C.gllm_nemo_new(source, unsafe.Pointer(&tables), C.size_t(unsafe.Sizeof(tables)))
	if p == nil {
		return nil
	}
	n := &NemoExperts{ptr: p}
	runtime.SetFinalizer(n, (*NemoExperts).Close)
	return n
}

func (n *NemoExperts) Close() {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.ffnMu.Lock()
	defer n.ffnMu.Unlock()
	C.gllm_nemo_free(n.ptr)
	n.ptr = nil
}

// Project applies one or three Nano matrices to the same token slab.
func (n *NemoExperts) Project(weights []*Weight, x []float32, outputs ...[]float32) bool {
	if len(weights) != len(outputs) || (len(weights) != 1 && len(weights) != 3) || weights[0] == nil || weights[0].cols <= 0 {
		return false
	}
	count := len(x) / weights[0].cols
	if count < 1 || count > 64 {
		return false
	}
	var handles [3]unsafe.Pointer
	var out [3]*C.float
	for i, w := range weights {
		if w == nil || w.ptr == nil || w.cols*count != len(x) || w.rows <= 0 || w.rows*count != len(outputs[i]) {
			return false
		}
		handles[i] = w.ptr
		out[i] = (*C.float)(&outputs[i][0])
	}
	n.ffnMu.Lock()
	defer n.ffnMu.Unlock()
	ok := n.ptr != nil && bool(C.gllm_nemo_projections(n.ptr, &handles[0], C.int(len(weights)), C.int(count), (*C.float)(&x[0]), out[0], out[1], out[2]))
	runtime.KeepAlive(weights)
	return ok
}

// NemoState shares page-aligned, pointer-free Go storage with Metal. One
// spare slot receives both histories until the entire block has succeeded.
type NemoState struct {
	data   []float32
	slots  []int
	buffer unsafe.Pointer
	pin    runtime.Pinner
}

const (
	nemoHistory = 3 * 16896
	nemoStride  = nemoHistory + 1536*128
)

func NewNemoState(layers int) *NemoState {
	if layers < 1 || layers > 40 {
		return nil
	}
	page := os.Getpagesize() / 4
	size := ((layers+1)*nemoStride + page - 1) / page * page
	data := make([]float32, size+page-1)
	misalignment := uintptr(unsafe.Pointer(&data[0])) % uintptr(os.Getpagesize())
	offset := (page - int(misalignment)/4) % page
	s := &NemoState{data: data[offset : offset+size], slots: make([]int, layers+1)}
	for i := range s.slots {
		s.slots[i] = i
	}
	s.pin.Pin(&s.data[0])
	s.buffer = C.gllm_nemo_bind((*C.float)(&s.data[0]), C.size_t(size*4))
	if s.buffer == nil {
		s.pin.Unpin()
		return nil
	}
	runtime.SetFinalizer(s, (*NemoState).Close)
	return s
}

func (s *NemoState) Close() {
	if s.buffer == nil {
		return
	}
	runtime.SetFinalizer(s, nil)
	C.gllm_nemo_unbind(s.buffer)
	s.buffer = nil
	s.pin.Unpin()
}

func (s *NemoState) Bytes() int64 { return int64(len(s.data)) * 4 }

func (s *NemoState) Reset() { clear(s.data) }

func (s *NemoState) Layer(layer int) (history, recurrent []float32) {
	base := s.slots[layer] * nemoStride
	return s.data[base : base+nemoHistory : base+nemoHistory], s.data[base+nemoHistory : base+nemoStride : base+nemoStride]
}

// NemoFFN extends a recurrent submission through the shared FFN.
// Streams are updated only if the entire command buffer succeeds.
type NemoFFN struct {
	Up, Down               *Weight
	Streams                [3][]float32
	Mix, Write, Read, Norm []float32
}

// Delta computes a chunk of 24-head Nano recurrent attention. The six
// input matrices and the output projection share one command buffer.
func (n *NemoExperts) Delta(weights [7]*Weight, x, out []float32, state *NemoState, layer int, filter, a, dt, norm []float32, eps, minDecay float32, ffn *NemoFFN) bool {
	const channels = 16896
	count := len(x) / 3072
	if count < 1 || count > 64 || len(x) != count*3072 || len(out) != len(x) ||
		state == nil || state.buffer == nil || layer < 0 || layer >= len(state.slots)-1 || len(filter) != channels*4 ||
		len(a) != 24 || len(dt) != 24 || len(norm) != 1536 {
		return false
	}
	var handles [9]unsafe.Pointer
	for i, rows := range [...]int{3072, 9216, 4608, 1536, 24, 72, 3072} {
		cols := 3072
		if i == 6 {
			cols = 1536
		}
		w := weights[i]
		if w == nil || w.ptr == nil || w.rows != rows || w.cols != cols {
			return false
		}
		handles[i] = w.ptr
	}
	f := func(v []float32) *C.float { return (*C.float)(&v[0]) }
	var s0, s1, s2, ffnNorm *C.float
	var link [16]float32
	if ffn != nil {
		up, down := ffn.Up, ffn.Down
		if up == nil || down == nil || up.ptr == nil || down.ptr == nil ||
			up.cols != 3072 || up.rows != down.cols || down.rows != 3072 ||
			len(ffn.Norm) != 3072 || len(ffn.Mix) != 9 || len(ffn.Write) != 3 || len(ffn.Read) != 3 ||
			len(ffn.Streams[0]) != len(x) || len(ffn.Streams[1]) != len(x) || len(ffn.Streams[2]) != len(x) {
			return false
		}
		handles[7], handles[8] = up.ptr, down.ptr
		s0, s1, s2, ffnNorm = f(ffn.Streams[0]), f(ffn.Streams[1]), f(ffn.Streams[2]), f(ffn.Norm)
		copy(link[:9], ffn.Mix)
		copy(link[9:12], ffn.Write)
		copy(link[12:15], ffn.Read)
		link[15] = eps
	}
	n.ffnMu.Lock()
	defer n.ffnMu.Unlock()
	spare := len(state.slots) - 1
	ok := n.ptr != nil && bool(C.gllm_nemo_delta(n.ptr, &handles[0], C.int(count), f(x), f(out),
		state.buffer, C.int(state.slots[layer]), C.int(state.slots[spare]),
		f(filter), f(a), f(dt), f(norm), C.float(eps), C.float(minDecay),
		s0, s1, s2, f(link[:]), ffnNorm))
	runtime.KeepAlive(ffn)
	if ok {
		state.slots[layer], state.slots[spare] = state.slots[spare], state.slots[layer]
	}
	runtime.KeepAlive(state)
	runtime.KeepAlive(weights)
	return ok
}

// FeedForward runs the up projection, capped squared ReLU and down
// projection without transferring the hidden activation to the CPU.
func (n *NemoExperts) FeedForward(up, down *Weight, x, out []float32) bool {
	if up == nil || up.cols <= 0 {
		return false
	}
	batch := len(x) / up.cols
	if batch > 64 || down == nil || up.ptr == nil || down.ptr == nil || batch*up.cols != len(x) || up.rows != down.cols || batch*down.rows != len(out) || len(x) == 0 || len(out) == 0 {
		return false
	}
	n.ffnMu.Lock()
	defer n.ffnMu.Unlock()
	ok := n.ptr != nil && bool(C.gllm_nemo_ffn(n.ptr, up.ptr, down.ptr, (*C.float)(&x[0]), (*C.float)(&out[0]), C.int(batch)))
	runtime.KeepAlive(up)
	runtime.KeepAlive(down)
	return ok
}

// GGUF type, bytes per 256 weights, and offset within the codebook buffer.
func nemoIQFormat(typ uint32) [3]uint32 {
	switch typ {
	case 16:
		return [3]uint32{typ, 66, 0}
	case 17:
		return [3]uint32{typ, 74, 2048}
	case 19:
		return [3]uint32{typ, 50, 6144}
	case 22:
		return [3]uint32{typ, 82, 10240}
	}
	return [3]uint32{}
}

// NemoRouting optionally extends the IQ expert pass with Q8_0 projections
// on either side of the latent space. Weights already include router scaling.
type NemoRouting struct {
	Compress, Expand *Weight
	Norm, Weights    []float32
	Epsilon          float32
}

func (n *NemoExperts) Eval(up, down []byte, upType, downType uint32, ids []uint32, x, out []float32, route *NemoRouting) bool {
	count := len(ids) / 10
	if count < 1 || count > 64 || len(ids) != 10*count {
		return false
	}
	u, d := nemoIQFormat(upType), nemoIQFormat(downType)
	if u[1] == 0 || d[1] == 0 || len(x) == 0 || len(out) == 0 {
		return false
	}
	var compress, expand unsafe.Pointer
	var norm, weights *C.float
	var eps C.float
	if route != nil {
		a, b := route.Compress, route.Expand
		if a == nil || b == nil || a.ptr == nil || b.ptr == nil ||
			a.cols*count != len(x) || a.rows != 768 || b.cols != 768 || b.rows*count != len(out) ||
			len(route.Norm) != 768 || len(route.Weights) != len(ids) {
			return false
		}
		compress, expand = a.ptr, b.ptr
		norm, weights = (*C.float)(&route.Norm[0]), (*C.float)(&route.Weights[0])
		eps = C.float(route.Epsilon)
	} else if count != 1 || len(x) != 768 || len(out) != 10*768 {
		return false
	}
	const blocks = 768 * 4096 / 256
	for _, id := range ids {
		if uint64(id) >= uint64(len(up)/(blocks*int(u[1]))) || uint64(id) >= uint64(len(down)/(blocks*int(d[1]))) {
			return false
		}
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	formats := [2][3]uint32{u, d}
	ok := n.ptr != nil && bool(C.gllm_nemo_eval(n.ptr,
		(*C.uint8_t)(&up[0]), (*C.uint8_t)(&down[0]),
		(*C.uint32_t)(&ids[0]), (*C.uint32_t)(&formats[0][0]),
		(*C.float)(&x[0]), (*C.float)(&out[0]), compress, expand, norm, weights, eps, C.int(count)))
	runtime.KeepAlive(route)
	return ok
}

//go:embed inkling_experts.metal
var inklingExpertsSource string

//go:embed inkling_experts_batch.metal
var inklingExpertsBatchSource string

var inklingExpertsInit = sync.OnceValue(func() bool {
	source := C.CString(iq4Source + "\n" + inklingExpertsSource + "\n" + inklingExpertsBatchSource)
	defer C.free(unsafe.Pointer(source))
	return bool(C.gllm_metal_init_inkling(source))
})

type InklingExperts struct {
	ptr                  unsafe.Pointer
	dim, hidden, experts int
}

type InklingExpertChoice struct {
	Expert                         int
	Weight, GateUpScale, DownScale float32
}

type InklingExpertBanks struct {
	GateUp, Down           []byte
	GateUpTable, DownTable []byte
	GateUpType, DownType   uint32
	Dim, Hidden, Experts   int
	GateCap, UpCap         float32
}

func inklingQuantLayout(typ uint32) (block, bytes int) {
	switch typ {
	case 8: // Q8_0
		return 32, 34
	case 10: // Q2_K
		return 256, 84
	case 11: // Q3_K
		return 256, 110
	case 12: // Q4_K
		return 256, 144
	case 13: // Q5_K
		return 256, 176
	case 14: // Q6_K
		return 256, 210
	case 17: // IQ2_XS
		return 256, 74
	case 18: // IQ3_XXS
		return 256, 98
	case 20: // IQ4_NL
		return 32, 18
	case 21: // IQ3_S
		return 256, 110
	case 22: // IQ2_S
		return 256, 82
	case 40: // NVFP4
		return 64, 36
	}
	return 0, 0
}

func inklingTableBytes(typ uint32) int {
	switch typ {
	case 17:
		return 512 * 8
	case 18:
		return 256 * 4
	case 21:
		return 512 * 4
	case 22:
		return 1024 * 8
	}
	return 0
}

// PrepareInklingExperts binds a paired gate/up bank and a down bank. With
// noCopy, both slices must refer to OS mappings held until release.
func PrepareInklingExperts(banks InklingExpertBanks, noCopy bool) *InklingExperts {
	if banks.Dim <= 0 || banks.Dim > 16384 || banks.Hidden <= 0 || banks.Hidden > 32768 ||
		banks.Experts <= 0 || banks.Experts > 4096 || !(banks.GateCap > 0 && banks.UpCap > 0) ||
		math.IsInf(float64(banks.GateCap), 0) || math.IsInf(float64(banks.UpCap), 0) ||
		len(banks.GateUpTable) != inklingTableBytes(banks.GateUpType) || len(banks.DownTable) != inklingTableBytes(banks.DownType) {
		return nil
	}
	gateBlock, gateBytes := inklingQuantLayout(banks.GateUpType)
	downBlock, downBytes := inklingQuantLayout(banks.DownType)
	if gateBlock == 0 || downBlock == 0 {
		return nil
	}
	gateUp := quantizedWeightData(banks.GateUp, 2*banks.Hidden*banks.Experts, banks.Dim, gateBlock, gateBytes)
	down := quantizedWeightData(banks.Down, banks.Dim*banks.Experts, banks.Hidden, downBlock, downBytes)
	if len(gateUp) == 0 || len(down) == 0 || !inklingExpertsInit() {
		return nil
	}
	p := C.GLLMInklingParams{
		dim: C.uint32_t(banks.Dim), hidden: C.uint32_t(banks.Hidden),
		gate_up_row_bytes: C.uint32_t(banks.Dim / gateBlock * gateBytes), down_row_bytes: C.uint32_t(banks.Hidden / downBlock * downBytes),
		gate_up_type: C.uint32_t(banks.GateUpType), down_type: C.uint32_t(banks.DownType),
		gate_cap: C.float(banks.GateCap), up_cap: C.float(banks.UpCap),
	}
	ptr := C.gllm_metal_new_inkling(unsafe.Pointer(&gateUp[0]), C.long(len(gateUp)), unsafe.Pointer(&down[0]), C.long(len(down)),
		unsafe.Pointer(unsafe.SliceData(banks.GateUpTable)), C.long(len(banks.GateUpTable)),
		unsafe.Pointer(unsafe.SliceData(banks.DownTable)), C.long(len(banks.DownTable)),
		C.uint32_t(banks.Experts), &p, C.bool(noCopy))
	if ptr == nil {
		return nil
	}
	w := &InklingExperts{ptr: ptr, dim: banks.Dim, hidden: banks.Hidden, experts: banks.Experts}
	runtime.SetFinalizer(w, ReleaseInklingExperts)
	return w
}

// PrepareQwen4Experts binds independent packed gate, up and down tensors.
// Borrowed weights stay file-backed for the lifetime of the expert bank.
func PrepareQwen4Experts(gate, up, down []byte, gateType, downType uint32, dim, hidden, experts int, noCopy bool) *InklingExperts {
	if dim <= 0 || dim > 16384 || hidden <= 0 || hidden > 32768 || experts <= 0 || experts > 4096 ||
		(gateType != 12 && gateType != 23) || (downType != 12 && downType != 14) {
		return nil
	}
	gateBytes := 144
	if gateType == 23 { // IQ4_XS
		gateBytes = 136
	}
	_, downBytes := inklingQuantLayout(downType)
	gateRows := hidden * experts
	gate = quantizedWeightData(gate, gateRows, dim, 256, gateBytes)
	up = quantizedWeightData(up, gateRows, dim, 256, gateBytes)
	down = quantizedWeightData(down, dim*experts, hidden, 256, downBytes)
	if len(gate) == 0 || len(up) == 0 || len(down) == 0 || !inklingExpertsInit() {
		return nil
	}
	p := C.GLLMInklingParams{
		dim: C.uint32_t(dim), hidden: C.uint32_t(hidden),
		gate_up_row_bytes: C.uint32_t(dim / 256 * gateBytes), down_row_bytes: C.uint32_t(hidden / 256 * downBytes),
		gate_up_type: C.uint32_t(gateType), down_type: C.uint32_t(downType),
	}
	ptr := C.gllm_metal_new_qwen4_experts(unsafe.Pointer(&gate[0]), unsafe.Pointer(&up[0]), C.long(len(gate)),
		unsafe.Pointer(&down[0]), C.long(len(down)), C.uint32_t(experts), &p, C.bool(noCopy))
	if ptr == nil {
		return nil
	}
	w := &InklingExperts{ptr: ptr, dim: dim, hidden: hidden, experts: experts}
	runtime.SetFinalizer(w, ReleaseInklingExperts)
	return w
}

func ReleaseInklingExperts(w *InklingExperts) {
	if w == nil || w.ptr == nil {
		return
	}
	C.gllm_metal_release_inkling(w.ptr)
	w.ptr = nil
	runtime.SetFinalizer(w, nil)
}

func (w *InklingExperts) CanBatch(batch, expertsUsed int) bool {
	if w == nil || w.ptr == nil || batch < 1 || batch > C.GLLM_INKLING_BATCH || expertsUsed < 1 || expertsUsed > C.GLLM_INKLING_MAX_EXPERTS {
		return false
	}
	pairs := batch * expertsUsed
	return 8*batch*w.dim+pairs*(4*(w.dim+w.hidden)+C.sizeof_GLLMInklingChoice) <= C.GLLM_INKLING_SCRATCH
}

var inklingRoutePool = sync.Pool{New: func() any {
	return new([C.GLLM_INKLING_MAX_EXPERTS * C.GLLM_INKLING_BATCH]C.GLLMInklingChoice)
}}

// MatvecInklingExperts batches routed expert work while keeping each token's
// reduction in its original expert rank order.
func MatvecInklingExperts(w *InklingExperts, x []float32, batch, expertsUsed int, choices []InklingExpertChoice, out []float32) bool {
	if !w.CanBatch(batch, expertsUsed) || len(x) != batch*w.dim || len(out) < batch*w.dim || len(choices) != batch*expertsUsed {
		return false
	}
	storage := inklingRoutePool.Get().(*[C.GLLM_INKLING_MAX_EXPERTS * C.GLLM_INKLING_BATCH]C.GLLMInklingChoice)
	defer inklingRoutePool.Put(storage)
	route := storage[:len(choices)]
	for i, c := range choices {
		if c.Expert < 0 || c.Expert >= w.experts {
			return false
		}
		route[i] = C.GLLMInklingChoice{expert: C.uint32_t(c.Expert), slot: C.uint32_t(i), weight: C.float(c.Weight),
			gate_up_scale: C.float(c.GateUpScale), down_scale: C.float(c.DownScale)}
	}
	if batch > 1 {
		// Consecutive dispatch rows for the same expert can reuse packed
		// planes from cache. Slot preserves the original reduction order.
		slices.SortFunc(route, func(a, b C.GLLMInklingChoice) int { return int(a.expert) - int(b.expert) })
	}
	ok := C.gllm_metal_inkling_experts(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), &route[0], C.uint32_t(expertsUsed), C.uint32_t(batch),
		(*C.float)(unsafe.Pointer(&out[0])))
	runtime.KeepAlive(w)
	return bool(ok)
}

// MatvecQwen4RoutedExperts exercises the resident router and expert encoder.
func MatvecQwen4RoutedExperts(w *InklingExperts, router, in []float32, batch, topK int, scale float32, out []float32) bool {
	if !w.CanBatch(batch, topK) || topK > w.experts || len(router) != w.dim*w.experts || len(in) != w.dim*batch || len(out) < len(in) {
		return false
	}
	ok := C.gllm_qwen4_routed_expert_matvec(w.ptr, floatPtr(router), C.uint32_t(topK), C.float(scale), floatPtr(in), C.uint32_t(batch), floatPtr(out))
	runtime.KeepAlive(w)
	return bool(ok)
}

//go:embed qwen4_delta.metal
var qwen4DeltaSource string

var qwen4DeltaInit = sync.OnceValue(func() bool {
	source := C.CString(qwen4DeltaSource)
	defer C.free(unsafe.Pointer(source))
	return bool(C.gllm_qwen4_delta_init(source))
})

type Qwen4Delta struct {
	ptr             unsafe.Pointer
	channels, heads int
}

func PrepareQwen4Delta(conv, a, dt, norm []float32, heads, groups int, eps float32) *Qwen4Delta {
	if heads <= 0 || heads > 256 || groups <= 0 || heads%groups != 0 || !(eps > 0) || math.IsInf(float64(eps), 0) {
		return nil
	}
	channels := 128 * (heads + 2*groups)
	if len(conv) != 4*channels || len(a) != heads || len(dt) != heads || len(norm) != 128 || !qwen4DeltaInit() {
		return nil
	}
	ptr := C.gllm_qwen4_delta_new(floatPtr(conv), floatPtr(a), floatPtr(dt), floatPtr(norm), C.uint32_t(heads), C.uint32_t(groups), C.float(eps))
	if ptr == nil {
		return nil
	}
	w := &Qwen4Delta{ptr: ptr, channels: channels, heads: heads}
	runtime.SetFinalizer(w, ReleaseQwen4Delta)
	return w
}

func ReleaseQwen4Delta(w *Qwen4Delta) {
	if w != nil && w.ptr != nil {
		C.gllm_qwen4_delta_release(w.ptr)
		w.ptr = nil
		runtime.SetFinalizer(w, nil)
	}
}

func Qwen4DeltaStep(w *Qwen4Delta, qkv, gate, alpha, beta, out []float32) (time.Duration, bool) {
	if w == nil || w.ptr == nil || len(qkv) != w.channels || len(gate) != 128*w.heads || len(out) != len(gate) || len(alpha) != w.heads || len(beta) != w.heads {
		return 0, false
	}
	var elapsed C.double
	ok := C.gllm_qwen4_delta_step(w.ptr, floatPtr(qkv), floatPtr(gate), floatPtr(alpha), floatPtr(beta), floatPtr(out), &elapsed)
	runtime.KeepAlive(w)
	return time.Duration(float64(elapsed) * float64(time.Second)), bool(ok)
}

func ReadQwen4DeltaState(w *Qwen4Delta, conv, state []float32) bool {
	if w == nil || w.ptr == nil || len(conv) != 3*w.channels || len(state) != 128*128*w.heads {
		return false
	}
	ok := C.gllm_qwen4_delta_state(w.ptr, floatPtr(conv), floatPtr(state))
	runtime.KeepAlive(w)
	return bool(ok)
}

//go:embed qwen4_ple.metal
var qwen4PLESource string

var qwen4PLEInit = sync.OnceValue(func() bool {
	source := C.CString(qwen4PLESource)
	defer C.free(unsafe.Pointer(source))
	return bool(C.gllm_qwen4_ple_init(source))
})

type Qwen4PLE struct {
	ptr                unsafe.Pointer
	key, value         *Weight
	dim, streams, ring int
}

func NewQwen4PLE(dim, streams, kernel, dilation int, eps float32, normKey, normQuery, normConv, conv []float32, key, value Qwen4GraphWeight) *Qwen4PLE {
	if dim <= 0 || dim > 8192 || streams <= 0 || streams > 16 || kernel <= 0 || kernel > 16 ||
		dilation <= 0 || dilation > 16 || key.Weight == nil || value.Weight == nil || !(eps > 0) || math.IsInf(float64(eps), 0) {
		return nil
	}
	wide := dim * streams
	if len(normKey) != wide || len(normQuery) != wide || len(normConv) != wide || len(conv) != wide*kernel || !qwen4PLEInit() {
		return nil
	}
	ptr := C.gllm_qwen4_ple_new_handle(key.Weight.ptr, value.Weight.ptr, C.uint32_t(key.Type), C.uint32_t(value.Type),
		C.uint32_t(dim), C.uint32_t(streams), C.uint32_t(kernel), C.uint32_t(dilation),
		C.float(eps), floatPtr(normKey), floatPtr(normQuery), floatPtr(normConv), floatPtr(conv))
	if ptr == nil {
		return nil
	}
	return &Qwen4PLE{ptr: ptr, key: key.Weight, value: value.Weight, dim: dim, streams: streams, ring: (kernel - 1) * dilation * wide}
}

func (h *Qwen4PLE) Close() {
	if h != nil && h.ptr != nil {
		C.gllm_qwen4_ple_release(h.ptr)
		h.ptr = nil
		h.key, h.value = nil, nil
	}
}

func (h *Qwen4PLE) Run(embeddings, rows []float32, start int, prefix []float32) bool {
	if h == nil || h.ptr == nil || start < 0 || uint64(start) > math.MaxUint32 || len(embeddings) == 0 ||
		len(embeddings)%h.dim != 0 || (start != 0 || len(prefix) != 0) && len(prefix) != h.ring {
		return false
	}
	count := len(embeddings) / h.dim
	if uint64(start)+uint64(count) > math.MaxUint32 || len(rows)%(h.dim*h.streams) != 0 || len(rows)/(h.dim*h.streams) != count {
		return false
	}
	ok := C.gllm_qwen4_ple_run(h.ptr, floatPtr(embeddings), floatPtr(rows), C.uint32_t(count), C.uint32_t(start), floatPtr(prefix))
	runtime.KeepAlive(h)
	return bool(ok)
}

//go:embed qwen4_hc.metal
var qwen4HCSource string

var qwen4HCInit = sync.OnceValue(func() bool {
	source := C.CString(qwen4HCSource)
	defer C.free(unsafe.Pointer(source))
	return bool(C.gllm_qwen4_hc_init(source))
})

//go:embed qwen4_head.metal
var qwen4HeadSource string

var qwen4HeadInit = sync.OnceValue(func() bool {
	source := C.CString(qwen4HeadSource)
	defer C.free(unsafe.Pointer(source))
	return bool(C.gllm_qwen4_head_init(source))
})

func Qwen4HeadProject(w *Weight, x, out []float32, candidate bool) (float64, bool) {
	if w == nil || w.ptr == nil || len(x) != 2048 || w.cols != len(x) || len(out) != w.rows || !qwen4HeadInit() {
		return 0, false
	}
	var seconds C.double
	ok := C.gllm_qwen4_head_project(w.ptr, floatPtr(x), floatPtr(out), C.bool(candidate), &seconds)
	runtime.KeepAlive(w)
	return float64(seconds), bool(ok)
}

type Qwen4HC struct {
	ptr          unsafe.Pointer
	down, up     *Weight
	dim, streams int
}

func NewQwen4HC(dim, streams int, eps float32, gamma []float32, down, up Qwen4GraphWeight) *Qwen4HC {
	if dim <= 0 || streams <= 0 || streams > 16 || dim > math.MaxInt32/streams || len(gamma) != dim*streams ||
		down.Weight == nil || up.Weight == nil || !qwen4HCInit() {
		return nil
	}
	ptr := C.gllm_qwen4_hc_new(down.Weight.ptr, up.Weight.ptr, C.uint32_t(down.Type), C.uint32_t(up.Type),
		C.uint32_t(dim), C.uint32_t(streams), C.float(eps), floatPtr(gamma))
	if ptr == nil {
		return nil
	}
	return &Qwen4HC{ptr: ptr, down: down.Weight, up: up.Weight, dim: dim, streams: streams}
}

func (h *Qwen4HC) Step(residual, mixed, update []float32) (float64, bool) {
	if h == nil || h.ptr == nil || len(residual) != h.dim*h.streams || len(mixed) != h.dim || len(update) != 0 && len(update) != h.dim {
		return 0, false
	}
	var seconds C.double
	ok := C.gllm_qwen4_hc_step(h.ptr, floatPtr(residual), floatPtr(mixed), floatPtr(update), &seconds)
	runtime.KeepAlive(h)
	return float64(seconds), bool(ok)
}

func (h *Qwen4HC) Close() {
	if h != nil && h.ptr != nil {
		C.gllm_qwen4_hc_release(h.ptr)
		h.ptr = nil
		h.down, h.up = nil, nil
	}
}

//go:embed qwen4_qsa.metal
var qwen4AttentionSource string

var qwen4AttentionInit = sync.OnceValue(func() bool {
	source := C.CString(qwen4AttentionSource)
	defer C.free(unsafe.Pointer(source))
	return bool(C.gllm_qwen4_attention_init(source))
})

// Qwen4Attention uses the dense path while every QSA index block is visible.
// The cache holds position-major K and V rows. Only its final row is written.
func Qwen4Attention(heads, kvHeads, width int, epsilon, scale float32, q, k, v, cache, norm, rope, out []float32) bool {
	if heads <= 0 || heads > 64 || kvHeads <= 0 || heads%kvHeads != 0 || width < 4 || width > 256 || width%4 != 0 ||
		len(q) != 2*heads*width || len(k) != kvHeads*width || len(v) != len(k) || len(cache)%(2*len(k)) != 0 ||
		len(norm) != 2*width || len(rope) > width || len(rope)%2 != 0 || len(out) != heads*width {
		return false
	}
	positions := len(cache) / (2 * len(k))
	if positions < 1 || positions > 2048 || !(epsilon > 0) || !(scale > 0) || !qwen4AttentionInit() {
		return false
	}
	p := C.GLLMQwen4Attention{heads: C.uint32_t(heads), kv_heads: C.uint32_t(kvHeads), width: C.uint32_t(width),
		positions: C.uint32_t(positions), rope_pairs: C.uint32_t(len(rope) / 2), epsilon: C.float(epsilon), scale: C.float(scale)}
	if len(rope) == 0 {
		rope = []float32{1, 0}
	}
	return bool(C.gllm_qwen4_attention_run(&p, floatPtr(q), floatPtr(k), floatPtr(v), floatPtr(cache), floatPtr(norm), floatPtr(rope), floatPtr(out)))
}

// Qwen4GraphConfig describes the published fused layout. The graph covers
// dense visibility up to the point where QSA starts pruning old blocks.
type Qwen4GraphConfig struct {
	Dim, Streams, Rank, Layers, RecurrentSlots, AttentionSlots  int
	Heads, KVHeads, HeadDim, RopePairs, DeltaHeads, DeltaGroups int
	Epsilon, QSAScale                                           float32
	PLELayer                                                    int
}

type Qwen4GraphWeight struct {
	Weight *Weight
	Type   uint32
}

type Qwen4Graph struct {
	ptr            unsafe.Pointer
	cfg            Qwen4GraphConfig
	vocab, pleRing int
}

func NewQwen4Graph(cfg Qwen4GraphConfig, headDown, headUp Qwen4GraphWeight, gamma []float32, output Qwen4GraphWeight, ple *Qwen4PLE) *Qwen4Graph {
	if cfg.Dim <= 0 || cfg.Dim > 8192 || cfg.Streams <= 0 || cfg.Streams > 16 || len(gamma) != cfg.Dim*cfg.Streams ||
		headDown.Weight == nil || headUp.Weight == nil || output.Weight == nil || !inklingGraphInit() ||
		!qwen4HCInit() || !qwen4DeltaInit() || !qwen4AttentionInit() || !bool(C.gllm_qwen4_graph_init()) {
		return nil
	}
	if output.Type == 14 && output.Weight.cols == 2048 {
		qwen4HeadInit()
	}
	p := C.GLLMQwen4GraphConfig{
		dim: C.uint32_t(cfg.Dim), streams: C.uint32_t(cfg.Streams), rank: C.uint32_t(cfg.Rank), layers: C.uint32_t(cfg.Layers),
		recurrent_slots: C.uint32_t(cfg.RecurrentSlots), attention_slots: C.uint32_t(cfg.AttentionSlots),
		heads: C.uint32_t(cfg.Heads), kv_heads: C.uint32_t(cfg.KVHeads), head_dim: C.uint32_t(cfg.HeadDim), rope_pairs: C.uint32_t(cfg.RopePairs),
		delta_heads: C.uint32_t(cfg.DeltaHeads), delta_groups: C.uint32_t(cfg.DeltaGroups), epsilon: C.float(cfg.Epsilon),
		qsa_scale: C.float(cfg.QSAScale), ple_layer: C.int32_t(cfg.PLELayer),
	}
	var plePtr unsafe.Pointer
	var pleRing int
	if ple != nil {
		plePtr, pleRing = ple.ptr, ple.ring
	}
	ptr := C.gllm_qwen4_graph_new(&p, headDown.Weight.ptr, headUp.Weight.ptr, C.uint32_t(headDown.Type), C.uint32_t(headUp.Type),
		floatPtr(gamma), output.Weight.ptr, C.uint32_t(output.Type), plePtr)
	if ptr == nil {
		return nil
	}
	return &Qwen4Graph{ptr: ptr, cfg: cfg, vocab: output.Weight.rows, pleRing: pleRing}
}

func (g *Qwen4Graph) SetLayer(i int, recurrent bool, slot int, weights [12]Qwen4GraphWeight, normals, constants []float32, bank *InklingExperts,
	router []float32, routerBorrow bool, topK int, routeScale float32) bool {
	if g == nil || g.ptr == nil || i < 0 || i >= g.cfg.Layers || slot < 0 || bank == nil || len(normals) != 2*g.cfg.Dim*g.cfg.Streams || len(router) != bank.dim*bank.experts {
		return false
	}
	expectedConstants := 2 * g.cfg.HeadDim
	if recurrent {
		expectedConstants = 4*128*(g.cfg.DeltaHeads+2*g.cfg.DeltaGroups) + 2*g.cfg.DeltaHeads + 128
	}
	if len(constants) != expectedConstants || topK <= 0 || topK > bank.experts {
		return false
	}
	var ptrs [12]unsafe.Pointer
	var types [12]C.uint32_t
	for j, w := range weights {
		if w.Weight != nil {
			ptrs[j], types[j] = w.Weight.ptr, C.uint32_t(w.Type)
		}
	}
	ok := C.gllm_qwen4_graph_layer(g.ptr, C.uint32_t(i), C.bool(recurrent), C.uint32_t(slot), &ptrs[0], &types[0], floatPtr(normals), floatPtr(constants),
		bank.ptr, floatPtr(router), C.bool(routerBorrow), C.uint32_t(topK), C.float(routeScale))
	runtime.KeepAlive(weights)
	runtime.KeepAlive(bank)
	return bool(ok)
}

func (g *Qwen4Graph) Close() {
	if g != nil && g.ptr != nil {
		C.gllm_qwen4_graph_release(g.ptr)
		g.ptr = nil
	}
}

func qwen4PrefillShape(w Qwen4GraphWeight, batch int) bool {
	return w.Weight != nil && w.Weight.ptr != nil && batch >= 2 && batch <= int(C.GLLM_QWEN4_PREFILL_MAX) &&
		w.Weight.rows > 0 && w.Weight.cols > 0 &&
		w.Weight.rows <= int(C.GLLM_QWEN4_PREFILL_FLOATS)/batch &&
		w.Weight.cols <= int(C.GLLM_QWEN4_PREFILL_FLOATS)/batch && inklingGraphProjection(w.Type)
}

// Qwen4PrefillInputs submits independent input projections together. It reuses
// existing prepared weights and queue scratch, retaining FP32 activations.
// Invalid buffers or a failed submission leave both output slices untouched.
func Qwen4PrefillInputs(qkv, beta Qwen4GraphWeight, input, qkvOut, betaOut []float32, batch int) bool {
	if !qwen4PrefillShape(qkv, batch) || !qwen4PrefillShape(beta, batch) || qkv.Weight.cols != beta.Weight.cols ||
		len(input) != batch*qkv.Weight.cols || len(qkvOut) != batch*qkv.Weight.rows || len(betaOut) != batch*beta.Weight.rows ||
		!inklingGraphInit() {
		return false
	}
	ok := C.gllm_qwen4_prefill_inputs_raw(qkv.Weight.ptr, C.uint32_t(qkv.Type), beta.Weight.ptr, C.uint32_t(beta.Type),
		floatPtr(input), floatPtr(qkvOut), floatPtr(betaOut), C.uint32_t(batch))
	runtime.KeepAlive(qkv)
	runtime.KeepAlive(beta)
	return bool(ok)
}

// Qwen4PrefillOutput accepts the consumed QKV slab's row stride, so packing
// DeltaNet outputs does not add another retained Go activation slab.
func Qwen4PrefillOutput(weight Qwen4GraphWeight, input []float32, stride int, output []float32, batch int) bool {
	if !qwen4PrefillShape(weight, batch) || stride < weight.Weight.cols || stride > int(C.GLLM_QWEN4_PREFILL_FLOATS)/batch ||
		len(input) < (batch-1)*stride+weight.Weight.cols || len(output) != batch*weight.Weight.rows || !inklingGraphInit() {
		return false
	}
	ok := C.gllm_qwen4_prefill_output_raw(weight.Weight.ptr, C.uint32_t(weight.Type), floatPtr(input),
		C.uint32_t(stride), floatPtr(output), C.uint32_t(batch))
	runtime.KeepAlive(weight)
	return bool(ok)
}

func (g *Qwen4Graph) deltaPrefillReady(layer, batch int) bool {
	return g != nil && g.ptr != nil && layer >= 0 && layer < g.cfg.Layers && batch >= 2 && batch <= int(C.GLLM_QWEN4_PREFILL_MAX) &&
		g.cfg.Dim > 0 && g.cfg.Dim <= 8192 && g.cfg.DeltaHeads > 0 && g.cfg.DeltaHeads <= 256 &&
		g.cfg.DeltaGroups > 0 && g.cfg.DeltaGroups <= 256
}

// DeltaInputsBatch borrows one recurrent layer's already prepared projections.
// It changes neither CPU recurrence nor the resident graph's request state.
func (g *Qwen4Graph) DeltaInputsBatch(layer int, input, qkvOut, betaOut []float32, batch int) bool {
	if !g.deltaPrefillReady(layer, batch) || len(input) != batch*g.cfg.Dim ||
		len(qkvOut) != batch*256*(g.cfg.DeltaHeads+g.cfg.DeltaGroups) || len(betaOut) != batch*2*g.cfg.DeltaHeads {
		return false
	}
	ok := C.gllm_qwen4_graph_prefill_inputs(g.ptr, C.uint32_t(layer), floatPtr(input), floatPtr(qkvOut), floatPtr(betaOut), C.uint32_t(batch))
	runtime.KeepAlive(g)
	return bool(ok)
}

func (g *Qwen4Graph) DeltaOutputBatch(layer int, input []float32, stride int, output []float32, batch int) bool {
	if !g.deltaPrefillReady(layer, batch) || stride < 128*g.cfg.DeltaHeads || stride > int(C.GLLM_QWEN4_PREFILL_FLOATS)/batch ||
		len(input) < (batch-1)*stride+128*g.cfg.DeltaHeads || len(output) != batch*g.cfg.Dim {
		return false
	}
	ok := C.gllm_qwen4_graph_prefill_output(g.ptr, C.uint32_t(layer), floatPtr(input), C.uint32_t(stride), floatPtr(output), C.uint32_t(batch))
	runtime.KeepAlive(g)
	return bool(ok)
}

type Qwen4GraphState struct {
	ptr      unsafe.Pointer
	graph    *Qwen4Graph
	capacity int
}

type Qwen4GraphStats struct {
	EncodeMS, WaitMS, GPUMS, ResidencySetupMS float64
	ResidencyBytes                            uint64
	Steps                                     int
}

func (s *Qwen4GraphState) Stats() Qwen4GraphStats {
	var result Qwen4GraphStats
	var c C.GLLMQwen4GraphStats
	if s == nil || s.ptr == nil || !bool(C.gllm_qwen4_graph_stats(s.ptr, &c)) {
		return result
	}
	return Qwen4GraphStats{EncodeMS: float64(c.encode_ms), WaitMS: float64(c.wait_ms), GPUMS: float64(c.gpu_ms),
		ResidencySetupMS: float64(c.residency_setup_ms), ResidencyBytes: uint64(c.residency_bytes), Steps: int(c.steps)}
}

func (g *Qwen4Graph) NewState(capacity int) *Qwen4GraphState {
	if g == nil || g.ptr == nil || capacity <= 0 || capacity > 2048 {
		return nil
	}
	ptr := C.gllm_qwen4_graph_state_new(g.ptr, C.uint32_t(capacity))
	if ptr == nil {
		return nil
	}
	return &Qwen4GraphState{ptr: ptr, graph: g, capacity: capacity}
}

func (s *Qwen4GraphState) Close() {
	if s != nil && s.ptr != nil {
		C.gllm_qwen4_graph_state_release(s.ptr)
		s.ptr = nil
	}
}

func (s *Qwen4GraphState) Rewind(keepResidency bool) bool {
	return s != nil && s.ptr != nil && bool(C.gllm_qwen4_graph_state_rewind(s.ptr, C.bool(keepResidency)))
}

func (s *Qwen4GraphState) RefreshResidency() bool {
	return s != nil && s.ptr != nil && bool(C.gllm_qwen4_graph_refresh_residency(s.ptr))
}

func (s *Qwen4GraphState) UploadDelta(conv, state []float32) bool {
	c := s.graph.cfg
	if s.ptr == nil || len(conv) != 3*128*(c.DeltaHeads+2*c.DeltaGroups)*c.RecurrentSlots || len(state) != 128*128*c.DeltaHeads*c.RecurrentSlots {
		return false
	}
	return bool(C.gllm_qwen4_graph_upload_delta(s.ptr, floatPtr(conv), floatPtr(state)))
}

func (s *Qwen4GraphState) UploadAttention(slot, position int, kv []float32) bool {
	c := s.graph.cfg
	width := 2 * c.KVHeads * c.HeadDim
	if s.ptr == nil || slot < 0 || slot >= c.AttentionSlots || position < 0 || position >= s.capacity || len(kv)%width != 0 || len(kv)/width > s.capacity-position {
		return false
	}
	return bool(C.gllm_qwen4_graph_upload_attention(s.ptr, C.uint32_t(slot), C.uint32_t(position), C.uint32_t(len(kv)/width), floatPtr(kv)))
}

func (s *Qwen4GraphState) UploadPLE(conv []float32) bool {
	if s.ptr == nil || s.graph.pleRing == 0 || len(conv) != s.graph.pleRing {
		return false
	}
	return bool(C.gllm_qwen4_graph_upload_ple(s.ptr, floatPtr(conv)))
}

func (s *Qwen4GraphState) SetPosition(pos int) bool {
	return s.ptr != nil && pos >= 0 && pos < s.capacity && bool(C.gllm_qwen4_graph_position(s.ptr, C.uint32_t(pos)))
}

func (s *Qwen4GraphState) Step(pos int, embedding, pleEmbedding, rope []float32, recent []uint32, repeatPenalty float32, logits []float32) (uint32, bool) {
	return s.step(pos, embedding, pleEmbedding, rope, recent, repeatPenalty, true, logits)
}

func (s *Qwen4GraphState) PrefillStep(pos int, embedding, pleEmbedding, rope []float32) bool {
	_, ok := s.step(pos, embedding, pleEmbedding, rope, nil, 1, false, nil)
	return ok
}

func (s *Qwen4GraphState) step(pos int, embedding, pleEmbedding, rope []float32, recent []uint32, repeatPenalty float32, project bool, logits []float32) (uint32, bool) {
	g := s.graph
	if s.ptr == nil || pos < 0 || pos >= s.capacity || len(embedding) != g.cfg.Dim || len(rope) != 2*g.cfg.RopePairs ||
		g.cfg.PLELayer >= 0 && len(pleEmbedding) != g.cfg.Dim || len(logits) != 0 && len(logits) != g.vocab {
		return 0, false
	}
	recent = recent[max(0, len(recent)-int(C.GLLM_REPEAT_WINDOW)):]
	var id C.uint32_t
	var selected *C.uint32_t
	if project {
		selected = &id
	}
	ok := C.gllm_qwen4_graph_step(g.ptr, s.ptr, C.uint32_t(pos), floatPtr(embedding), floatPtr(pleEmbedding), floatPtr(rope),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(recent))), C.uint32_t(len(recent)), C.float(repeatPenalty), C.bool(project), selected, floatPtr(logits))
	runtime.KeepAlive(s)
	return uint32(id), bool(ok)
}

//go:embed inkling_graph.metal
var inklingGraphSource string

//go:embed inkling_graph_attention.metal
var inklingGraphAttentionSource string

//go:embed inkling_graph_residual.metal
var inklingGraphResidualSource string

var inklingGraphInit = sync.OnceValue(func() bool {
	if !inklingExpertsInit() {
		return false
	}
	source := C.CString(inklingGraphSource + "\n" + inklingGraphAttentionSource + "\n" + inklingGraphResidualSource)
	defer C.free(unsafe.Pointer(source))
	return bool(C.gllm_ig_init(source))
})

type InklingGraphConfig struct {
	Dim, Heads, KVHeads, HeadDim, RelDim, ConvWidth, Window int
	Layers, LoopStart, LoopEnd, LoopCount, BlockSize        int
	Hidden, Experts, TopK, Vocab                            int
	Epsilon, QKClip, RelClip                                float32
}

type InklingGraphLayer struct {
	Matrices                      [9]*Weight
	MatrixTypes                   [9]uint32
	Controls                      [12]*Weight
	Local                         bool
	Extent                        int
	Vectors                       []float32
	Offsets                       [14]uint32
	Experts                       *InklingExperts
	Router, Correction, GateScale []float32
	DownScale                     []float32
	Scale                         float32
}

type InklingGraph struct {
	ptr    unsafe.Pointer
	cfg    InklingGraphConfig
	visits int
	ready  int
	// The native graph borrows these Go-owned handles. Hold references
	// until the graph is released, including while encoding a command.
	weights []*Weight
	banks   []*InklingExperts
}

func PrepareInklingF32(data []float32, rows, cols int, borrow bool) *Weight {
	if rows <= 0 || cols <= 0 || rows > math.MaxInt32 || cols > math.MaxInt32/4 ||
		len(data)%cols != 0 || len(data)/cols != rows || !inklingGraphInit() {
		return nil
	}
	ptr := C.gllm_ig_f32_weight(unsafe.Pointer(&data[0]), C.size_t(len(data)*4), C.uint32_t(rows), C.uint32_t(cols), C.bool(borrow))
	if ptr == nil {
		return nil
	}
	w := &Weight{ptr: ptr, rows: rows, cols: cols}
	runtime.SetFinalizer(w, Release)
	return w
}

func inklingGraphProjection(typ uint32) bool {
	switch typ {
	case 0, 8, 12, 13, 14, 30:
		return true
	}
	return false
}

func NewInklingGraph(cfg InklingGraphConfig, head *Weight, headType uint32, finalWeights []float32) *InklingGraph {
	if head == nil || head.ptr == nil || !inklingGraphProjection(headType) ||
		cfg.Dim <= 0 || cfg.Dim > 16384 || cfg.Heads <= 0 || cfg.Heads > 256 || cfg.KVHeads <= 0 ||
		cfg.Heads%cfg.KVHeads != 0 || cfg.HeadDim <= 0 || cfg.HeadDim > 256 || cfg.RelDim <= 0 || cfg.RelDim > 256 ||
		cfg.ConvWidth < 2 || cfg.ConvWidth > 64 || cfg.Window <= 0 || cfg.Window > math.MaxInt32 ||
		cfg.Layers <= 0 || cfg.Layers > 512 || cfg.LoopStart <= 0 || cfg.LoopStart >= cfg.LoopEnd ||
		cfg.LoopEnd > cfg.Layers || cfg.LoopCount <= 0 || cfg.LoopCount > 512 || cfg.BlockSize <= 0 ||
		cfg.BlockSize > cfg.Layers || cfg.LoopStart%cfg.BlockSize != 0 ||
		cfg.Hidden <= 0 || cfg.Hidden > 32768 || cfg.Experts <= 0 || cfg.Experts > 4096 ||
		cfg.TopK <= 0 || cfg.TopK > 32 || cfg.TopK > cfg.Experts ||
		cfg.Vocab <= 0 || cfg.Vocab > head.rows || cfg.Dim != head.cols || len(finalWeights) != 2*cfg.Dim ||
		!(cfg.Epsilon > 0 && cfg.QKClip > 0 && cfg.RelClip > 0) || !inklingGraphInit() {
		return nil
	}
	visits := cfg.Layers + (cfg.LoopCount-1)*(cfg.LoopEnd-cfg.LoopStart)
	if visits > 512 {
		return nil
	}
	p := C.GLLMInklingGraphConfig{
		dim: C.uint32_t(cfg.Dim), heads: C.uint32_t(cfg.Heads), kv_heads: C.uint32_t(cfg.KVHeads),
		head_dim: C.uint32_t(cfg.HeadDim), rel_dim: C.uint32_t(cfg.RelDim), conv_width: C.uint32_t(cfg.ConvWidth),
		window: C.uint32_t(cfg.Window), layers: C.uint32_t(cfg.Layers), loop_start: C.uint32_t(cfg.LoopStart),
		loop_end: C.uint32_t(cfg.LoopEnd), loop_count: C.uint32_t(cfg.LoopCount), block_size: C.uint32_t(cfg.BlockSize),
		hidden: C.uint32_t(cfg.Hidden), experts: C.uint32_t(cfg.Experts), top_k: C.uint32_t(cfg.TopK),
		vocab: C.uint32_t(cfg.Vocab), epsilon: C.float(cfg.Epsilon), qk_clip: C.float(cfg.QKClip), rel_clip: C.float(cfg.RelClip),
	}
	ptr := C.gllm_ig_new(&p, head.ptr, C.uint32_t(headType), floatPtr(finalWeights))
	if ptr == nil {
		return nil
	}
	g := &InklingGraph{ptr: ptr, cfg: cfg, visits: visits, weights: []*Weight{head}}
	runtime.SetFinalizer(g, ReleaseInklingGraph)
	return g
}

func floatPtr(v []float32) *C.float {
	if len(v) == 0 {
		return nil
	}
	return (*C.float)(unsafe.Pointer(&v[0]))
}

func (g *InklingGraph) SetLayer(index int, layer InklingGraphLayer) bool {
	if g == nil || g.ptr == nil || index != g.ready || index >= g.cfg.Layers {
		return false
	}
	c := g.cfg
	nq, nk := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	taps := c.KVHeads * c.ConvWidth
	qCols := [9]int{c.Dim, c.Dim, c.Dim, c.Dim, c.Dim, c.Dim, nq, c.Dim, c.Dim}
	qRows := [9]int{nq, nk, nk, c.Heads * c.RelDim, c.Heads, nq, c.Dim, taps, taps}
	controlled := c.LoopCount > 1 && index >= c.LoopStart && index < c.LoopEnd
	if layer.Extent <= 0 || layer.Extent > math.MaxInt32/c.RelDim || layer.Experts == nil || layer.Experts.ptr == nil ||
		layer.Experts.dim != c.Dim || layer.Experts.hidden != c.Hidden || layer.Experts.experts != c.Experts ||
		len(layer.Router) != c.Dim*c.Experts ||
		(len(layer.Correction) != 0 && len(layer.Correction) != c.Experts) ||
		(len(layer.GateScale) != 0 && len(layer.GateScale) != c.Experts) ||
		(len(layer.DownScale) != 0 && len(layer.DownScale) != c.Experts) ||
		!(layer.Scale > 0) || math.IsInf(float64(layer.Scale), 0) {
		return false
	}
	lengths := [14]int{nq, c.Heads * c.RelDim, c.RelDim * layer.Extent,
		nk * c.ConvWidth, nk * c.ConvWidth, c.Dim * c.ConvWidth, c.Dim * c.ConvWidth, c.Dim, c.Dim, c.Dim,
		3 * c.Dim, c.Dim, c.Dim, 4 * c.Dim}
	if layer.Local {
		lengths[10] = c.Dim
	}
	for i, n := range lengths {
		offset := layer.Offsets[i]
		if offset == math.MaxUint32 && (i == 10 || (i == 13 && !controlled)) {
			continue
		}
		if n > len(layer.Vectors) || uint64(offset) > uint64(len(layer.Vectors)-n) {
			return false
		}
	}
	var matrices [9]unsafe.Pointer
	for i, w := range layer.Matrices {
		if layer.Local && i >= 7 {
			continue
		}
		if w == nil || w.ptr == nil || w.cols != qCols[i] || w.rows != qRows[i] || !inklingGraphProjection(layer.MatrixTypes[i]) {
			return false
		}
		matrices[i] = w.ptr
	}
	var controls [12]unsafe.Pointer
	if controlled {
		for i := 0; i < 12; i += 3 {
			d, gain, forget := layer.Controls[i], layer.Controls[i+1], layer.Controls[i+2]
			if d == nil || d.ptr == nil || gain == nil || gain.ptr == nil || forget == nil || forget.ptr == nil ||
				d.cols != 2*c.Dim || gain.cols != d.rows || forget.cols != d.rows || gain.rows != c.Dim || forget.rows != c.Dim {
				return false
			}
			controls[i], controls[i+1], controls[i+2] = d.ptr, gain.ptr, forget.ptr
		}
	}
	ok := C.gllm_ig_layer(g.ptr, C.uint32_t(index), &matrices[0],
		(*C.uint32_t)(unsafe.Pointer(&layer.MatrixTypes[0])), &controls[0],
		C.bool(layer.Local), C.uint32_t(layer.Extent), floatPtr(layer.Vectors), C.size_t(len(layer.Vectors)),
		(*C.uint32_t)(unsafe.Pointer(&layer.Offsets[0])), layer.Experts.ptr, floatPtr(layer.Router),
		floatPtr(layer.Correction), floatPtr(layer.GateScale), floatPtr(layer.DownScale), C.float(layer.Scale))
	if !bool(ok) {
		return false
	}
	g.weights = append(g.weights, layer.Matrices[:]...)
	g.weights = append(g.weights, layer.Controls[:]...)
	g.banks = append(g.banks, layer.Experts)
	g.ready++
	return true
}

func ReleaseInklingGraph(g *InklingGraph) {
	if g == nil || g.ptr == nil {
		return
	}
	C.gllm_ig_release(g.ptr)
	g.ptr, g.weights, g.banks = nil, nil, nil
	runtime.SetFinalizer(g, nil)
}

type InklingGraphState struct {
	ptr unsafe.Pointer
	g   *InklingGraph
}

func (g *InklingGraph) NewState(length, next int) *InklingGraphState {
	if g == nil || g.ptr == nil || g.ready != g.cfg.Layers || next < 0 || next >= length || length > math.MaxInt32 {
		return nil
	}
	ptr := C.gllm_ig_state_new(g.ptr, C.uint32_t(length), C.uint32_t(next))
	if ptr == nil {
		return nil
	}
	s := &InklingGraphState{ptr: ptr, g: g}
	runtime.SetFinalizer(s, (*InklingGraphState).Close)
	return s
}

func (s *InklingGraphState) Upload(visit int, key, value, conv []float32) bool {
	if s == nil || s.ptr == nil || visit < 0 || visit >= s.g.visits || len(key) != len(value) {
		return false
	}
	width := s.g.cfg.KVHeads * s.g.cfg.HeadDim
	if len(key)%width != 0 || len(key)/width > math.MaxInt32 || len(conv) > math.MaxInt32 {
		return false
	}
	ok := C.gllm_ig_upload(s.ptr, C.uint32_t(visit), floatPtr(key), floatPtr(value), C.uint32_t(len(key)/width),
		floatPtr(conv), C.uint32_t(len(conv)))
	runtime.KeepAlive(s)
	return bool(ok)
}

func (s *InklingGraphState) Step(pos int, tau float32, embedding, logits []float32) bool {
	if s == nil || s.ptr == nil || s.g.ptr == nil || pos < 0 || pos > math.MaxInt32 || len(embedding) != s.g.cfg.Dim || len(logits) < s.g.cfg.Vocab {
		return false
	}
	ok := C.gllm_ig_step(s.g.ptr, s.ptr, C.uint32_t(pos), C.float(tau), floatPtr(embedding), floatPtr(logits))
	runtime.KeepAlive(s)
	return bool(ok)
}

// InklingGraphPrefillChunk bounds both the staged input and command size.
const InklingGraphPrefillChunk = int(C.GLLM_INKLING_PREFILL_CHUNK)

// PrefillChunkSize reports the capacity allowed by the graph's scratch budget
// and the GPU's sort pipeline.
func (s *InklingGraphState) PrefillChunkSize() int {
	n := int(C.gllm_ig_prefill_chunk(s.g.ptr))
	runtime.KeepAlive(s)
	return n
}

// Prefill advances a contiguous prompt slice and optionally reads the final
// position's logits or normalized hidden state. Omit both outputs when the
// next prompt chunk only needs this chunk's recurrent state.
func (s *InklingGraphState) Prefill(pos int, taus, embeddings, logits, hidden []float32) bool {
	count := len(taus)
	if s == nil || s.ptr == nil || s.g.ptr == nil || pos < 0 || pos > math.MaxInt32 ||
		count == 0 || count > InklingGraphPrefillChunk || len(embeddings) != count*s.g.cfg.Dim ||
		(len(logits) != 0 && len(logits) < s.g.cfg.Vocab) || (len(hidden) != 0 && len(hidden) < s.g.cfg.Dim) {
		return false
	}
	ok := C.gllm_ig_prefill(s.g.ptr, s.ptr, C.uint32_t(pos), C.uint32_t(count), floatPtr(taus),
		floatPtr(embeddings), floatPtr(logits), floatPtr(hidden))
	runtime.KeepAlive(s)
	return bool(ok)
}

// LayerBatchedTokens counts positions processed with shared layer projections.
func (s *InklingGraphState) LayerBatchedTokens() int {
	if s == nil || s.ptr == nil {
		return 0
	}
	n := int(C.gllm_ig_batched_tokens(s.ptr))
	runtime.KeepAlive(s)
	return n
}

// MoEBatchedTokens counts positions whose active experts were grouped on the device.
func (s *InklingGraphState) MoEBatchedTokens() int {
	if s == nil || s.ptr == nil {
		return 0
	}
	n := int(C.gllm_ig_moe_batched_tokens(s.ptr))
	runtime.KeepAlive(s)
	return n
}

func (s *InklingGraphState) Close() {
	if s == nil || s.ptr == nil {
		return
	}
	C.gllm_ig_state_release(s.ptr)
	s.ptr, s.g = nil, nil
	runtime.SetFinalizer(s, nil)
}

type LittleBitScaleKind uint32

const (
	LittleBitF32  LittleBitScaleKind = 1
	LittleBitF16  LittleBitScaleKind = 2
	LittleBitBF16 LittleBitScaleKind = 3
)

type LittleBitScale struct {
	Data []byte
	Kind LittleBitScaleKind
}

type LittleBitFactors struct {
	Rank           int
	U, V           []byte
	U1, U2, V1, V2 LittleBitScale
}

// LittleBitWeight owns a compact Metal copy of the packed factors and scales.
// Input, latent and output slabs are shared across weights and runners.
type LittleBitWeight struct {
	ptr        unsafe.Pointer
	rows, cols int
	rank       int
	bytes      int
}

type littleBitUpload struct {
	offset int
	data   []byte
}

type littleBitLayout struct {
	bytes int
	parts []littleBitUpload
}

func (l *littleBitLayout) add(data []byte) (C.uint32_t, bool) {
	offset := (l.bytes + 3) &^ 3
	if len(data) == 0 || len(data) > math.MaxUint32-offset {
		return 0, false
	}
	l.parts = append(l.parts, littleBitUpload{offset: offset, data: data})
	l.bytes = offset + len(data)
	return C.uint32_t(offset), true
}

func (l *littleBitLayout) matrix(data []byte, rows, cols int) (C.uint32_t, bool) {
	words := (cols + 31) / 32
	if words > len(data)/rows/4 || len(data) != rows*words*4 {
		return 0, false
	}
	return l.add(data)
}

func (l *littleBitLayout) scale(s LittleBitScale, n int) (C.GLLMLittleBitScale, bool) {
	size := 2
	switch s.Kind {
	case LittleBitF32:
		size = 4
	case LittleBitF16, LittleBitBF16:
	default:
		return C.GLLMLittleBitScale{}, false
	}
	if len(s.Data) != n*size {
		return C.GLLMLittleBitScale{}, false
	}
	offset, ok := l.add(s.Data)
	return C.GLLMLittleBitScale{offset: offset, kind: C.uint32_t(s.Kind)}, ok
}

func (l *littleBitLayout) factors(f LittleBitFactors, rows, cols int) (C.GLLMLittleBitFactors, bool) {
	var result C.GLLMLittleBitFactors
	if f.Rank <= 0 || f.Rank > math.MaxInt32 {
		return result, false
	}
	result.rank = C.uint32_t(f.Rank)
	var ok bool
	if result.u, ok = l.matrix(f.U, rows, f.Rank); !ok {
		return result, false
	}
	if result.v, ok = l.matrix(f.V, f.Rank, cols); !ok {
		return result, false
	}
	for i, s := range []LittleBitScale{f.U1, f.U2, f.V1, f.V2} {
		target := [...]*C.GLLMLittleBitScale{&result.u1, &result.u2, &result.v1, &result.v2}[i]
		n := [...]int{rows, f.Rank, f.Rank, cols}[i]
		if *target, ok = l.scale(s, n); !ok {
			return result, false
		}
	}
	return result, true
}

func PrepareLittleBit(rows, cols int, main LittleBitFactors, residual *LittleBitFactors, bias LittleBitScale) *LittleBitWeight {
	if rows <= 0 || rows > math.MaxInt32 || cols <= 0 || cols > math.MaxInt32 {
		return nil
	}
	var parts [13]littleBitUpload
	layout := littleBitLayout{parts: parts[:0]}
	params := C.GLLMLittleBitParams{rows: C.uint32_t(rows), cols: C.uint32_t(cols)}
	var ok bool
	if params.main, ok = layout.factors(main, rows, cols); !ok {
		return nil
	}
	rank := main.Rank
	if residual != nil {
		if params.residual, ok = layout.factors(*residual, rows, cols); !ok {
			return nil
		}
		if residual.Rank > math.MaxInt32-rank {
			return nil
		}
		rank += residual.Rank
	}
	if len(bias.Data) > 0 {
		if params.bias, ok = layout.scale(bias, rows); !ok {
			return nil
		}
	}
	ptr := C.gllm_metal_new_littlebit(C.NSUInteger(layout.bytes), &params)
	if ptr == nil {
		return nil
	}
	dst := unsafe.Slice((*byte)(C.gllm_metal_littlebit_contents(ptr)), layout.bytes)
	for _, part := range layout.parts {
		copy(dst[part.offset:], part.data)
	}
	w := &LittleBitWeight{ptr: ptr, rows: rows, cols: cols, rank: rank, bytes: layout.bytes}
	runtime.SetFinalizer(w, ReleaseLittleBit)
	return w
}

func ReleaseLittleBit(w *LittleBitWeight) {
	if w != nil && w.ptr != nil {
		C.gllm_metal_release_littlebit(w.ptr)
		w.ptr = nil
		runtime.SetFinalizer(w, nil)
	}
}

// LittleBitWeightBytes is the length of this projection's Metal factor buffer.
func LittleBitWeightBytes(w *LittleBitWeight) int {
	if w == nil || w.ptr == nil {
		return 0
	}
	return w.bytes
}

// LittleBitScratchBytes is the retained process-wide input, latent and output
// storage. Driver allocations and CPU-side data are excluded.
func LittleBitScratchBytes() uint64 { return uint64(C.gllm_metal_littlebit_scratch_bytes()) }

func (w *LittleBitWeight) supportsBatch(batch int) bool {
	return w != nil && w.ptr != nil && batch > 0 && batch <= 256 &&
		batch <= math.MaxUint32/max(w.rows, w.cols, w.rank)
}

func MatvecLittleBit(w *LittleBitWeight, x, out []float32, batch int) bool {
	if !w.supportsBatch(batch) || batch > len(x)/w.cols || batch > len(out)/w.rows {
		return false
	}
	ok := bool(C.gllm_metal_littlebit_matvec(w.ptr, (*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])), C.NSUInteger(batch)))
	runtime.KeepAlive(w)
	return ok
}

// MatvecLittleBitQKV evaluates three independent projections of the same
// activation slab with one upload and one GPU completion wait.
func MatvecLittleBitQKV(q, k, v *LittleBitWeight, x, qOut, kOut, vOut []float32, batch int) bool {
	if !q.supportsBatch(batch) || !k.supportsBatch(batch) || !v.supportsBatch(batch) ||
		q.cols != k.cols || q.cols != v.cols || batch > len(x)/q.cols ||
		batch > len(qOut)/q.rows || batch > len(kOut)/k.rows || batch > len(vOut)/v.rows {
		return false
	}
	ok := bool(C.gllm_metal_littlebit_qkv(q.ptr, k.ptr, v.ptr, (*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&qOut[0])), (*C.float)(unsafe.Pointer(&kOut[0])),
		(*C.float)(unsafe.Pointer(&vOut[0])), C.NSUInteger(batch)))
	runtime.KeepAlive(q)
	runtime.KeepAlive(k)
	runtime.KeepAlive(v)
	return ok
}

// MatvecLittleBitSwiGLU leaves gate, up and hidden activations on the GPU
// and reads back only the final down projection.
func MatvecLittleBitSwiGLU(gate, up, down *LittleBitWeight, x, out []float32, batch int) bool {
	if !gate.supportsBatch(batch) || !up.supportsBatch(batch) || !down.supportsBatch(batch) ||
		gate.cols != up.cols || gate.rows != up.rows || gate.rows != down.cols ||
		batch > len(x)/gate.cols || batch > len(out)/down.rows {
		return false
	}
	ok := bool(C.gllm_metal_littlebit_ffn(gate.ptr, up.ptr, down.ptr, (*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])), C.NSUInteger(batch)))
	runtime.KeepAlive(gate)
	runtime.KeepAlive(up)
	runtime.KeepAlive(down)
	return ok
}

// quantizedWeightData bounds both the GPU layout and the allocation to the
// matrix itself. Extra bytes in a containing mapped region are never copied.
func quantizedWeightData(data []byte, rows, cols, blockSize, blockBytes int) []byte {
	if rows <= 0 || rows > math.MaxInt32 || cols <= 0 || cols > math.MaxInt32 || cols%blockSize != 0 {
		return nil
	}
	blocks := cols / blockSize
	if blocks > math.MaxInt32/blockBytes || blocks > len(data)/blockBytes/rows {
		return nil
	}
	return data[:rows*blocks*blockBytes]
}

// PrepareBorrowedBF16Head aliases read-only OS mmap data. The mapping must
// stay live until Release; Go heap slices must never be passed here.
func PrepareBorrowedBF16Head(data []byte, rows, cols int) *Weight {
	if rows <= 0 || rows > math.MaxInt32 || cols <= 0 || cols > math.MaxInt32/2 ||
		cols%16 != 0 || rows != len(data)/(2*cols) || len(data)%(2*cols) != 0 {
		return nil
	}
	ptr := C.gllm_metal_new_bf16_head(unsafe.Pointer(&data[0]), C.long(len(data)), C.int(rows), C.int(cols))
	if ptr == nil {
		return nil
	}
	w := &Weight{ptr: ptr, rows: rows, cols: cols}
	runtime.SetFinalizer(w, Release)
	return w
}

func MatvecBF16Head(w *Weight, x, out []float32) bool {
	if w == nil || w.ptr == nil || len(x) != w.cols || len(out) < w.rows {
		return false
	}
	ok := C.gllm_metal_bf16_head(w.ptr, (*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])), nil, 0, 1, nil)
	runtime.KeepAlive(w)
	return bool(ok)
}

func ArgmaxBF16Head(w *Weight, x []float32, recent []uint32, penalty float32) (uint32, bool) {
	if w == nil || w.ptr == nil || len(x) != w.cols || (penalty != 1 && len(recent) > 64) ||
		penalty <= 0 || math.IsNaN(float64(penalty)) || math.IsInf(float64(penalty), 0) {
		return 0, false
	}
	var history *C.uint32_t
	if penalty != 1 && len(recent) != 0 {
		history = (*C.uint32_t)(unsafe.Pointer(&recent[0]))
	} else {
		recent = nil
	}
	token := C.gllm_metal_bf16_head_argmax(w.ptr, (*C.float)(unsafe.Pointer(&x[0])),
		history, C.uint32_t(len(recent)), C.float(penalty))
	runtime.KeepAlive(w)
	if token < 0 {
		return 0, false
	}
	return uint32(token), true
}

// PrepareQ4_1 prepares a packed affine matrix. Borrowed data must stay mapped
// until Release and is used directly as the Metal weight buffer.
func PrepareQ4_1(data []byte, rows, cols int, borrow bool) *Weight {
	return preparePacked(data, rows, cols, borrow, 4)
}

// PrepareQ2_0 prepares 64-value blocks with a FP16 scale and 16 packed bytes.
func PrepareQ2_0(data []byte, rows, cols int, borrow bool) *Weight {
	return preparePacked(data, rows, cols, borrow, 2)
}

func PrepareMLX8(data []byte, rows, cols int, borrow bool) *Weight {
	return preparePacked(data, rows, cols, borrow, 8)
}
func preparePacked(data []byte, rows, cols int, borrow bool, bits int) *Weight {
	blockCols, blockBytes := 32, 20
	if bits == 8 {
		blockBytes = 40
	} else if bits == 2 {
		blockCols, blockBytes = 64, 18
	}
	data = quantizedWeightData(data, rows, cols, blockCols, blockBytes)
	if len(data) == 0 {
		return nil
	}
	ptr := C.gllm_metal_new_packed(unsafe.Pointer(&data[0]), C.long(len(data)), C.int(rows), C.int(cols), C.bool(borrow), C.uint32_t(bits))
	if ptr == nil {
		return nil
	}
	w := &Weight{ptr: ptr, rows: rows, cols: cols}
	runtime.SetFinalizer(w, Release)
	return w
}

func packedProjectionFits(w *Weight, x []float32, batch int) bool {
	return w != nil && w.ptr != nil && w.rows > 0 && w.cols > 0 && batch > 0 && batch <= 256 && batch <= len(x)/w.cols
}

// MatvecPacked projects a contiguous slab with packed affine or Q2_0 weights.
func MatvecPacked(w *Weight, x, out []float32, batch int) bool {
	if !packedProjectionFits(w, x, batch) || batch > len(out)/w.rows {
		return false
	}
	ok := C.gllm_metal_run_packed(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])),
		C.int(batch), nil, 0, 1, nil)
	runtime.KeepAlive(w)
	return bool(ok)
}

// MatvecPackedGroup projects a contiguous input slab with two or three packed
// weights using one upload and command buffer. The third weight and output can
// be omitted for a pair.
func MatvecPackedGroup(a, b, c *Weight, x, aOut, bOut, cOut []float32, batch int) bool {
	if !packedProjectionFits(a, x, batch) || !packedProjectionFits(b, x, batch) ||
		a.cols != b.cols || batch > len(aOut)/a.rows || batch > len(bOut)/b.rows || (c == nil && len(cOut) != 0) {
		return false
	}
	var third unsafe.Pointer
	if c != nil {
		if !packedProjectionFits(c, x, batch) || c.cols != a.cols || batch > len(cOut)/c.rows {
			return false
		}
		third = c.ptr
	}
	ok := C.gllm_metal_run_packed_group(a.ptr, b.ptr, third, (*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&aOut[0])), (*C.float)(unsafe.Pointer(&bOut[0])), (*C.float)(unsafe.Pointer(unsafe.SliceData(cOut))), C.int(batch))
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	runtime.KeepAlive(c)
	return bool(ok)
}

// ArgmaxPackedPenalized projects and selects a vocabulary winner on Metal.
func ArgmaxPackedPenalized(w *Weight, x []float32, recent []uint32, penalty float32) (uint32, bool) {
	if !packedProjectionFits(w, x, 1) || len(recent) > 64 || penalty <= 0 ||
		math.IsNaN(float64(penalty)) || math.IsInf(float64(penalty), 0) {
		return 0, false
	}
	var token C.uint32_t
	ok := C.gllm_metal_run_packed(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), nil, 1,
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(recent))), C.uint32_t(len(recent)), C.float(penalty), &token)
	runtime.KeepAlive(w)
	return uint32(token), bool(ok)
}

// MatvecAffineSwiGLU keeps the two expanding projections, activation and
// contracting projection in one command buffer.
func MatvecAffineSwiGLU(gate, up, down *Weight, x, out []float32, batch int) bool {
	return matvecPackedSwiGLU(gate, up, down, nil, nil, x, out, batch)
}

// MatvecQ2_0SwiGLU rotates plain input for both expanding projections and
// rotates the SwiGLU activation before the contracting projection.
func MatvecQ2_0SwiGLU(gate, up, down *Weight, inputSigns, hiddenSigns *HadamardSigns, x, out []float32, batch int) bool {
	if gate == nil || inputSigns == nil || hiddenSigns == nil || inputSigns.ptr == nil || hiddenSigns.ptr == nil ||
		inputSigns.width != gate.cols || hiddenSigns.width != gate.rows {
		return false
	}
	ok := matvecPackedSwiGLU(gate, up, down, inputSigns.ptr, hiddenSigns.ptr, x, out, batch)
	runtime.KeepAlive(inputSigns)
	runtime.KeepAlive(hiddenSigns)
	return ok
}

func matvecPackedSwiGLU(gate, up, down *Weight, inputSigns, hiddenSigns unsafe.Pointer, x, out []float32, batch int) bool {
	if !packedProjectionFits(gate, x, batch) || up == nil || up.ptr == nil || down == nil || down.ptr == nil ||
		gate.cols != up.cols || gate.rows != up.rows || down.cols != gate.rows || down.rows <= 0 || batch > len(out)/down.rows {
		return false
	}
	ok := C.gllm_metal_packed_swiglu(gate.ptr, up.ptr, down.ptr, inputSigns, hiddenSigns,
		(*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])), C.int(batch))
	runtime.KeepAlive(gate)
	runtime.KeepAlive(up)
	runtime.KeepAlive(down)
	return bool(ok)
}

// PrepareQ4K prepares one quantized matrix. With noCopy, data must remain
// mapped until Release; allocation failure returns nil without copying it.
func PrepareQ4K(data []byte, rows, cols int, noCopy bool) *Weight {
	return prepareBlockMatrix(data, rows, cols, noCopy, 144)
}

// PrepareIQ4XS prepares a packed matrix for Nano's dense FFN.
func PrepareIQ4XS(data []byte, rows, cols int, noCopy bool) *Weight {
	return prepareBlockMatrix(data, rows, cols, noCopy, 136)
}

func prepareBlockMatrix(data []byte, rows, cols int, noCopy bool, blockBytes int) *Weight {
	data = quantizedWeightData(data, rows, cols, 256, blockBytes)
	if len(data) == 0 {
		return nil
	}
	ptr := C.gllm_metal_new_block_matrix(unsafe.Pointer(&data[0]), C.long(len(data)), C.int(rows), C.int(cols), C.bool(noCopy), C.int(blockBytes))
	if ptr == nil {
		return nil
	}
	w := &Weight{ptr: ptr, rows: rows, cols: cols}
	runtime.SetFinalizer(w, Release)
	return w
}

func Available() bool {
	return bool(C.gllm_metal_available())
}

// Qwen4ResidencyAvailable reports whether the unified-memory device supports
// the explicit residency sets used by the Qwen4 decoder.
func Qwen4ResidencyAvailable() bool {
	return bool(C.gllm_qwen4_residency_available())
}

func LastError() string {
	return C.GoString(C.gllm_metal_last_error())
}

// MaxBufferLength is the largest individual buffer the current device can
// create. Zero means that no Metal device is available.
func MaxBufferLength() uint64 {
	return uint64(C.gllm_metal_max_buffer_length())
}

// SetDenseRowsPerGroup installs a calibrated dense-vector schedule without
// initializing a device or allocating buffers. Zero restores the default;
// explicit GOPHERLLM_METAL_DENSE_* environment settings take precedence.
func SetDenseRowsPerGroup(rows int) {
	if rows != 2 && rows != 4 && rows != 8 {
		rows = 0
	}
	C.gllm_decode_set_rows_per_group(C.int(rows))
}

// DenseRowsPerGroup reports the generic dense-vector schedule, including
// environment overrides. Zero means the legacy vector path is selected.
// Reading it does not initialize Metal or allocate device buffers.
func DenseRowsPerGroup() int {
	rows := int(C.gllm_decode_schedule())
	if rows < 0 {
		return 0
	}
	if rows == 0 {
		return 4
	}
	return rows
}

// PrepareQ5K uploads a Q5_K weight matrix.
func PrepareQ5K(data []byte, rows, cols int, noCopy bool) *Weight {
	return prepareBlockMatrix(data, rows, cols, noCopy, 176)
}

func MatvecQ5K(w *Weight, x, out []float32) bool {
	if w == nil || w.ptr == nil || len(x) < w.cols || len(out) < w.rows || w.rows == 0 {
		return false
	}
	ok := C.gllm_metal_q5k_matvec(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])))
	return ok != 0
}

func PrepareQ6K(data []byte, rows, cols int, noCopy bool) *Weight {
	data = quantizedWeightData(data, rows, cols, 256, 210)
	if len(data) == 0 {
		return nil
	}
	ptr := C.gllm_metal_new_q6k(unsafe.Pointer(&data[0]), C.long(len(data)), C.int(rows), C.int(cols), C.bool(noCopy))
	if ptr == nil {
		return nil
	}
	w := &Weight{ptr: ptr, rows: rows, cols: cols}
	runtime.SetFinalizer(w, Release)
	return w
}

func MatvecQ4K(w *Weight, x, out []float32) bool {
	if w == nil || w.ptr == nil || len(x) < w.cols || len(out) < w.rows || w.rows == 0 {
		return false
	}
	ok := C.gllm_metal_q4k_matvec(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])))
	return ok != 0
}

func MatvecQ4K2(a, b *Weight, x, aOut, bOut []float32) bool {
	if a == nil || b == nil || a.ptr == nil || b.ptr == nil || a.cols != b.cols ||
		len(x) < a.cols || len(aOut) < a.rows || len(bOut) < b.rows || a.rows == 0 || b.rows == 0 {
		return false
	}
	ok := C.gllm_metal_q4k_matvec2(
		a.ptr,
		b.ptr,
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&aOut[0])),
		(*C.float)(unsafe.Pointer(&bOut[0])),
	)
	return ok != 0
}

func MatvecQ4K2Q6K(q, k, v *Weight, x, qOut, kOut, vOut []float32) bool {
	if q == nil || k == nil || v == nil || q.ptr == nil || k.ptr == nil || v.ptr == nil ||
		q.cols != k.cols || q.cols != v.cols || len(x) < q.cols ||
		len(qOut) < q.rows || len(kOut) < k.rows || len(vOut) < v.rows ||
		q.rows == 0 || k.rows == 0 || v.rows == 0 {
		return false
	}
	ok := C.gllm_metal_q4k2_q6k_matvec3(
		q.ptr,
		k.ptr,
		v.ptr,
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&qOut[0])),
		(*C.float)(unsafe.Pointer(&kOut[0])),
		(*C.float)(unsafe.Pointer(&vOut[0])),
	)
	return ok != 0
}

func MatvecQ4K2SwiGLUQ6K(gate, up, down *Weight, x, out []float32) bool {
	if gate == nil || up == nil || down == nil || gate.ptr == nil || up.ptr == nil || down.ptr == nil ||
		gate.cols != up.cols || gate.rows != up.rows || down.cols != gate.rows ||
		len(x) < gate.cols || len(out) < down.rows || gate.rows == 0 || down.rows == 0 {
		return false
	}
	ok := C.gllm_metal_q4k2_silu_q6k(
		gate.ptr,
		up.ptr,
		down.ptr,
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
	)
	return ok != 0
}

// MatvecQ4K2SwiGLUQ6KBatch applies a whole prompt chunk through the fused
// Q4_K/Q4_K/SiLU/Q6_K FFN. x and out are contiguous [batch][cols] and
// [batch][down.rows] slabs, respectively. It deliberately exposes only the
// complete FFN sequence: returning intermediate Gate/Up/Hidden slabs would
// reintroduce the CPU/GPU traffic this path removes.
func MatvecQ4K2SwiGLUQ6KBatch(gate, up, down *Weight, x, out []float32, batch int) bool {
	return matvecQ4K2SwiGLUBatch(gate, up, down, x, out, batch, false, false)
}

// MatvecQ4K2SwiGLUQ4KBatch includes contracting Q4_K FFN projections.
func MatvecQ4K2SwiGLUQ4KBatch(gate, up, down *Weight, x, out []float32, batch int) bool {
	return matvecQ4K2SwiGLUBatch(gate, up, down, x, out, batch, true, false)
}

// MatvecQ4K2SwiGLUDecodeBatch retains the decode reduction order before
// downstream CPU-Q8 activation quantization in mixed hybrid graphs.
func MatvecQ4K2SwiGLUDecodeBatch(gate, up, down *Weight, x, out []float32, batch int, downQ4 bool) bool {
	return matvecQ4K2SwiGLUBatch(gate, up, down, x, out, batch, downQ4, true)
}

// QwenQ4WordHeaderAvailable reports whether the aligned Q4_K FFN variant
// can use the same specialization for single-token and batched projections.
func QwenQ4WordHeaderAvailable() bool {
	return Available() && bool(C.gllm_metal_qwen_verify_ready(4, true))
}

func matvecQ4K2SwiGLUBatch(gate, up, down *Weight, x, out []float32, batch int, downQ4, decodeOrder bool) bool {
	if gate == nil || up == nil || down == nil || gate.ptr == nil || up.ptr == nil || down.ptr == nil || batch <= 0 || batch > 256 ||
		gate.cols != up.cols || gate.rows != up.rows || down.cols != gate.rows ||
		gate.cols <= 0 || gate.rows <= 0 || down.rows <= 0 ||
		batch > len(x)/gate.cols || batch > len(out)/down.rows {
		return false
	}
	ok := C.gllm_metal_q4k2_silu_batch(
		gate.ptr,
		up.ptr,
		down.ptr,
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(batch),
		C.bool(downQ4),
		C.bool(decodeOrder),
	)
	runtime.KeepAlive(gate)
	runtime.KeepAlive(up)
	runtime.KeepAlive(down)
	return ok != 0
}

func MatvecQ6K(w *Weight, x, out []float32) bool {
	if w == nil || w.ptr == nil || len(x) < w.cols || len(out) < w.rows || w.rows == 0 {
		return false
	}
	ok := C.gllm_metal_q6k_matvec(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])))
	return ok != 0
}

// MatvecQ6KWhile runs CPU work while the GPU projects x. The caller must own w
// exclusively until return, including during work. Work must not use or close w.
// Completion is awaited even if work panics, so its native buffers remain safe.
func MatvecQ6KWhile(w *Weight, x, out []float32, work func()) (ok bool) {
	if w == nil || w.ptr == nil || w.cols <= 0 || w.rows <= 0 || len(x) < w.cols || len(out) < w.rows || work == nil {
		return false
	}
	submission := C.gllm_metal_q6k_begin(w.ptr, (*C.float)(unsafe.Pointer(&x[0])))
	if submission == nil {
		return false
	}
	defer func() {
		ok = bool(C.gllm_metal_q6k_finish(w.ptr, submission, (*C.float)(unsafe.Pointer(&out[0]))))
		runtime.KeepAlive(w)
	}()
	work()
	return
}

// MatvecQ6KDecodeBatch projects contiguous [batch][cols] inputs into
// [batch][rows] outputs with the same reduction as independent MatvecQ6K
// calls. It writes no output when validation or GPU submission fails.
func MatvecQ6KDecodeBatch(w *Weight, x, out []float32, batch int) bool {
	if w == nil || w.ptr == nil || batch <= 0 || batch > C.GLLM_BATCH_PROJECTION_MAX_TOKENS ||
		w.rows <= 0 || w.cols <= 0 || w.rows > 1<<31-1 || w.cols > 1<<31-1 || w.cols%256 != 0 ||
		batch > len(x)/w.cols || batch > len(out)/w.rows ||
		uint64(batch) > uint64(^uint32(0))/uint64(w.cols) || uint64(batch) > uint64(^uint32(0))/uint64(w.rows) {
		return false
	}
	ok := C.gllm_metal_q6k_decode_batch(w.ptr, (*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])), C.int(batch))
	runtime.KeepAlive(w)
	return ok != 0
}

func ArgmaxQ6K(w *Weight, x []float32) (uint32, bool) {
	return ArgmaxQ6KPenalized(w, x, nil, 1)
}

// ArgmaxQ6KPenalized applies the sampler's sparse repeat penalty on-device
// between Q6_K projection and argmax, avoiding a full vocabulary readback.
func ArgmaxQ6KPenalized(w *Weight, x []float32, recent []uint32, repeatPenalty float32) (uint32, bool) {
	if w == nil || w.ptr == nil || len(x) < w.cols || w.rows == 0 {
		return 0, false
	}
	if len(recent) > C.GLLM_REPEAT_WINDOW || math.IsNaN(float64(repeatPenalty)) || math.IsInf(float64(repeatPenalty), 0) || repeatPenalty <= 0 {
		return 0, false
	}
	var recentPtr *C.uint32_t
	if len(recent) > 0 {
		recentPtr = (*C.uint32_t)(unsafe.Pointer(&recent[0]))
	}
	var token C.uint32_t
	if C.gllm_metal_q6k_argmax(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), recentPtr, C.uint32_t(len(recent)), C.float(repeatPenalty), &token) == 0 {
		return 0, false
	}
	return uint32(token), true
}

// ArgmaxQ6KBatch finds the deterministic argmax for each contiguous input in
// xs ([batch][cols]) without reading a [batch][rows] logits slab back to the
// CPU. It is intentionally limited to the short greedy-verification window;
// ArgmaxQ6KBatchPenalized additionally accepts independent position histories.
// The Metal reduction retains the lowest vocabulary index on ties, matching
// ArgmaxQ6KPenalized and the package sampler.
func ArgmaxQ6KBatch(w *Weight, xs []float32, tokens []uint32, batch int) bool {
	if w == nil || w.ptr == nil || batch <= 0 || batch > 8 || w.rows <= 0 || w.cols <= 0 ||
		batch > len(xs)/w.cols || len(tokens) < batch {
		return false
	}
	ok := C.gllm_metal_q6k_argmax_batch(
		w.ptr,
		(*C.float)(unsafe.Pointer(&xs[0])),
		(*C.uint32_t)(unsafe.Pointer(&tokens[0])),
		C.int(batch),
	)
	runtime.KeepAlive(w)
	return ok != 0
}

type argmaxBatchHistory struct {
	tokens [8 * 64]uint32
	counts [8]uint32
}

var argmaxBatchHistoryPool = sync.Pool{New: func() any { return new(argmaxBatchHistory) }}

// ArgmaxQ6KBatchPenalized applies the established sparse penalty separately
// for every projected row. Duplicate history entries retain their repeated
// application, matching the sampler and the single-token Metal reduction.
func ArgmaxQ6KBatchPenalized(w *Weight, xs []float32, tokens []uint32, recent [][]uint32, penalty float32) bool {
	batch := len(recent)
	if w == nil || w.ptr == nil || batch <= 0 || batch > 8 || w.rows <= 0 || w.cols <= 0 ||
		batch > len(xs)/w.cols || len(tokens) < batch || penalty <= 0 || math.IsNaN(float64(penalty)) || math.IsInf(float64(penalty), 0) {
		return false
	}
	for _, history := range recent {
		if len(history) > 64 {
			return false
		}
	}
	history := argmaxBatchHistoryPool.Get().(*argmaxBatchHistory)
	for i := range recent {
		history.counts[i] = uint32(len(recent[i]))
		copy(history.tokens[i*64:], recent[i])
	}
	ok := C.gllm_metal_q6k_argmax_batch_penalized(w.ptr,
		(*C.float)(unsafe.Pointer(&xs[0])), (*C.uint32_t)(unsafe.Pointer(&tokens[0])), C.int(batch),
		(*C.uint32_t)(unsafe.Pointer(&history.tokens[0])), (*C.uint32_t)(unsafe.Pointer(&history.counts[0])), C.float(penalty))
	argmaxBatchHistoryPool.Put(history)
	runtime.KeepAlive(w)
	return ok != 0
}

func Release(w *Weight) {
	if w == nil || w.ptr == nil {
		return
	}
	C.gllm_metal_release_weight(w.ptr)
	w.ptr = nil
	runtime.SetFinalizer(w, nil)
}

func PrepareQ8_0(data []byte, rows, cols int, noCopy bool) *Weight {
	data = quantizedWeightData(data, rows, cols, 32, 34)
	if len(data) == 0 {
		return nil
	}
	ptr := C.gllm_metal_new_q8_0(unsafe.Pointer(&data[0]), C.long(len(data)), C.int(rows), C.int(cols), C.bool(noCopy))
	if ptr == nil {
		return nil
	}
	w := &Weight{ptr: ptr, rows: rows, cols: cols}
	runtime.SetFinalizer(w, Release)
	return w
}

func MatvecQ8_0(w *Weight, x, out []float32) bool {
	if w == nil || w.ptr == nil || len(x) < w.cols || len(out) < w.rows || w.rows == 0 {
		return false
	}
	ok := C.gllm_metal_q8_0_matvec(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])))
	runtime.KeepAlive(w)
	return ok != 0
}

// MatvecAttentionGroup submits Q, K, V and optionally three more projections.
// Empty key and value inputs reuse the query activation buffer.
func MatvecAttentionGroup(weights []*Weight, types [6]uint32, query, key, value []float32, outputs [6][]float32) bool {
	if len(weights) != 3 && len(weights) != 6 {
		return false
	}
	var handles [6]unsafe.Pointer
	var quant [6]C.uint32_t
	for i, w := range weights {
		if w == nil || w.ptr == nil || w.cols <= 0 || len(query) != w.cols || w.rows <= 0 || len(outputs[i]) < w.rows {
			return false
		}
		handles[i], quant[i] = w.ptr, C.uint32_t(types[i])
	}
	if len(key) != 0 && len(key) != len(query) || len(value) != 0 && len(value) != len(query) {
		return false
	}
	ptr := func(x []float32) *C.float {
		return (*C.float)(unsafe.Pointer(unsafe.SliceData(x)))
	}
	var keyPtr, valuePtr *C.float
	if len(key) > 0 {
		keyPtr = ptr(key)
	}
	if len(value) > 0 {
		valuePtr = ptr(value)
	}
	ok := C.gllm_metal_attention_group(C.int(len(weights)), &handles[0], &quant[0], ptr(query), keyPtr, valuePtr,
		ptr(outputs[0]), ptr(outputs[1]), ptr(outputs[2]), ptr(outputs[3]), ptr(outputs[4]), ptr(outputs[5]))
	runtime.KeepAlive(weights)
	return bool(ok)
}

func ArgmaxQ8_0Penalized(w *Weight, x []float32, recent []uint32, repeatPenalty float32) (uint32, bool) {
	if w == nil || w.ptr == nil || len(x) < w.cols || w.rows == 0 {
		return 0, false
	}
	if len(recent) > C.GLLM_REPEAT_WINDOW || math.IsNaN(float64(repeatPenalty)) || math.IsInf(float64(repeatPenalty), 0) || repeatPenalty <= 0 {
		return 0, false
	}
	var recentPtr *C.uint32_t
	if len(recent) > 0 {
		recentPtr = (*C.uint32_t)(unsafe.Pointer(&recent[0]))
	}
	var token C.uint32_t
	ok := C.gllm_metal_q8_0_argmax(w.ptr, (*C.float)(unsafe.Pointer(&x[0])), recentPtr, C.uint32_t(len(recent)), C.float(repeatPenalty), &token)
	runtime.KeepAlive(w)
	if ok == 0 {
		return 0, false
	}
	return uint32(token), true
}

func MatvecQ8_0SwiGLUBatch(gate, up, down *Weight, x, out []float32, batch int) bool {
	return matvecQ8_0SwiGLUBatch(gate, up, down, x, out, batch, false)
}

func MatvecQ8_0SwiGLUDecodeBatch(gate, up, down *Weight, x, out []float32, batch int) bool {
	return matvecQ8_0SwiGLUBatch(gate, up, down, x, out, batch, true)
}

func matvecQ8_0SwiGLUBatch(gate, up, down *Weight, x, out []float32, batch int, decodeOrder bool) bool {
	if gate == nil || up == nil || down == nil || gate.ptr == nil || up.ptr == nil || down.ptr == nil || batch <= 0 || batch > 256 ||
		gate.cols != up.cols || gate.rows != up.rows || down.cols != gate.rows ||
		gate.cols <= 0 || gate.rows <= 0 || down.rows <= 0 ||
		batch > len(x)/gate.cols || batch > len(out)/down.rows {
		return false
	}
	ok := C.gllm_metal_q8_0_silu_batch(
		gate.ptr,
		up.ptr,
		down.ptr,
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(batch),
		C.bool(decodeOrder),
	)
	runtime.KeepAlive(gate)
	runtime.KeepAlive(up)
	runtime.KeepAlive(down)
	return ok != 0
}

// CoalescedAvailable verifies the four-token Q4_K/Q6_K prefill pipelines.
func CoalescedAvailable() bool { return bool(C.gllm_metal_coalesced_available()) }

// MatrixAvailable checks all quantized SIMD-group matrix pipelines.
func MatrixAvailable() bool { return bool(C.gllm_metal_matrix_available()) }

// Decoder owns device activations and KV staging for one serialized workspace.
// The caller retains every bound Weight until Close.
type Decoder struct {
	ptr                                 unsafe.Pointer
	dim, heads, kvheads, layers, maxlen int
	hidden                              int
	outputRows                          int
	littleBit                           bool
	bf16Output                          bool
	halfKV                              bool
	boundHalfLayers                     int
	sharedK, sharedV                    []unsafe.Pointer
}

func NewDecoder(dim, hidden, heads, kvheads, layers, maxlen int, eps, scale float32, norm []float32) *Decoder {
	return newDecoder(dim, hidden, heads, kvheads, layers, maxlen, eps, scale, norm, false)
}

// NewDecoderF16KV requires a shared FP16 K/V cache for every layer.
func NewDecoderF16KV(dim, hidden, heads, kvheads, layers, maxlen int, eps, scale float32, norm []float32) *Decoder {
	return newDecoder(dim, hidden, heads, kvheads, layers, maxlen, eps, scale, norm, true)
}

func newDecoder(dim, hidden, heads, kvheads, layers, maxlen int, eps, scale float32, norm []float32, halfKV bool) *Decoder {
	if dim <= 0 || dim > 65536 || hidden <= 0 || hidden > 262144 || heads <= 0 || heads > 256 || kvheads <= 0 || heads%kvheads != 0 || layers <= 0 || layers > 256 || maxlen <= 0 || maxlen > 16384 || len(norm) != dim {
		return nil
	}
	p := C.gllm_decode_new(C.int(dim), C.int(hidden), C.int(heads), C.int(kvheads), C.int(layers), C.int(maxlen), C.float(eps), C.float(scale), (*C.float)(unsafe.Pointer(&norm[0])), C.bool(halfKV))
	if p == nil {
		return nil
	}
	return &Decoder{ptr: p, hidden: hidden, dim: dim, heads: heads, kvheads: kvheads, layers: layers, maxlen: maxlen, halfKV: halfKV, sharedK: make([]unsafe.Pointer, layers), sharedV: make([]unsafe.Pointer, layers)}
}
func (d *Decoder) Close() {
	if d != nil && d.ptr != nil {
		C.gllm_decode_release(d.ptr)
		d.ptr = nil
		clear(d.sharedK)
		clear(d.sharedV)
	}
}

// DefaultRowsPerGroup returns the bound graph's uncalibrated SIMD group
// count. Calibration uses this as the incumbent when no override is set.
func (d *Decoder) DefaultRowsPerGroup() int {
	if d == nil || d.ptr == nil {
		return 0
	}
	return int(C.gllm_decode_default_rows(d.ptr))
}

// DecodeQ4_1 identifies affine Q4_1 in Decoder.BindLayer and BindOutput.
const DecodeQ4_1 = C.GLLMDecodeQ41

func (d *Decoder) BindLayer(index int, w [7]*Weight, quant [7]uint32, norm, ffn, qnorm, knorm []float32, window int) bool {
	if d == nil || d.ptr == nil || index < 0 || index >= d.layers || len(norm) != d.dim || len(ffn) != d.dim || (len(qnorm) != 0 && len(qnorm) != 128) || (len(knorm) != 0 && len(knorm) != 128) {
		return false
	}
	// A shared expert can be narrower than the dense prefix. The
	// decoder's hidden width is the capacity of the common scratch.
	if w[4] == nil || w[4].rows <= 0 || w[4].rows > d.hidden {
		return false
	}
	width := w[4].rows
	rows := [7]int{d.heads * 128, d.kvheads * 128, d.kvheads * 128, d.dim, width, width, d.dim}
	cols := [7]int{d.dim, d.dim, d.dim, d.heads * 128, d.dim, d.dim, width}
	for i, v := range w {
		if v == nil || v.ptr == nil || v.rows != rows[i] || v.cols != cols[i] || (quant[i] != 4 && quant[i] != 6 && quant[i] != 8 && quant[i] != DecodeQ4_1) {
			return false
		}
	}
	var qn, kn *C.float
	if len(qnorm) > 0 {
		qn = (*C.float)(unsafe.Pointer(&qnorm[0]))
	}
	if len(knorm) > 0 {
		kn = (*C.float)(unsafe.Pointer(&knorm[0]))
	}
	ok := bool(C.gllm_decode_layer(d.ptr, C.int(index), w[0].ptr, w[1].ptr, w[2].ptr, w[3].ptr, w[4].ptr, w[5].ptr, w[6].ptr, (*C.uint32_t)(unsafe.Pointer(&quant[0])), (*C.float)(unsafe.Pointer(&norm[0])), (*C.float)(unsafe.Pointer(&ffn[0])), qn, kn, C.int(window)))
	runtime.KeepAlive(w)
	return ok
}

// BindAttentionGate adds a sigmoid projection and optional Muse post norms.
// As with BindLayer the caller owns the projection for the decoder lifetime.
func (d *Decoder) BindAttentionGate(index int, w *Weight, quant uint32, noRoPE bool, postAttention, postFFN []float32) bool {
	if d == nil || d.ptr == nil || index < 0 || index >= d.layers || w == nil || w.ptr == nil ||
		w.rows != d.heads*128 || w.cols != d.dim || (quant != 4 && quant != 6) ||
		len(postAttention) != len(postFFN) || (len(postAttention) != 0 && len(postAttention) != d.dim) {
		return false
	}
	ok := bool(C.gllm_decode_bind_gate(d.ptr, C.int(index), w.ptr, C.uint32_t(quant), C.bool(noRoPE), floatPtr(postAttention), floatPtr(postFFN)))
	runtime.KeepAlive(w)
	return ok
}

// BindRoutedExperts adds a corrected sigmoid router and packed experts to
// the layer's always-on SwiGLU. The caller retains the bank.
func (d *Decoder) BindRoutedExperts(index int, bank *InklingExperts, router, correction []float32, topK int, scale, minSum float32) bool {
	if d == nil || d.ptr == nil || index < 0 || index >= d.layers || bank == nil || bank.ptr == nil || bank.dim != d.dim ||
		len(router) != bank.experts*d.dim || len(correction) != bank.experts || topK < 1 || topK > min(bank.experts, 32) || !(minSum > 0) {
		return false
	}
	ok := bool(C.gllm_decode_bind_experts(d.ptr, C.int(index), bank.ptr, floatPtr(router), floatPtr(correction), C.uint32_t(topK), C.float(scale), C.float(minSum)))
	runtime.KeepAlive(bank)
	return ok
}

// BindLittleBitLayer binds the packed device handles for a scalar decoder
// layer. The caller owns the weights for the lifetime of the decoder.
func (d *Decoder) BindLittleBitLayer(index int, w [7]*LittleBitWeight, norm, ffn, qnorm, knorm []float32, window int) bool {
	if d == nil || d.ptr == nil || d.halfKV || index < 0 || index >= d.layers || len(norm) != d.dim || len(ffn) != d.dim || (len(qnorm) != 0 && len(qnorm) != 128) || (len(knorm) != 0 && len(knorm) != 128) {
		return false
	}
	rows := [7]int{d.heads * 128, d.kvheads * 128, d.kvheads * 128, d.dim, d.hidden, d.hidden, d.dim}
	cols := [7]int{d.dim, d.dim, d.dim, d.heads * 128, d.dim, d.dim, d.hidden}
	for i, v := range w {
		if v == nil || v.ptr == nil || v.rows != rows[i] || v.cols != cols[i] {
			return false
		}
	}
	var qn, kn *C.float
	if len(qnorm) > 0 {
		qn = (*C.float)(unsafe.Pointer(&qnorm[0]))
	}
	if len(knorm) > 0 {
		kn = (*C.float)(unsafe.Pointer(&knorm[0]))
	}
	ok := bool(C.gllm_decode_littlebit_layer(d.ptr, C.int(index), w[0].ptr, w[1].ptr, w[2].ptr, w[3].ptr, w[4].ptr, w[5].ptr, w[6].ptr,
		(*C.float)(unsafe.Pointer(&norm[0])), (*C.float)(unsafe.Pointer(&ffn[0])), qn, kn, C.int(window)))
	runtime.KeepAlive(w)
	if ok {
		d.littleBit = true
	}
	return ok
}

// ShiftCache retains a chronological suffix. Absolute RoPE angles are supplied
// separately from the physical cache position by Step's caller.
func (d *Decoder) ShiftCache(length, drop int) bool {
	if d == nil || d.ptr == nil || length < 0 || length > d.maxlen || drop <= 0 || drop > length {
		return false
	}
	return bool(C.gllm_decode_shift_cache(d.ptr, C.int(length), C.int(drop)))
}

// GrowCache preserves all live rows while increasing an owned cache's capacity.
// Shared Go caches cannot grow here: their owner controls storage and pinning.
func (d *Decoder) GrowCache(length, capacity int) bool {
	if d == nil || d.ptr == nil || length < 0 || length > d.maxlen || capacity <= d.maxlen || capacity > 16384 {
		return false
	}
	if !bool(C.gllm_decode_grow_cache(d.ptr, C.int(length), C.int(capacity))) {
		return false
	}
	d.maxlen = capacity
	return true
}

func (d *Decoder) Cache(layer, pos int, k, v []float32, upload bool) bool {
	if d == nil || d.ptr == nil || d.halfKV || layer < 0 || layer >= d.layers || pos < 0 || pos >= d.maxlen {
		return false
	}
	n := d.kvheads * 128
	if upload {
		n *= pos
	}
	if len(k) < n || len(v) < n {
		return false
	}
	if n == 0 {
		return true
	}
	C.gllm_decode_cache(d.ptr, C.int(layer), C.int(pos), unsafe.Pointer(&k[0]), unsafe.Pointer(&v[0]), C.bool(upload))
	runtime.KeepAlive(d)
	return true
}

// CacheAppend uploads only the [from,pos) suffix of the layer's K/V rows,
// letting repeated chunked-prefill syncs avoid re-copying an already-resident
// prefix. from is clamped to pos by the caller; from==pos is a no-op success.
func (d *Decoder) CacheAppend(layer, from, pos int, k, v []float32) bool {
	if d == nil || d.ptr == nil || d.halfKV || layer < 0 || layer >= d.layers || from < 0 || pos < from || pos > d.maxlen {
		return false
	}
	n := d.kvheads * 128 * pos
	if len(k) < n || len(v) < n {
		return false
	}
	if pos == from {
		return true
	}
	ok := bool(C.gllm_decode_cache_append(d.ptr, C.int(layer), C.int(from), C.int(pos), (*C.float)(unsafe.Pointer(&k[0])), (*C.float)(unsafe.Pointer(&v[0]))))
	runtime.KeepAlive(d)
	return ok
}

// Step writes the current KV row and returns only the requested outputs.
// A step with no outputs can stop after the final layer's K/V projections.
func (d *Decoder) Step(input, sn, cs []float32, pairs, pos int, interleaved bool, temperature float32, residual, output []float32, logits []float32, recent []uint32, penalty float32, next *uint32) bool {
	if d == nil || d.ptr == nil || d.halfKV && d.boundHalfLayers != d.layers ||
		pos < 0 || pos >= d.maxlen || pairs != 64 || len(input) < d.dim || len(sn) < pairs || len(cs) < pairs {
		return false
	}
	if (residual != nil && len(residual) < d.dim) || (output != nil && len(output) < d.dim) {
		return false
	}
	var lp *C.float
	if logits != nil {
		if d.outputRows == 0 || len(logits) != d.outputRows {
			return false
		}
		lp = (*C.float)(unsafe.Pointer(&logits[0]))
	}
	var rp, np *C.uint32_t
	if next != nil {
		if d.outputRows == 0 || len(recent) > 64 || (penalty <= 0 || math.IsNaN(float64(penalty)) || math.IsInf(float64(penalty), 0)) {
			return false
		}
		np = (*C.uint32_t)(unsafe.Pointer(next))
		if len(recent) > 0 {
			rp = (*C.uint32_t)(unsafe.Pointer(&recent[0]))
		}
	}
	ok := bool(C.gllm_decode_step(d.ptr,
		(*C.float)(unsafe.Pointer(&input[0])), (*C.float)(unsafe.Pointer(&sn[0])), (*C.float)(unsafe.Pointer(&cs[0])),
		C.int(pairs), C.int(pos), C.bool(interleaved), C.float(temperature),
		(*C.float)(unsafe.Pointer(unsafe.SliceData(residual))), (*C.float)(unsafe.Pointer(unsafe.SliceData(output))),
		lp, rp, C.uint32_t(len(recent)), C.float(penalty), np))
	runtime.KeepAlive(d)
	return ok
}

func (d *Decoder) BindOutput(w *Weight, quant uint32) bool {
	if d == nil || d.ptr == nil || w == nil || w.ptr == nil || w.cols != d.dim || w.rows <= 0 || (quant != 4 && quant != 6 && quant != 8 && quant != 16 && quant != DecodeQ4_1) {
		return false
	}
	ok := bool(C.gllm_decode_output(d.ptr, w.ptr, C.uint32_t(quant)))
	runtime.KeepAlive(w)
	if ok {
		d.outputRows = w.rows
		d.bf16Output = quant == 16
	}
	return ok
}

// BindCache borrows already pinned Go allocations. The owner must release
// the decoder before unpinning or replacing either allocation.
func (d *Decoder) BindCache(index int, k, v []float32) bool {
	return bindDecoderCache(d, index, k, v)
}

// BindCacheF16 borrows pinned IEEE binary16 storage for the lifetime of the
// decoder. This mode has no owned duplicate cache.
func (d *Decoder) BindCacheF16(index int, k, v []uint16) bool {
	return bindDecoderCache(d, index, k, v)
}

func bindDecoderCache[T float32 | uint16](d *Decoder, index int, k, v []T) bool {
	var zero T
	elementBytes := int(unsafe.Sizeof(zero))
	if d == nil || d.ptr == nil || d.halfKV != (elementBytes == 2) || index < 0 || index >= d.layers {
		return false
	}
	n := d.maxlen * d.kvheads * 128
	page := os.Getpagesize()
	bytes := (n*elementBytes + page - 1) / page * page
	if len(k) < n || len(v) < n || cap(k) < bytes/elementBytes || cap(v) < bytes/elementBytes ||
		uintptr(unsafe.Pointer(&k[0]))%uintptr(page) != 0 || uintptr(unsafe.Pointer(&v[0]))%uintptr(page) != 0 {
		return false
	}
	ok := bool(C.gllm_decode_bind_cache(d.ptr, C.int(index), unsafe.Pointer(&k[0]), unsafe.Pointer(&v[0]), C.NSUInteger(bytes)))
	if ok {
		if d.halfKV && d.sharedK[index] == nil {
			d.boundHalfLayers++
		}
		d.sharedK[index], d.sharedV[index] = unsafe.Pointer(&k[0]), unsafe.Pointer(&v[0])
	}
	runtime.KeepAlive(k)
	runtime.KeepAlive(v)
	runtime.KeepAlive(d)
	return ok
}

// PrefillBatch submits the complete dense graph in one command buffer. The
// caller serializes use of the decoder and owns disjoint K/V layer slices.
// Only the new suffix and outputs are published, after successful completion
// and a final cancellation check. A false result leaves all Go data unchanged.
func (d *Decoder) PrefillBatch(ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]float32, residual, output []float32) (bool, error) {
	return decoderPrefillBatch(d, ctx, input, sn, cs, temperature, start, batch, interleaved, tiled, keys, values, residual, output, nil, 1, nil, C.GLLM_PREFILL_ALL_ROWS)
}

// PrefillBatchF16 publishes only the new rows of the shared FP16 cache.
func (d *Decoder) PrefillBatchF16(ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]uint16, residual, output []float32) (bool, error) {
	return decoderPrefillBatch(d, ctx, input, sn, cs, temperature, start, batch, interleaved, tiled, keys, values, residual, output, nil, 1, nil, C.GLLM_PREFILL_ALL_ROWS)
}

// PrefillGeneration publishes the full KV suffix and, when requested, just the
// last residual and output rows in the corresponding slots of the output slabs.
func (d *Decoder) PrefillGeneration(ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]float32, residual, output []float32, last bool) (bool, error) {
	return decoderPrefillGeneration(d, ctx, input, sn, cs, temperature, start, batch, interleaved, tiled, keys, values, residual, output, last)
}

// PrefillGenerationF16 is PrefillGeneration with a shared FP16 cache.
func (d *Decoder) PrefillGenerationF16(ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]uint16, residual, output []float32, last bool) (bool, error) {
	return decoderPrefillGeneration(d, ctx, input, sn, cs, temperature, start, batch, interleaved, tiled, keys, values, residual, output, last)
}

// PrefillPrivatePrefix populates a fresh decoder's private KV buffers without
// publishing hidden states. The one-shot graph releases its scratch afterward.
func (d *Decoder) PrefillPrivatePrefix(ctx context.Context, input, sn, cs, temperature []float32, batch int, interleaved bool) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if d == nil || d.ptr == nil || d.halfKV || d.littleBit || batch < 2 || batch > min(256, d.maxlen) ||
		len(input) != batch*d.dim || len(sn) != batch*64 || len(cs) != batch*64 || len(temperature) != batch {
		return false, nil
	}
	for layer := range d.sharedK {
		if d.sharedK[layer] != nil || d.sharedV[layer] != nil {
			return false, nil
		}
	}
	ok := bool(C.gllm_prefill_batch(d.ptr, floatPtr(input), floatPtr(sn), floatPtr(cs), floatPtr(temperature),
		0, C.int(batch), C.bool(interleaved), true, nil, nil, 1, C.GLLM_PREFILL_KV_ONLY))
	err := ctx.Err()
	publish := ok && err == nil
	C.gllm_prefill_finish_private_prefix(d.ptr, C.int(batch), C.bool(publish))
	runtime.KeepAlive(d)
	return publish, err
}

func decoderPrefillGeneration[T float32 | uint16](d *Decoder, ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]T, residual, output []float32, last bool) (bool, error) {
	mode := C.GLLMPrefillOutput(C.GLLM_PREFILL_KV_ONLY)
	if last {
		mode = C.GLLM_PREFILL_LAST_ROW
	}
	return decoderPrefillBatch(d, ctx, input, sn, cs, temperature, start, batch, interleaved, tiled, keys, values, residual, output, nil, 1, nil, mode)
}

// VerifyBatch submits body, vocabulary projection and position-specific greedy
// reduction together. Hidden states never round-trip through the CPU between
// these operations. All public outputs retain the prefill transaction boundary.
func (d *Decoder) VerifyBatch(ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]float32, residual, output []float32, recent [][]uint32, penalty float32, tokens []uint32) (bool, error) {
	return decoderVerifyBatch(d, ctx, input, sn, cs, temperature, start, batch, interleaved, tiled, keys, values, residual, output, recent, penalty, tokens)
}

// VerifyBatchF16 is VerifyBatch with a shared FP16 cache.
func (d *Decoder) VerifyBatchF16(ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]uint16, residual, output []float32, recent [][]uint32, penalty float32, tokens []uint32) (bool, error) {
	return decoderVerifyBatch(d, ctx, input, sn, cs, temperature, start, batch, interleaved, tiled, keys, values, residual, output, recent, penalty, tokens)
}

func decoderVerifyBatch[T float32 | uint16](d *Decoder, ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]T, residual, output []float32, recent [][]uint32, penalty float32, tokens []uint32) (bool, error) {
	if batch < 2 || batch > 8 || len(recent) != batch || len(tokens) < batch || penalty <= 0 || math.IsNaN(float64(penalty)) || math.IsInf(float64(penalty), 0) {
		return false, nil
	}
	for _, history := range recent {
		if len(history) > 64 {
			return false, nil
		}
	}
	return decoderPrefillBatch(d, ctx, input, sn, cs, temperature, start, batch, interleaved, tiled, keys, values, residual, output, recent, penalty, tokens, C.GLLM_PREFILL_ALL_ROWS)
}

func decoderPrefillBatch[T float32 | uint16](d *Decoder, ctx context.Context, input, sn, cs, temperature []float32, start, batch int, interleaved, tiled bool, keys, values [][]T, residual, output []float32, recent [][]uint32, penalty float32, tokens []uint32, mode C.GLLMPrefillOutput) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	minBatch := 1
	if mode == C.GLLM_PREFILL_ALL_ROWS {
		minBatch = 2
	}
	var zero T
	if d == nil || d.ptr == nil || d.halfKV != (unsafe.Sizeof(zero) == 2) || d.halfKV && d.boundHalfLayers != d.layers ||
		batch < minBatch || batch > 256 || start < 0 || start > d.maxlen-batch || len(keys) != d.layers || len(values) != d.layers ||
		len(input) < batch*d.dim || len(residual) < batch*d.dim || len(output) < batch*d.dim || len(sn) < batch*64 || len(cs) < batch*64 || len(temperature) < batch {
		return false, nil
	}
	if recent != nil && (d.outputRows <= 0 || d.bf16Output || d.littleBit) {
		return false, nil
	}
	n := (start + batch) * d.kvheads * 128
	for layer := range keys {
		if len(keys[layer]) < n || len(values[layer]) < n || (d.sharedK[layer] != nil && (d.sharedK[layer] != unsafe.Pointer(&keys[layer][0]) || d.sharedV[layer] != unsafe.Pointer(&values[layer][0]))) {
			return false, nil
		}
	}
	// Go is authoritative, including branch restores at the same address and
	// position. Shared caches are read directly; private caches resync every
	// prefix, regardless of the previous prefill/decode synchronization count.
	for layer := range keys {
		if d.sharedK[layer] == nil && start != 0 {
			C.gllm_decode_cache(d.ptr, C.int(layer), C.int(start), unsafe.Pointer(&keys[layer][0]), unsafe.Pointer(&values[layer][0]), true)
		}
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	var rp, cp *C.uint32_t
	if recent != nil {
		history := argmaxBatchHistoryPool.Get().(*argmaxBatchHistory)
		defer argmaxBatchHistoryPool.Put(history)
		for i := range recent {
			history.counts[i] = uint32(len(recent[i]))
			copy(history.tokens[i*64:], recent[i])
		}
		rp, cp = (*C.uint32_t)(unsafe.Pointer(&history.tokens[0])), (*C.uint32_t)(unsafe.Pointer(&history.counts[0]))
	}
	ok := bool(C.gllm_prefill_batch(d.ptr, (*C.float)(unsafe.Pointer(&input[0])), (*C.float)(unsafe.Pointer(&sn[0])), (*C.float)(unsafe.Pointer(&cs[0])), (*C.float)(unsafe.Pointer(&temperature[0])), C.int(start), C.int(batch), C.bool(interleaved), C.bool(tiled), rp, cp, C.float(penalty), mode))
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if !ok {
		return false, nil
	}
	// Everything below is validated and cannot fail. A request's generation
	// lock prevents observers from seeing an intermediate publication.
	for layer := range keys {
		C.gllm_prefill_publish_cache(d.ptr, C.int(layer), C.int(start), C.int(batch), unsafe.Pointer(&keys[layer][0]), unsafe.Pointer(&values[layer][0]))
	}
	if mode != C.GLLM_PREFILL_KV_ONLY {
		C.gllm_prefill_publish_output(d.ptr, C.int(batch), (*C.float)(unsafe.Pointer(&residual[0])), (*C.float)(unsafe.Pointer(&output[0])), mode)
	}
	if recent != nil {
		C.gllm_prefill_publish_tokens(d.ptr, C.int(batch), (*C.uint32_t)(unsafe.Pointer(&tokens[0])))
	}
	runtime.KeepAlive(keys)
	runtime.KeepAlive(values)
	runtime.KeepAlive(d)
	return true, nil
}

// PrefillScratchBytes reports retained scratch, including pending KV rows.
func (d *Decoder) PrefillScratchBytes() int {
	if d == nil || d.ptr == nil {
		return 0
	}
	return int(C.gllm_prefill_bytes(d.ptr))
}

// GeluFFN keeps all intermediate activations on the GPU. batch is bounded
// to the shared prefill workspace limit; inputs/outputs are token-major.
func GeluFFN(g, u, d *Weight, quant [3]uint32, x, out []float32, batch int) bool {
	if g == nil || u == nil || d == nil || g.ptr == nil || u.ptr == nil || d.ptr == nil || batch < 1 || batch > 256 || g.rows != u.rows || g.cols != u.cols || d.cols != g.rows || len(x) != batch*g.cols || len(out) != batch*d.rows {
		return false
	}
	ok := bool(C.gllm_geglu(g.ptr, u.ptr, d.ptr, (*C.uint32_t)(unsafe.Pointer(&quant[0])), (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])), C.int(batch)))
	runtime.KeepAlive(g)
	runtime.KeepAlive(u)
	runtime.KeepAlive(d)
	return ok
}

// GemmaOutput uses the vectorized matvec and optionally reduces logits on GPU.
func GemmaOutput(w *Weight, quant uint32, x, out []float32, recent []uint32, penalty float32, next *uint32) bool {
	if w == nil || w.ptr == nil || len(x) != w.cols || w.cols <= 0 || w.rows <= 0 || len(recent) > 64 || penalty <= 0 || math.IsNaN(float64(penalty)) || math.IsInf(float64(penalty), 0) {
		return false
	}
	var op *C.float
	var rp, np *C.uint32_t
	if next == nil {
		if len(out) != w.rows {
			return false
		}
		op = (*C.float)(unsafe.Pointer(&out[0]))
	} else {
		np = (*C.uint32_t)(unsafe.Pointer(next))
	}
	if len(recent) > 0 {
		rp = (*C.uint32_t)(unsafe.Pointer(&recent[0]))
	}
	ok := bool(C.gllm_gemma_output(w.ptr, C.uint32_t(quant), (*C.float)(unsafe.Pointer(&x[0])), op, rp, C.uint32_t(len(recent)), C.float(penalty), np))
	runtime.KeepAlive(w)
	return ok
}

// Project computes one dense attention projection for a bounded contiguous batch.
func (d *Decoder) Project(layer, matrix int, x, out []float32, batch int) bool {
	if d == nil || d.ptr == nil || d.littleBit || layer < 0 || layer >= d.layers || matrix < 0 || matrix > 3 || batch < 16 || batch > 256 {
		return false
	}
	cols, rows := d.dim, d.heads*128
	if matrix == 1 || matrix == 2 {
		rows = d.kvheads * 128
	}
	if matrix == 3 {
		cols, rows = d.heads*128, d.dim
	}
	if batch > len(x)/cols || batch > len(out)/rows {
		return false
	}
	ok := bool(C.gllm_decode_project(d.ptr, C.int(layer), C.int(matrix), (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])), C.int(batch)))
	runtime.KeepAlive(d)
	return ok
}

// ProjectQKV is Project for matrices 0, 1, and 2 (Q, K, V) fused into one
// command buffer and one CPU/GPU synchronization instead of three separate
// Project calls -- see gllm_decode_project_qkv's doc comment. qOut/kOut/vOut
// are [batch][heads*128]/[batch][kvheads*128]/[batch][kvheads*128] slabs.
func (d *Decoder) ProjectQKV(layer int, x, qOut, kOut, vOut []float32, batch int) bool {
	if d == nil || d.ptr == nil || d.littleBit || layer < 0 || layer >= d.layers || batch < 16 || batch > 256 {
		return false
	}
	qRows, kvRows := d.heads*128, d.kvheads*128
	if batch > len(x)/d.dim || batch > len(qOut)/qRows || batch > len(kOut)/kvRows || batch > len(vOut)/kvRows {
		return false
	}
	ok := C.gllm_decode_project_qkv(d.ptr, C.int(layer), (*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&qOut[0])), (*C.float)(unsafe.Pointer(&kOut[0])), (*C.float)(unsafe.Pointer(&vOut[0])), C.int(batch))
	runtime.KeepAlive(d)
	return ok != 0
}

// BatchAttention computes causal batched multi-head attention for one
// layer over query positions [startPos, startPos+batch) against that
// layer's persistent K/V buffers, honoring its configured sliding window
// (bound once by BindLayer). The caller must sync those buffers through
// position startPos+batch-1 first (see Cache) -- see
// gllm_decode_batch_attention's doc comment for the full contract. q and
// out are [batch][heads][128] slabs.
func (d *Decoder) BatchAttention(layer int, q []float32, startPos, batch int, out []float32) bool {
	if d == nil || d.ptr == nil || d.halfKV || layer < 0 || layer >= d.layers || batch <= 0 || batch > 256 || startPos < 0 {
		return false
	}
	width := d.heads * 128
	if batch > len(q)/width || batch > len(out)/width {
		return false
	}
	ok := C.gllm_decode_batch_attention(d.ptr, C.int(layer), (*C.float)(unsafe.Pointer(&q[0])), C.int(startPos), C.int(batch), (*C.float)(unsafe.Pointer(&out[0])))
	runtime.KeepAlive(d)
	return bool(ok)
}

// BatchAttentionTiled is BatchAttention split into independent 32-position
// chunks per (token, head) instead of one simdgroup serially walking a
// token's whole causal range -- see gllm_decode_batch_attention_tiled's doc
// comment. Same contract and shapes as BatchAttention.
func (d *Decoder) BatchAttentionTiled(layer int, q []float32, startPos, batch int, out []float32) bool {
	if d == nil || d.ptr == nil || d.halfKV || layer < 0 || layer >= d.layers || batch <= 0 || batch > 256 || startPos < 0 {
		return false
	}
	width := d.heads * 128
	if batch > len(q)/width || batch > len(out)/width {
		return false
	}
	ok := C.gllm_decode_batch_attention_tiled(d.ptr, C.int(layer), (*C.float)(unsafe.Pointer(&q[0])), C.int(startPos), C.int(batch), (*C.float)(unsafe.Pointer(&out[0])))
	runtime.KeepAlive(d)
	return bool(ok)
}

// BatchScratchBytes reports retained process-wide activation buffers. Model
// weights, per-weight vectors and Metal driver allocations are excluded.
func BatchScratchBytes() uint64 { return uint64(C.gllm_batch_scratch_bytes()) }

// ProcessMemory reports Mach task counters without forking a process. Resident
// file mappings and charged physical footprint measure different quantities;
// page-ins are VM events, not a count of SSD reads.
func ProcessMemory() (resident, footprint, faults, pageins uint64, ok bool) {
	var r, p, f, i C.uint64_t
	ok = bool(C.gllm_process_memory(&r, &p, &f, &i))
	return uint64(r), uint64(p), uint64(f), uint64(i), ok
}

//go:embed encoder.metal
var encoderSource string

var encoderInit = sync.OnceValue(func() bool {
	source := C.CString(encoderSource)
	defer C.free(unsafe.Pointer(source))
	return bool(C.gllm_encoder_init(source))
})

// EncoderGraph is a shared transformer encoder graph for 128-channel heads.
type EncoderGraph struct {
	mu          sync.Mutex
	ptr         unsafe.Pointer
	dim, layers int
	loaded      uint64
	affine      bool
}

type EncoderMatrix struct {
	Data []byte // read-only OS mmap range
	Type uint32
}

func NewEncoderGraph(dim, hidden, layers int, epsilon float32, affine bool) *EncoderGraph {
	if dim < 1 || dim > 4096 || hidden < 1 || hidden > 16384 || layers < 1 || layers > 64 || !encoderInit() {
		return nil
	}
	ptr := C.gllm_encoder_new(C.uint32_t(dim), C.uint32_t(hidden), C.uint32_t(layers), C.float(epsilon), C.bool(affine))
	if ptr == nil {
		return nil
	}
	return &EncoderGraph{ptr: ptr, dim: dim, layers: layers, affine: affine}
}

// SetLayer borrows matrix bytes from a mapping that must outlive the graph.
func (g *EncoderGraph) SetLayer(i int, matrices [7]EncoderMatrix, parameters []float32) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.ptr == nil || i < 0 || i >= g.layers || len(parameters) == 0 || g.loaded&(1<<i) != 0 {
		return false
	}
	for j, m := range matrices {
		if (len(m.Data) == 0) != (j == 4 && g.affine) {
			return false
		}
	}
	for j, m := range matrices {
		if len(m.Data) == 0 {
			continue
		}
		if !bool(C.gllm_encoder_set_matrix(g.ptr, C.uint32_t(i), C.uint32_t(j),
			unsafe.Pointer(unsafe.SliceData(m.Data)), C.size_t(len(m.Data)), C.uint32_t(m.Type))) {
			return false
		}
	}
	if !bool(C.gllm_encoder_set_vectors(g.ptr, C.uint32_t(i), (*C.float)(unsafe.Pointer(&parameters[0])), C.size_t(len(parameters)))) {
		return false
	}
	g.loaded |= 1 << i
	return true
}

func (g *EncoderGraph) Close() {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	C.gllm_encoder_close(g.ptr)
	g.ptr = nil
}

// MaxBidirectionalRows reports the graph's shape-dependent capacity with
// bounded feed-forward scratch. Only a single affine sequence can exceed
// the ordinary encoder row limit.
func (g *EncoderGraph) MaxBidirectionalRows() int {
	if g == nil {
		return 0
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return int(C.gllm_encoder_max_bidirectional_rows(g.ptr))
}

// Forward executes a whole tower with GPU-resident intermediate activations.
// A causal call copies back just the final row.
func (g *EncoderGraph) Forward(ctx context.Context, x, phases []float32, sequence int, causal bool) (bool, error) {
	return g.forward(ctx, x, phases, sequence, causal, nil)
}

// ForwardPacked runs independent causal sequences of varying lengths. ends
// contains the exclusive end of every sequence. Only its last row is copied back.
func (g *EncoderGraph) ForwardPacked(ctx context.Context, x, phases []float32, ends []uint32) (bool, error) {
	if len(ends) == 0 || len(phases)%128 != 0 {
		return false, nil
	}
	return g.forward(ctx, x, phases, len(phases)/128, true, ends)
}

func (g *EncoderGraph) forward(ctx context.Context, x, phases []float32, sequence int, causal bool, ends []uint32) (bool, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if g.ptr == nil || g.loaded != (uint64(1)<<g.layers)-1 || len(x) == 0 || len(x)%g.dim != 0 || sequence < 1 {
		return false, nil
	}
	total := len(x) / g.dim
	maxRows := int(C.GLLMEncoderMaxRows)
	if !causal && len(ends) == 0 {
		maxRows = int(C.gllm_encoder_max_bidirectional_rows(g.ptr))
		if sequence != total {
			maxRows = min(maxRows, int(C.GLLMEncoderMaxRows))
		}
	}
	if sequence > maxRows || total > maxRows || len(phases) != sequence*128 {
		return false, nil
	}
	first := uint32(0)
	for _, end := range ends {
		if end <= first || end > uint32(total) || end-first > uint32(sequence) {
			return false, nil
		}
		first = end
	}
	if len(ends) > 0 && first != uint32(total) {
		return false, nil
	}
	rows := C.uint32_t(total)
	input := (*C.float)(unsafe.Pointer(&x[0]))
	endsPtr := (*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(ends)))
	count := C.uint32_t(len(ends))
	ok := bool(C.gllm_encoder_forward(g.ptr, input, (*C.float)(unsafe.Pointer(&phases[0])), rows, C.uint32_t(sequence), C.bool(causal), endsPtr, count))
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if ok {
		C.gllm_encoder_publish(g.ptr, input, rows, C.bool(causal), endsPtr, count)
	}
	return ok, nil
}
