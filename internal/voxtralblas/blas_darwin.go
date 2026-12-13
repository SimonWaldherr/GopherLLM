//go:build darwin && cgo

package voxtralblas

/*
#cgo CFLAGS: -DACCELERATE_NEW_LAPACK
#cgo LDFLAGS: -framework Accelerate
#cgo noescape normalize_silu
#cgo nocallback normalize_silu
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <dispatch/dispatch.h>
static void voxtral_sgemm(int n, int rows, int cols, int stride, const float *w, const float *x, float *out) {
 cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, rows, cols, 1, x, cols, w, cols, 0, out, stride);
}

typedef struct {
 int n, rows, cols, workers;
 const float *w, *x;
 float *out;
} voxtral_projection;

static void voxtral_projection_worker(void *arg, size_t i) {
 const voxtral_projection *p = arg;
 size_t start = p->rows * i / p->workers;
 size_t end = p->rows * (i + 1) / p->workers;
 voxtral_sgemm(p->n, end - start, p->cols, p->rows,
               p->w + start * p->cols, p->x, p->out + start);
}

static void voxtral_project(int n, int rows, int cols, int workers, const float *w, const float *x, float *out) {
 voxtral_projection p = {n, rows, cols, workers, w, x, out};
 dispatch_apply_f(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &p, voxtral_projection_worker);
}

static void normalize_silu(const float *src, float *dst, const float *gamma,
        const float *denom, size_t stride, size_t channels, int width, float scale) {
    float normalized[width];
    double exponent[width], exponential[width];
    for (size_t c = 0; c < channels; ++c) {
        const float *in = src + c * stride;
        float *out = dst + c * stride;
        for (int i = 0; i < width; ++i) {
            float value = in[i] / denom[i] * scale * gamma[c];
            normalized[i] = value;
            exponent[i] = -(double)value;
        }
        vvexp(exponential, exponent, &width);
        for (int i = 0; i < width; ++i) {
            out[i] = normalized[i] / (1.0f + (float)exponential[i]);
        }
    }
}
typedef struct {
 int n,total,heads,dim,past,window,stride,workers;
 float scale;
 const float *q,*k,*v;
 float *scores,*out;
} voxtral_attention_job;

// Normalize the visible span before zeroing the causal mask. The vector
// operations share the existing score row and work with unaligned starts.
static void voxtral_softmax(float *row, int count) {
 float largest=-INFINITY,sum=0;
 if(count>=128) {
  vDSP_maxv(row,1,&largest,count);
  float shift=-largest;
  vDSP_vsadd(row,1,&shift,row,1,count);
  vvexpf(row,row,&count);
  vDSP_sve(row,1,&sum,count);
  vDSP_vsdiv(row,1,&sum,row,1,count);
  return;
 }
 for(int j=0;j<count;j++)largest=fmaxf(largest,row[j]);
 for(int j=0;j<count;j++){row[j]=expf(row[j]-largest);sum+=row[j];}
 for(int j=0;j<count;j++)row[j]/=sum;
}

static void channel_bias_silu(int rows, int n, const float *bias, float *out) {
 float temp[1024], one = 1;
 for (int r = 0; r < rows; r++) {
  float *row = out + (size_t)r * n;
  for (int first = 0; first < n; first += 1024) {
   int count = n - first < 1024 ? n - first : 1024;
   float *chunk = row + first;
   vDSP_vsadd(chunk, 1, bias + r, chunk, 1, count);
   vDSP_vneg(chunk, 1, temp, 1, count);
   vvexpf(temp, temp, &count);
   vDSP_vsadd(temp, 1, &one, temp, 1, count);
   vDSP_svdiv(&one, temp, 1, temp, 1, count);
   vDSP_vmul(chunk, 1, temp, 1, chunk, 1, count);
  }
 }
}

static void spatial_attention_chw(int n, int keys, int values, int tile, float scale,
 const float *q, const float *k, const float *v, float *scores, float *out) {
 for (int first = 0; first < n; first += tile) {
  int rows = n - first < tile ? n - first : tile;
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, rows, n, keys,
   scale, q + first, n, k, n, 0, scores, n);
  for (int r = 0; r < rows; r++) voxtral_softmax(scores + (size_t)r * n, n);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, values, rows, n,
   1, v, n, scores, n, 0, out + first, n);
 }
}

static void voxtral_attention_worker(void *context, size_t worker) {
 voxtral_attention_job *job=(voxtral_attention_job *)context;
 int n=job->n,total=job->total,heads=job->heads,dim=job->dim;
 int past=job->past,window=job->window,stride=job->stride;
 float scale=job->scale;
 const float *q=job->q,*k=job->k,*v=job->v;
 float *scores=job->scores+worker*(size_t)n*total,*out=job->out;
 int width=heads*dim;
 for(int h=(int)worker;h<heads;h+=job->workers) {
  const float *kh=k+h*stride*dim,*vh=v+h*stride*dim;
  cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,total,dim,scale,q+h*dim,width,kh,dim,0,scores,total);
  for(int t=0;t<n;t++) {
   int end=past+t,lo=window>0 && end-window+1>0?end-window+1:0;
   float *row=scores+t*total;
   voxtral_softmax(row+lo,end-lo+1);
   for(int j=0;j<lo;j++)row[j]=0;
   for(int j=end+1;j<total;j++)row[j]=0;
  }
  cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,dim,total,1,scores,total,vh,dim,0,out+h*dim,width);
 }
}
static void voxtral_attention(int n,int total,int heads,int dim,int past,int window,int stride,float scale,const float *q,const float *k,const float *v,float *scores,float *out,int workers) {
 voxtral_attention_job job={n,total,heads,dim,past,window,stride,workers,scale,q,k,v,scores,out};
 // Workers own separate score matrices and disjoint output heads. Wait for
 // all of them before returning to Go or releasing pooled scratch.
 if(workers>1)dispatch_apply_f(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&job,voxtral_attention_worker);
 else voxtral_attention_worker(&job,0);
}
static void voxtral_gemm_nn(int m, int n, int k, const float *a, const float *b, float *c) {
 cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, a, k, b, n, 0, c, n);
}
*/
import "C"
import "unsafe"

func Mul(n, rows, cols int, w, x, out []float32) {
	MulWithOutputStride(n, rows, cols, rows, w, x, out)
}

// Project splits a short encoder batch by output channel. Every worker reads
// the same input frames and writes a disjoint range in each output row.
func Project(n, rows, cols, workers int, w, x, out []float32) {
	C.voxtral_project(C.int(n), C.int(rows), C.int(cols), C.int(workers), (*C.float)(unsafe.Pointer(&w[0])), (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])))
}

// MulWithOutputStride writes consecutive output channels into each token
// row of a larger, caller-owned matrix. Stride is measured in floats.
func MulWithOutputStride(n, rows, cols, stride int, w, x, out []float32) {
	C.voxtral_sgemm(C.int(n), C.int(rows), C.int(cols), C.int(stride), (*C.float)(unsafe.Pointer(&w[0])), (*C.float)(unsafe.Pointer(&x[0])), (*C.float)(unsafe.Pointer(&out[0])))
}

// NormalizeSiLU applies channel normalization and SiLU to a spatial window.
// The caller bounds the window size and provides one denominator per position.
// The exponent uses FP64. Normalization and the final division use FP32.
func NormalizeSiLU(src, dst, gamma, denom []float32, stride int, scale float32) {
	C.normalize_silu((*C.float)(unsafe.SliceData(src)), (*C.float)(unsafe.SliceData(dst)),
		(*C.float)(unsafe.SliceData(gamma)), (*C.float)(unsafe.SliceData(denom)),
		C.size_t(stride), C.size_t(len(gamma)), C.int(len(denom)), C.float(scale))
}

// GemmNN computes c[m×n] = a[m×k] · b[k×n], all row-major. It is the plain
// matrix product the YOLO convolution path needs after im2col (weights times
// patch columns), as opposed to Mul's weight-transposed layout.
func GemmNN(m, n, k int, a, b, c []float32) {
	C.voxtral_gemm_nn(C.int(m), C.int(n), C.int(k), (*C.float)(unsafe.Pointer(&a[0])), (*C.float)(unsafe.Pointer(&b[0])), (*C.float)(unsafe.Pointer(&c[0])))
}

// BiasSiLUCHW applies a bias per channel plane and SiLU in place. The caller
// supplies len(bias) contiguous planes of n values each.
func BiasSiLUCHW(n int, bias, out []float32) {
	C.channel_bias_silu(C.int(len(bias)), C.int(n), (*C.float)(unsafe.Pointer(&bias[0])), (*C.float)(unsafe.Pointer(&out[0])))
}

// SpatialAttentionCHW computes one unmasked head over channel-major maps
// Q[keyDim,n], K[keyDim,n], V[valueDim,n] and out[valueDim,n]. Caller
// supplies disjoint output and tile*n floats for the temporary score rows.
func SpatialAttentionCHW(n, keyDim, valueDim, tile int, scale float32, q, k, v, scores, out []float32) {
	C.spatial_attention_chw(C.int(n), C.int(keyDim), C.int(valueDim), C.int(tile), C.float(scale),
		(*C.float)(unsafe.Pointer(&q[0])), (*C.float)(unsafe.Pointer(&k[0])), (*C.float)(unsafe.Pointer(&v[0])),
		(*C.float)(unsafe.Pointer(&scores[0])), (*C.float)(unsafe.Pointer(&out[0])))
}

// stride is the per-head element stride within k/v (>= total); it lets a
// caller keep k/v allocated to a fixed per-head capacity across calls
// (growing it only when a chunk needs more) and just write new rows into it,
// instead of repacking every previously-cached position on every call.
func Attention(n, total, heads, dim, past, window, stride int, scale float32, q, k, v, scores, out []float32) {
	AttentionWithWorkers(n, total, heads, dim, past, window, stride, scale, q, k, v, scores, out, 1)
}

// AttentionWorkers bounds combined score storage to 4 MiB, or the serial size
// if one matrix already exceeds that budget. Single-frame encoder measurements
// did not benefit from GCD dispatch despite a faster isolated attention call.
func AttentionWorkers(n, total, heads, threads int) int {
	workers := min(heads, max(1, threads), max(1, (1<<20)/n/total))
	if n == 1 || n*total*heads < 16384 {
		return 1
	}
	return workers
}

// AttentionWithWorkers requires scores for workers*n*total floats. The caller
// obtains the bounded worker count from AttentionWorkers.
func AttentionWithWorkers(n, total, heads, dim, past, window, stride int, scale float32, q, k, v, scores, out []float32, workers int) {
	C.voxtral_attention(C.int(n), C.int(total), C.int(heads), C.int(dim), C.int(past), C.int(window), C.int(stride), C.float(scale), (*C.float)(unsafe.Pointer(&q[0])), (*C.float)(unsafe.Pointer(&k[0])), (*C.float)(unsafe.Pointer(&v[0])), (*C.float)(unsafe.Pointer(&scores[0])), (*C.float)(unsafe.Pointer(&out[0])), C.int(workers))
}
