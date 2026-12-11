package yolo

import (
	"fmt"
	"math"
	"sync"

	"github.com/SimonWaldherr/GopherLLM/internal/numeric"
)

// This file holds the building blocks of the native YOLO executor in
// yolo_model.go: CHW tensors, convolution (im2col + GEMM, plus a direct
// depthwise path), and the Ultralytics modules the supported generations are
// assembled from (Bottleneck, C2f/C3k2, C3k, SPPF, C2PSA). Every module is
// immutable after loading. Each forward owns its activation workspace.

// yoloTensor is a CHW activation map.
type yoloTensor struct {
	c, h, w int
	data    []float32
}

func (t yoloTensor) plane() int { return t.h * t.w }

// channels returns the view of channels [from, to) without copying; CHW
// layout keeps each channel range contiguous.
func (t yoloTensor) channels(from, to int) yoloTensor {
	return yoloTensor{c: to - from, h: t.h, w: t.w, data: t.data[from*t.plane() : to*t.plane()]}
}

func yoloConcat(work *yoloWorkspace, parts ...yoloTensor) (yoloTensor, error) {
	out := yoloTensor{h: parts[0].h, w: parts[0].w}
	for _, p := range parts {
		if p.h != out.h || p.w != out.w {
			return yoloTensor{}, fmt.Errorf("concatenating %dx%d with %dx%d feature maps", out.w, out.h, p.w, p.h)
		}
		out.c += p.c
	}
	out.data = work.alloc(out.c * out.plane())[:0]
	for _, p := range parts {
		out.data = append(out.data, p.data...)
	}
	return out, nil
}

func yoloAddInPlace(dst, src []float32) {
	for i, v := range src {
		dst[i] += v
	}
}

// yoloConv is one Conv2d with BatchNorm folded in, optionally followed by
// SiLU. Dense weights are [out][in*k*k], matching the im2col row order; a
// depthwise convolution (one filter per channel, in == out) stores
// [out][k*k].
type yoloConv struct {
	w                  []float32
	b                  []float32
	in, out, k, stride int
	depthwise, act     bool
	scratch            *sync.Pool // shared by a loaded model's convolutions
}

type yoloConvScratch struct{ cols []float32 }

func (cv *yoloConv) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	if x.c != cv.in {
		return yoloTensor{}, fmt.Errorf("convolution expects %d input channels, got %d", cv.in, x.c)
	}
	pad := cv.k / 2
	oh := (x.h+2*pad-cv.k)/cv.stride + 1
	ow := (x.w+2*pad-cv.k)/cv.stride + 1
	n := oh * ow
	out := yoloTensor{c: cv.out, h: oh, w: ow, data: work.alloc(cv.out * n)}
	if cv.depthwise {
		yoloDepthwise(x, cv, pad, out)
	} else {
		cols := x.data
		var scratch *yoloConvScratch
		if cv.k != 1 || cv.stride != 1 {
			if cv.scratch == nil {
				cols = yoloIm2col(x, cv.k, cv.stride, pad, oh, ow)
			} else {
				scratch, _ = cv.scratch.Get().(*yoloConvScratch)
				if scratch == nil {
					scratch = &yoloConvScratch{}
				}
				size := cv.in * cv.k * cv.k * n
				if cap(scratch.cols) < size {
					scratch.cols = make([]float32, size)
				} else {
					scratch.cols = scratch.cols[:size]
				}
				cols = scratch.cols
				yoloIm2colInto(cols, x, cv.k, cv.stride, pad, oh, ow)
			}
		}
		yoloGEMM(cv.out, n, cv.in*cv.k*cv.k, cv.w, cols, out.data)
		if scratch != nil {
			// GEMM has finished reading cols; activations never alias it.
			// One pool for the whole model avoids retaining a matrix per layer.
			cv.scratch.Put(scratch)
		}
	}
	vectorSiLU := cv.act && n >= 64 && len(out.data) >= 1<<15
	parallelChunks(cv.out, func(start, end int) {
		if vectorSiLU && yoloBiasSiLUAccelerate(n, cv.b[start:end], out.data[start*n:end*n]) {
			return
		}
		for o := start; o < end; o++ {
			row, bias := out.data[o*n:(o+1)*n], cv.b[o]
			if cv.act {
				for i, v := range row {
					v += bias
					row[i] = v * numeric.SigmoidF32(v)
				}
			} else {
				for i := range row {
					row[i] += bias
				}
			}
		}
	})
	return out, nil
}

// yoloDepthwise writes a per-channel k×k convolution (without bias) into
// out. It is too little arithmetic per output to benefit from im2col.
func yoloDepthwise(x yoloTensor, cv *yoloConv, pad int, out yoloTensor) {
	k, s := cv.k, cv.stride
	// YOLO uses same-padded, stride-one 3×3 filters for its depthwise
	// layers. The interior rows can skip the per-pixel padding checks.
	interior3 := k == 3 && s == 1 && pad == 1 && x.w == out.w && x.w >= 3
	parallelChunks(x.c, func(start, end int) {
		for c := start; c < end; c++ {
			src, dst, w := x.data[c*x.plane():(c+1)*x.plane()], out.data[c*out.plane():(c+1)*out.plane()], cv.w[c*k*k:(c+1)*k*k]
			for oy := range out.h {
				sy := oy*s - pad
				ky0, ky1 := max(0, -sy), min(k, x.h-sy)
				row := dst[oy*out.w : (oy+1)*out.w]
				step := 1
				if interior3 && ky0 == 0 && ky1 == 3 {
					top := src[sy*x.w : (sy+1)*x.w]
					middle := src[(sy+1)*x.w : (sy+2)*x.w]
					bottom := src[(sy+2)*x.w : (sy+3)*x.w]
					yoloDepthwise3x3Interior(row[1:out.w-1], top, middle, bottom, w)
					step = out.w - 1 // Only the two padded pixels are left.
				}
				for ox := 0; ox < out.w; ox += step {
					sx := ox*s - pad
					kx0, kx1 := max(0, -sx), min(k, x.w-sx)
					var sum float32
					for ky := ky0; ky < ky1; ky++ {
						srow := src[(sy+ky)*x.w : (sy+ky+1)*x.w]
						wrow := w[ky*k : (ky+1)*k]
						for kx := kx0; kx < kx1; kx++ {
							sum += srow[sx+kx] * wrow[kx]
						}
					}
					row[ox] = sum
				}
			}
		}
	})
}

// Multiply in kernel row order to match the generic depthwise path exactly.
func yoloDepthwise3x3Interior(dst, top, middle, bottom, w []float32) {
	end := len(dst) + 1
	_, _, _ = top[end], middle[end], bottom[end]
	w00, w01, w02 := w[0], w[1], w[2]
	w10, w11, w12 := w[3], w[4], w[5]
	w20, w21, w22 := w[6], w[7], w[8]
	for i := range dst {
		var sum float32
		sum += top[i] * w00
		sum += top[i+1] * w01
		sum += top[i+2] * w02
		sum += middle[i] * w10
		sum += middle[i+1] * w11
		sum += middle[i+2] * w12
		sum += bottom[i] * w20
		sum += bottom[i+1] * w21
		sum += bottom[i+2] * w22
		dst[i] = sum
	}
}

// yoloIm2col lays out every k×k receptive field as one column of a
// [in*k*k][oh*ow] matrix, zero-padded at the borders, so the convolution
// becomes a single weights × columns product.
func yoloIm2col(x yoloTensor, k, stride, pad, oh, ow int) []float32 {
	cols := make([]float32, x.c*k*k*oh*ow)
	yoloFillIm2col(cols, x, k, stride, pad, oh, ow, false)
	return cols
}

// yoloIm2colInto overwrites cols, including every padded value. This also
// permits a forward pass to reuse a previous layer's transient matrix.
func yoloIm2colInto(cols []float32, x yoloTensor, k, stride, pad, oh, ow int) {
	yoloFillIm2col(cols, x, k, stride, pad, oh, ow, true)
}

func yoloFillIm2col(cols []float32, x yoloTensor, k, stride, pad, oh, ow int, reuse bool) {
	n := oh * ow
	same3 := k == 3 && stride == 1 && pad == 1 && oh == x.h && ow == x.w && n > 0
	if reuse && !same3 {
		// The general path writes only valid positions.
		clear(cols)
	}
	parallelChunks(x.c, func(start, end int) {
		for c := start; c < end; c++ {
			src := x.data[c*x.plane() : (c+1)*x.plane()]
			for ky := range k {
				oy0 := min(oh, max(0, (pad-ky+stride-1)/stride))
				oy1 := max(oy0, min(oh, (x.h+pad-ky+stride-1)/stride))
				for kx := range k {
					dst := cols[((c*k+ky)*k+kx)*n:][:n]
					if same3 {
						shift := kx - 1
						offset := (ky-1)*ow + shift
						to, from := min(n, max(0, -offset)), min(n, max(0, offset))
						count := copy(dst[to:], src[from:])
						clear(dst[:to])
						clear(dst[to+count:])
						// A flat shifted copy crosses row boundaries.
						// Restore the padding before the GEMM reads it.
						if shift != 0 {
							edge := 0
							if shift > 0 {
								edge = ow - 1
							}
							for i := edge; i < n; i += ow {
								dst[i] = 0
							}
						}
						continue
					}
					// Each kernel offset has one contiguous interval of valid
					// source columns. Resolve its padding once, not per pixel.
					ox0 := min(ow, max(0, (pad-kx+stride-1)/stride))
					ox1 := max(ox0, min(ow, (x.w+pad-kx+stride-1)/stride))
					if ox0 == ox1 {
						continue
					}
					for oy := oy0; oy < oy1; oy++ {
						iy := oy*stride - pad + ky
						row := dst[oy*ow : (oy+1)*ow]
						srow := src[iy*x.w : (iy+1)*x.w]
						ix := ox0*stride - pad + kx
						if stride == 1 {
							copy(row[ox0:ox1], srow[ix:ix+ox1-ox0])
							continue
						}
						for ox := ox0; ox < ox1; ox++ {
							row[ox] = srow[ix]
							ix += stride
						}
					}
				}
			}
		}
	})
}

// yoloGEMMPortable is the pure-Go c = a·b used when Accelerate is not
// available. It walks b in column tiles that stay cache-resident and
// updates four output rows together per pass over each tile row.
func yoloGEMMPortable(m, n, k int, a, b, c []float32) {
	const tile = 512
	clear(c[:m*n])
	tiles := (n + tile - 1) / tile
	parallelChunks(tiles, func(start, end int) {
		for t := start; t < end; t++ {
			j0 := t * tile
			w := min(n, j0+tile) - j0
			i := 0
			for ; i+4 <= m; i += 4 {
				c0, c1, c2, c3 := c[i*n+j0:i*n+j0+w], c[(i+1)*n+j0:(i+1)*n+j0+w], c[(i+2)*n+j0:(i+2)*n+j0+w], c[(i+3)*n+j0:(i+3)*n+j0+w]
				a0, a1, a2, a3 := a[i*k:], a[(i+1)*k:], a[(i+2)*k:], a[(i+3)*k:]
				for p := range k {
					row := b[p*n+j0 : p*n+j0+w]
					v0, v1, v2, v3 := a0[p], a1[p], a2[p], a3[p]
					for j, x := range row {
						c0[j] += v0 * x
						c1[j] += v1 * x
						c2[j] += v2 * x
						c3[j] += v3 * x
					}
				}
			}
			for ; i < m; i++ {
				row := c[i*n+j0 : i*n+j0+w]
				for p := range k {
					yoloAxpy(row, a[i*k+p], b[p*n+j0:p*n+j0+w])
				}
			}
		}
	})
}

// yoloBlock is one entry of a C2f/C3k2 or C3k inner module list.
type yoloBlock interface {
	forward(yoloTensor, *yoloWorkspace) (yoloTensor, error)
}

// yoloChain runs convolutions back to back.
type yoloChain []yoloConv

func (ch yoloChain) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	var err error
	for i := range ch {
		if x, err = ch[i].forward(x, work); err != nil {
			return x, err
		}
	}
	return x, nil
}

type yoloBottleneck struct {
	cv1, cv2 yoloConv
	residual bool
}

func (b *yoloBottleneck) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	y, err := yoloChain{b.cv1, b.cv2}.forward(x, work)
	if err == nil && b.residual {
		yoloAddInPlace(y.data, x.data)
	}
	return y, err
}

// yoloC3k is YOLO11's C3k: two parallel 1x1 projections, one through a
// bottleneck stack, concatenated and fused by cv3.
type yoloC3k struct {
	cv1, cv2, cv3 yoloConv
	m             []yoloBottleneck
}

func (c *yoloC3k) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	a, err := c.cv1.forward(x, work)
	for i := 0; err == nil && i < len(c.m); i++ {
		a, err = c.m[i].forward(a, work)
	}
	if err != nil {
		return a, err
	}
	b, err := c.cv2.forward(x, work)
	if err != nil {
		return b, err
	}
	cat, err := yoloConcat(work, a, b)
	if err != nil {
		return cat, err
	}
	return c.cv3.forward(cat, work)
}

// yoloC2f is YOLOv8's C2f and, with C3k or bottleneck inner blocks, YOLO11's
// C3k2 (which subclasses C2f and changes only what m holds).
type yoloC2f struct {
	cv1, cv2 yoloConv
	m        []yoloBlock
}

func (c *yoloC2f) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	y, err := c.cv1.forward(x, work)
	if err != nil {
		return y, err
	}
	half := y.c / 2
	parts := []yoloTensor{y.channels(0, half), y.channels(half, y.c)}
	for _, m := range c.m {
		next, err := m.forward(parts[len(parts)-1], work)
		if err != nil {
			return next, err
		}
		parts = append(parts, next)
	}
	cat, err := yoloConcat(work, parts...)
	if err != nil {
		return cat, err
	}
	return c.cv2.forward(cat, work)
}

type yoloSPPF struct {
	cv1, cv2 yoloConv
	k        int
}

func (s *yoloSPPF) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	y, err := s.cv1.forward(x, work)
	if err != nil {
		return y, err
	}
	p1 := yoloMaxPool(y, s.k, work)
	p2 := yoloMaxPool(p1, s.k, work)
	p3 := yoloMaxPool(p2, s.k, work)
	cat, err := yoloConcat(work, y, p1, p2, p3)
	if err != nil {
		return cat, err
	}
	return s.cv2.forward(cat, work)
}

// yoloMaxPool is a stride-1, "same"-padded k×k max pool. Max is separable,
// so it runs as a horizontal then a vertical 1-D pass per channel.
func yoloMaxPool(x yoloTensor, k int, work *yoloWorkspace) yoloTensor {
	out := yoloTensor{c: x.c, h: x.h, w: x.w, data: work.alloc(len(x.data))}
	r := k / 2
	parallelChunks(x.c, func(start, end int) {
		tmp := make([]float32, x.plane())
		for c := start; c < end; c++ {
			src, dst := x.data[c*x.plane():(c+1)*x.plane()], out.data[c*x.plane():(c+1)*x.plane()]
			for y := range x.h {
				row := src[y*x.w : (y+1)*x.w]
				for xx := range x.w {
					m := row[xx]
					for j := max(0, xx-r); j <= min(x.w-1, xx+r); j++ {
						m = max(m, row[j])
					}
					tmp[y*x.w+xx] = m
				}
			}
			for y := range x.h {
				for xx := range x.w {
					m := tmp[y*x.w+xx]
					for j := max(0, y-r); j <= min(x.h-1, y+r); j++ {
						m = max(m, tmp[j*x.w+xx])
					}
					dst[y*x.w+xx] = m
				}
			}
		}
	})
	return out
}

func yoloUpsample2x(x yoloTensor, work *yoloWorkspace) yoloTensor {
	out := yoloTensor{c: x.c, h: 2 * x.h, w: 2 * x.w}
	out.data = work.alloc(out.c * out.plane())
	parallelChunks(x.c, func(start, end int) {
		for c := start; c < end; c++ {
			src, dst := x.data[c*x.plane():], out.data[c*out.plane():]
			for y := range x.h {
				srow, drow := src[y*x.w:(y+1)*x.w], dst[2*y*out.w:(2*y+1)*out.w]
				for xx, v := range srow {
					drow[2*xx], drow[2*xx+1] = v, v
				}
				copy(dst[(2*y+1)*out.w:(2*y+2)*out.w], drow)
			}
		}
	})
	return out
}

// yoloAttention is the spatial multi-head self-attention inside YOLO11's
// PSABlock. qkv packs, per head, keyDim query channels, keyDim key channels
// and headDim value channels; pe is a depthwise 3x3 positional term added
// to the attended values before proj.
type yoloAttention struct {
	qkv, proj, pe          yoloConv
	heads, keyDim, headDim int
}

func (a *yoloAttention) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	qkv, err := a.qkv.forward(x, work)
	if err != nil {
		return qkv, err
	}
	n := x.plane()
	per := 2*a.keyDim + a.headDim
	scale := float32(1 / math.Sqrt(float64(a.keyDim)))
	values := yoloTensor{c: a.heads * a.headDim, h: x.h, w: x.w, data: work.alloc(a.heads * a.headDim * n)}
	attended := yoloTensor{c: values.c, h: x.h, w: x.w, data: work.alloc(len(values.data))}
	for h := range a.heads {
		copy(values.data[h*a.headDim*n:(h+1)*a.headDim*n], qkv.data[(h*per+2*a.keyDim)*n:(h+1)*per*n])
	}
	if !a.attendAccelerate(qkv.data, values.data, attended.data, n, scale) {
		a.attendGo(qkv.data, values.data, attended.data, n, scale)
	}
	pe, err := a.pe.forward(values, work)
	if err != nil {
		return pe, err
	}
	yoloAddInPlace(attended.data, pe.data)
	return a.proj.forward(attended, work)
}

func (a *yoloAttention) attendGo(qkv, values, attended []float32, n int, scale float32) {
	per := 2*a.keyDim + a.headDim
	// One (head, query) row per work item: scores over all n keys, softmax,
	// then the value-weighted sum. At YOLO11's P5 resolution n is 400 for a
	// 640 input, so the n×n score matrix never needs to exist in full.
	parallelChunks(a.heads*n, func(start, end int) {
		scores := make([]float32, n)
		for item := start; item < end; item++ {
			h, i := item/n, item%n
			q := qkv[h*per*n:]
			k := qkv[(h*per+a.keyDim)*n:]
			v := values[h*a.headDim*n:]
			largest := yoloAttentionScores(scores, q, k, a.keyDim, n, i, scale)
			var sum float32
			for j, s := range scores {
				scores[j] = numeric.ExpF32(s - largest)
				sum += scores[j]
			}
			inv := 1 / sum
			out := attended[h*a.headDim*n:]
			for d := range a.headDim {
				row := v[d*n : (d+1)*n]
				var acc float32
				for j, p := range scores {
					acc += row[j] * p
				}
				out[d*n+i] = acc * inv
			}
		}
	})
}

// Accumulate each query's scores along contiguous key rows. Every score
// retains the original channel order, while each pass reads the keys once.
func yoloAttentionScores(scores, q, k []float32, keyDim, n, query int, scale float32) float32 {
	clear(scores)
	for d := range keyDim {
		yoloAxpy(scores, q[d*n+query], k[d*n:(d+1)*n])
	}
	largest := float32(math.Inf(-1))
	for j, s := range scores {
		s *= scale
		scores[j] = s
		largest = max(largest, s)
	}
	return largest
}

type yoloPSABlock struct {
	attn yoloAttention
	ffn  yoloChain
}

func (b *yoloPSABlock) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	a, err := b.attn.forward(x, work)
	if err != nil {
		return a, err
	}
	yoloAddInPlace(a.data, x.data)
	f, err := b.ffn.forward(a, work)
	if err != nil {
		return f, err
	}
	yoloAddInPlace(f.data, a.data)
	return f, nil
}

// yoloC2PSA splits cv1's output in half, runs PSA blocks over the second
// half only, and fuses both halves again with cv2.
type yoloC2PSA struct {
	cv1, cv2 yoloConv
	m        []yoloPSABlock
}

func (c *yoloC2PSA) forward(x yoloTensor, work *yoloWorkspace) (yoloTensor, error) {
	y, err := c.cv1.forward(x, work)
	if err != nil {
		return y, err
	}
	half := y.c / 2
	b := y.channels(half, y.c)
	for i := range c.m {
		if b, err = c.m[i].forward(b, work); err != nil {
			return b, err
		}
	}
	cat, err := yoloConcat(work, y.channels(0, half), b)
	if err != nil {
		return cat, err
	}
	return c.cv2.forward(cat, work)
}
