//go:build amd64

package engine

import (
	"os"
	"sync"
)

const (
	q8_0DotAVX2 = iota
	q8_0DotAVXVNNI
	q8_0DotAVX512VNNI
)

var q8_0BatchDotMode = q8_0SelectBatchDotMode()

func q8_0SelectBatchDotMode() int {
	// The VNNI variants share the AVX2 tile and its scale conversions.
	// Keep them opt-in until they have native hardware measurements.
	if os.Getenv("GOPHERLLM_Q8_VNNI") != "1" || !hasAVX2 || !hasF16C {
		return q8_0DotAVX2
	}
	maxSubleaf, ebx, ecx, _ := cpuid(7, 0)
	if maxSubleaf >= 1 {
		eax, _, _, _ := cpuid(7, 1)
		if eax&(1<<4) != 0 { // AVX-VNNI uses the existing YMM state.
			return q8_0DotAVXVNNI
		}
	}
	const avx512FAndVL = 1<<16 | 1<<31
	const avx512State = 0xe6 // XMM, YMM, opmask and the extended ZMM state.
	if ebx&avx512FAndVL == avx512FAndVL && ecx&(1<<11) != 0 && xgetbv()&avx512State == avx512State {
		return q8_0DotAVX512VNNI
	}
	return q8_0DotAVX2
}

// q8_0DotQ8KPair reads consecutive activation and scale rows. Both inputs
// consume the same weight row and retain the single-dot reduction order.
//
//go:noescape
func q8_0DotQ8KPair(row *byte, q8 *int8, scales *float32, blocks, mode int, out *float32)

func matvecBatchQ8Pair(a, b Weight, xs, aOut, bOut [][]float32) bool {
	return len(xs) >= 2 && matvecBatchQ8_0([3]Weight{a, b}, xs, [3][][]float32{aOut, bOut}, 2)
}

func matvecBatchQ8Triple(a, b, c Weight, xs, aOut, bOut, cOut [][]float32) bool {
	return len(xs) >= 2 && matvecBatchQ8_0([3]Weight{a, b, c}, xs, [3][][]float32{aOut, bOut, cOut}, 3)
}

type batchQ8_0TaskAMD64 struct {
	weights               [3]Weight
	outs                  [3][][]float32
	offsets               [4]int
	q8                    []int8
	scales                []float32
	count, cols, rowBytes int
	blocks                int
	simd                  bool
}

var batchQ8_0PoolAMD64 = sync.Pool{New: func() any { return new(batchQ8_0TaskAMD64) }}

func matvecBatchQ8_0(weights [3]Weight, xs [][]float32, outs [3][][]float32, count int) bool {
	p := len(xs)
	if p == 0 {
		return false
	}
	cols := len(xs[0])
	if cols <= 0 || cols%256 != 0 || p > int(^uint(0)>>1)/cols {
		return false
	}
	blocks := cols / 256
	if blocks > int(^uint(0)>>1)/272 {
		return false
	}
	rowBytes := blocks * 272
	var offsets [4]int
	for i := range count {
		w := weights[i]
		if w.Type != GGMLTypeQ8_0 || w.Rows <= 0 || w.Cols != cols || w.Rows > len(w.Raw)/rowBytes || len(outs[i]) != p {
			return false
		}
		for _, out := range outs[i] {
			if len(out) < w.Rows {
				return false
			}
		}
		offsets[i+1] = offsets[i] + w.Rows
	}
	for _, row := range xs {
		if len(row) < cols {
			return false
		}
	}

	task := batchQ8_0PoolAMD64.Get().(*batchQ8_0TaskAMD64)
	task.weights, task.outs, task.offsets = weights, outs, offsets
	task.count, task.cols, task.rowBytes, task.blocks = count, cols, rowBytes, blocks
	task.simd = hasAVX2 && hasF16C
	ensureLenNoClear(&task.q8, p*cols)
	ensureLenNoClear(&task.scales, p*blocks)
	for t, row := range xs {
		if task.simd {
			q8kQuantize(&row[0], &task.q8[t*cols], &task.scales[t*blocks], blocks)
		} else {
			q8kQuantizePortable(row, task.q8[t*cols:], task.scales[t*blocks:], blocks)
		}
	}
	parallelRowsBatchedTask(offsets[count], task)
	// Retain the activation buffers for the next projection, never the model.
	task.weights, task.outs = [3]Weight{}, [3][][]float32{}
	batchQ8_0PoolAMD64.Put(task)
	return true
}

func (t *batchQ8_0TaskAMD64) runRows(start, end int) {
	const rowTile = 16
	for i := range t.count {
		raw, out := t.weights[i].Raw, t.outs[i]
		first := max(start, t.offsets[i]) - t.offsets[i]
		last := min(end, t.offsets[i+1]) - t.offsets[i]
		for first < last {
			tileEnd := min(first+rowTile, last)
			token := 0
			if t.simd {
				for ; token+1 < len(out); token += 2 {
					q8, scales := &t.q8[token*t.cols], &t.scales[token*t.blocks]
					a, b := out[token], out[token+1]
					for row := first; row < tileEnd; row++ {
						var pair [2]float32
						q8_0DotQ8KPair(&raw[row*t.rowBytes], q8, scales, t.blocks, q8_0BatchDotMode, &pair[0])
						a[row], b[row] = pair[0], pair[1]
					}
				}
			}
			for ; token < len(out); token++ {
				x, scales, y := t.q8[token*t.cols:], t.scales[token*t.blocks:], out[token]
				if t.simd {
					for row := first; row < tileEnd; row++ {
						y[row] = q8_0DotQ8KRow(&raw[row*t.rowBytes], &x[0], &scales[0], t.blocks)
					}
				} else {
					for row := first; row < tileEnd; row++ {
						y[row] = q8_0DotQ8KRowPortable(raw[row*t.rowBytes:], x, scales, t.blocks)
					}
				}
			}
			first = tileEnd
		}
	}
}
