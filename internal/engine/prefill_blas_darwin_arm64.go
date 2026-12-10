//go:build darwin && arm64 && cgo

package engine

import (
	"encoding/binary"
	"sync"
	"unsafe"

	"github.com/SimonWaldherr/GopherLLM/internal/voxtralblas"
)

// Bound temporary weight expansion independently of model size. This path is
// also built on iOS: a full F32 copy of a quantized matrix would be too large
// for a phone, while a reusable row tile fits in at most four MiB.
const prefillBLASTileElements = 1 << 20
const prefillBLASMatrixMinTokens = 32
const pixtralF16BLASMinPatches = 32
const hasApplePrefillBLAS = true

type prefillBLASScratch struct {
	input, weights, output []float32
	dequant                prefillBLASDequantTask
}

var prefillBLASPool = sync.Pool{New: func() any { return new(prefillBLASScratch) }}

func prefillBLASRowTiles(rows, cols, tokens int, expandWeights bool) (compute, scatter int) {
	scatter = min(128, prefillBLASTileElements/cols, prefillBLASInputElements/tokens, rows)
	compute = scatter
	if expandWeights {
		// Fill the existing four-MiB weight budget before waking the worker
		// pool again. Scatter order remains unchanged for overlapping views.
		compute = min(256, prefillBLASTileElements/cols, prefillBLASInputElements/tokens, rows)
		if compute < rows {
			compute -= compute % scatter
		}
	} else if !expandWeights && tokens >= prefillBLASMatrixMinTokens {
		// F32 weights already exist: only temporary output memory is bounded.
		compute = min(rows, prefillBLASInputElements/tokens)
		if compute < rows {
			compute -= compute % scatter
		}
	}
	return
}

type prefillBLASDequantTask struct {
	raw                     []byte
	dequant                 func([]byte, int, []float32)
	weights                 []float32
	cols, rowBytes, rowBase int
}

func (t *prefillBLASDequantTask) runRows(start, end int) {
	for row := start; row < end; row++ {
		offset := (t.rowBase + row) * t.rowBytes
		t.dequant(t.raw[offset:offset+t.rowBytes], t.cols, t.weights[row*t.cols:(row+1)*t.cols])
	}
}

// matvecBatchBLAS uses Accelerate's matrix kernel for F32 projections and the
// explicitly selected dequantize-once float path. Q8 activation arithmetic
// keeps its existing kernels and exact fused-projection contract. Small
// batches retain NEON to avoid packing and cgo overhead.
func matvecBatchBLAS(w Weight, xs, outs [][]float32, useQ8 bool) bool {
	return matvecBatchBLASWithSlabs(w, xs, outs, useQ8, nil, nil)
}

func matvecBatchBLASWithSlabs(w Weight, xs, outs [][]float32, useQ8 bool, inputSlab, outputSlab []float32) bool {
	return matvecBatchBLASMinPacked(w, xs, outs, useQ8, inputSlab, outputSlab, prefillBLASPackedMinTokens)
}

func matvecBatchBLASMinPacked(w Weight, xs, outs [][]float32, useQ8 bool, inputSlab, outputSlab []float32, packedMinTokens int) bool {
	return matvecBatchBLASProjection(w, xs, outs, useQ8, inputSlab, outputSlab, packedMinTokens, nil)
}

func matvecBatchPixtralF16(w Weight, xs, outs [][]float32, inputSlab, outputSlab []float32) bool {
	if w.Type != GGMLTypeF16 || w.hadamard != nil || w.LittleBit != nil || !rawScalarWeight(w) {
		return false
	}
	return matvecBatchBLASProjection(w, xs, outs, false, inputSlab, outputSlab, pixtralF16BLASMinPatches, dequantPrefillF16Row)
}

func dequantPrefillF16Row(src []byte, cols int, dst []float32) {
	n := cols &^ 7
	if n > 0 {
		dequantPrefillF16NEON(unsafe.SliceData(src), unsafe.SliceData(dst), n)
	}
	for i := n; i < cols; i++ {
		dst[i] = F16ToF32(binary.LittleEndian.Uint16(src[2*i:]))
	}
}

//go:noescape
func dequantPrefillF16NEON(src *byte, dst *float32, cols int)

func matvecBatchBLASProjection(w Weight, xs, outs [][]float32, useQ8 bool, inputSlab, outputSlab []float32,
	packedMinTokens int, dequant func([]byte, int, []float32)) bool {
	p := len(xs)
	if p < 16 || p > 1<<31-1 || len(outs) != p {
		return false
	}
	cols, rows := len(xs[0]), w.Rows
	if cols < 64 || cols > prefillBLASTileElements {
		return false
	}
	// Pixtral's explicit FP16 path can use caller-owned input/output matrices
	// directly even when copying them would exceed the prefill scratch budget.
	directPacked := dequant != nil
	if !directPacked && p > prefillBLASInputElements/cols {
		return false
	}
	rowBytes := 0
	if w.F32 != nil {
		if len(w.F32)%cols != 0 {
			return false
		}
		rows = len(w.F32) / cols
	} else {
		// The batch needs enough rows to amortize weight expansion and dispatch.
		if useQ8 || p < packedMinTokens || rows <= 0 || w.Cols != cols {
			return false
		}
		if dequant == nil {
			dequant = dequantRowInto(w, cols)
		}
		if dequant == nil {
			return false
		}
		var ok bool
		rowBytes, ok = w.Type.DataSize(cols)
		if !ok || rowBytes <= 0 || rows > len(w.Raw)/rowBytes {
			return false
		}
	}
	if rows < 32 || rows > 1<<31-1 || rows < (1<<18)/(p*cols) {
		return false
	}
	for i := range xs {
		if len(xs[i]) != cols || len(outs[i]) < rows || batchSlicesOverlap(outs[i], w.F32) {
			return false
		}
	}

	// Let Accelerate choose processor-specific matrix blocking on M4/SME as
	// well as earlier Apple silicon. Contiguous F32 batches need just one GEMM
	// and, when disjoint, no activation copies or additional output scratch.
	var input, output []float32
	var direct bool
	if directPacked || dequant == nil && p >= prefillBLASMatrixMinTokens {
		var directInput, directOutput bool
		input, directInput = batchRowsInSlab(xs, cols, inputSlab)
		if !directInput {
			input, directInput = contiguousBatchRows(xs, cols)
		}
		output, directOutput = batchRowsInSlab(outs, rows, outputSlab)
		if !directOutput {
			output, directOutput = contiguousBatchRows(outs, rows)
		}
		direct = directInput && directOutput && !batchSlicesOverlap(input, output)
		if direct && dequant == nil {
			voxtralblas.Mul(p, rows, cols, w.F32, input, output)
			return true
		}
	}
	if !direct && p > prefillBLASInputElements/cols {
		return false
	}
	b := prefillBLASPool.Get().(*prefillBLASScratch)
	defer prefillBLASPool.Put(b)
	var tileRows, copyRows int
	if direct {
		// Fill the whole weight tile when there is no intermediate output to
		// scatter. Narrow matrices need fewer worker and GEMM dispatches.
		tileRows = min(prefillBLASTileElements/cols, rows)
	} else {
		// Snapshot inputs before writing any tile's outputs, including when
		// input/output views overlap or are independently allocated.
		ensureLenNoClear(&b.input, p*cols)
		for i, x := range xs {
			copy(b.input[i*cols:(i+1)*cols], x)
		}
		input = b.input
		tileRows, copyRows = prefillBLASRowTiles(rows, cols, p, dequant != nil)
		ensureLenNoClear(&b.output, p*tileRows)
	}
	if dequant != nil {
		ensureLenNoClear(&b.weights, tileRows*cols)
		b.dequant = prefillBLASDequantTask{raw: w.Raw, dequant: dequant, weights: b.weights, cols: cols, rowBytes: rowBytes}
		defer func() { b.dequant = prefillBLASDequantTask{} }()
	}
	for start := 0; start < rows; start += tileRows {
		n := min(tileRows, rows-start)
		weights := w.F32
		if dequant != nil {
			b.dequant.rowBase = start
			parallelRowsBatchedTask(n, &b.dequant)
			weights = b.weights[:n*cols]
		} else {
			weights = weights[start*cols : (start+n)*cols]
		}
		if direct {
			voxtralblas.MulWithOutputStride(p, n, cols, rows, weights, input, output[start:])
			continue
		}
		voxtralblas.Mul(p, n, cols, weights, input, b.output[:p*n])
		// Retain the old tile-major scatter order, including when caller-owned
		// output views overlap one another. Inputs were already snapshotted.
		for offset := 0; offset < n; offset += copyRows {
			end := min(offset+copyRows, n)
			for token := range outs {
				copy(outs[token][start+offset:start+end], b.output[token*n+offset:token*n+end])
			}
		}
	}
	return true
}
