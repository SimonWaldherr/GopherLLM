//go:build darwin && cgo

package engine

import (
	"context"
	"sync"

	"github.com/SimonWaldherr/GopherLLM/internal/voxtralblas"
)

type blasScratchPool struct{ input, output, scores []float32 }

var blasScratchBuf = sync.Pool{New: func() any { return &blasScratchPool{} }}

// Channel-major pointwise convolutions already have the layout W * X.
// Accelerate can consume it directly without an im2col or transpose buffer.
func blasGemmNN(m, n, k int, a, b, out []float32) bool {
	if m <= 0 || n <= 0 || k <= 0 || m > len(a)/k || k > len(b)/n || m > len(out)/n || batchSlicesOverlap(out, a) || batchSlicesOverlap(out, b) {
		return false
	}
	voxtralblas.GemmNN(m, n, k, a, b, out)
	return true
}

// Small audio batches benefit from Accelerate's matrix-matrix kernel. Expand
// the encoder once, rather than dequantizing every matrix for every chunk.
func prepareVoxtralStreamWeights(ctx context.Context, w *VoxtralRealtimeWeights) error {
	for i := range w.Encoder.Layers {
		l := &w.Encoder.Layers[i]
		for _, m := range []*Weight{&l.Q, &l.K, &l.V, &l.Out, &l.FFNGate, &l.FFNUp, &l.FFNDown} {
			if err := ctx.Err(); err != nil {
				return err
			}
			if m.F32 != nil || m.Rows <= 0 || m.Cols <= 0 {
				continue
			}
			data := make([]float32, m.Rows*m.Cols)
			task := voxtralWeightExpansion{ctx: ctx, weight: *m, output: data}
			parallelRowsBatchedTask(m.Rows, &task)
			if err := ctx.Err(); err != nil {
				return err
			}
			m.F32 = data
		}
	}
	return nil
}

type voxtralWeightExpansion struct {
	ctx    context.Context
	weight Weight
	output []float32
}

func (t *voxtralWeightExpansion) runRows(start, end int) {
	cols := t.weight.Cols
	for r := start; r < end; r++ {
		if t.ctx.Err() != nil {
			return
		}
		// Workers write disjoint rows directly into the final matrix.
		row := t.output[r*cols : (r+1)*cols : (r+1)*cols]
		t.weight.RowInto(r, cols, &row)
	}
}

func blasMatvecBatch(w Weight, xs, outs [][]float32) {
	blasMatvecBatchWorkers(w, xs, outs, 1)
}

func blasMatvecBatchWorkers(w Weight, xs, outs [][]float32, workers int) {
	if len(xs) == 0 {
		return
	}
	cols := len(xs[0])
	rows := 0
	if cols > 0 {
		rows = len(w.F32) / cols
	}
	if rows == 0 || len(xs) < 2 {
		matvecBatch(w, xs, outs)
		return
	}
	b := blasScratchBuf.Get().(*blasScratchPool)
	defer blasScratchBuf.Put(b)
	input, directInput := contiguousBatchRows(xs, cols)
	output, directOutput := contiguousBatchRows(outs, rows)
	directOutput = directOutput && len(outs) == len(xs) && !batchSlicesOverlap(output, w.F32)
	if !directInput || directOutput && batchSlicesOverlap(input, output) {
		ensureLenNoClear(&b.input, len(xs)*cols)
		input = b.input
		for i, x := range xs {
			copy(input[i*cols:], x)
		}
	}
	if !directOutput {
		ensureLenNoClear(&b.output, len(xs)*rows)
		output = b.output
	}
	if workers > 1 && rows >= 1024 && cols >= 1024 {
		voxtralblas.Project(len(xs), rows, cols, workers, w.F32, input, output)
	} else {
		voxtralblas.Mul(len(xs), rows, cols, w.F32, input, output)
	}
	if !directOutput {
		for i := range outs {
			copy(outs[i], output[i*rows:(i+1)*rows])
		}
	}
}

// stride is the per-head element stride within k/v; the caller may keep k/v
// allocated to a larger, stable per-head capacity across calls than the
// current valid position count (past+len(q)) so a persistent streaming
// cache can just write its new rows in, instead of repacking on every call.
func blasAttentionBatch(q [][]float32, k, v []float32, out [][]float32, heads, dim, past, window, stride int, scale float32) bool {
	n, total, width := len(q), past+len(q), heads*dim
	if n == 0 {
		return true
	}
	b := blasScratchBuf.Get().(*blasScratchPool)
	defer blasScratchBuf.Put(b)
	queries, directQueries := contiguousBatchRows(q, width)
	output, directOutput := contiguousBatchRows(out, width)
	directOutput = directOutput && len(out) == n && !batchSlicesOverlap(output, k) && !batchSlicesOverlap(output, v)
	if !directQueries || directOutput && batchSlicesOverlap(queries, output) {
		ensureLenNoClear(&b.input, n*width)
		queries = b.input
		for t := range q {
			copy(queries[t*width:], q[t])
		}
	}
	if !directOutput {
		ensureLenNoClear(&b.output, n*width)
		output = b.output
	}
	// Offline batches need only the causal keys for each query tile. Keep
	// short live pushes in one GEMM and retain the original per-head stride.
	rows := min(n, 128)
	maxKeys := total
	if window > 0 && n > rows {
		maxKeys = min(total, window+rows-1)
	}
	workers := voxtralblas.AttentionWorkers(rows, maxKeys, heads, numThreads())
	const scoreElements = 1 << 20 // Four MiB shared by all attention workers.
	rows = max(1, min(rows, scoreElements/maxKeys/workers))
	tiledWindow := window > 0 && rows < n
	if tiledWindow {
		maxKeys = min(total, window+rows-1)
	}
	ensureLenNoClear(&b.scores, workers*rows*maxKeys)
	for first := 0; first < n; first += rows {
		count := min(rows, n-first)
		queryPos := past + first
		keyStart := 0
		if tiledWindow {
			keyStart = max(0, queryPos-window+1)
		}
		keys := queryPos + count - keyStart
		voxtralblas.AttentionWithWorkers(count, keys, heads, dim, queryPos-keyStart, window, stride, scale,
			queries[first*width:], k[keyStart*dim:], v[keyStart*dim:], b.scores[:workers*count*keys], output[first*width:], workers)
	}
	if !directOutput {
		for t := range out {
			copy(out[t], output[t*width:(t+1)*width])
		}
	}
	return true
}
