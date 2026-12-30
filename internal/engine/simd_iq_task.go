package engine

import "sync"

// The fusion callers check the shared IQ type and activation width. Decline
// unsupported layouts before resizing any destination.
func matvecIQGroupInto(weights []Weight, x []float32, outputs []*[]float32) bool {
	if len(x) == 0 || len(x)%iqBlockSize != 0 {
		return false
	}
	rowBytes, _ := weights[0].Type.DataSize(len(x))
	for _, w := range weights {
		if w.Rows <= 0 || w.Rows > len(w.Raw)/rowBytes || w.Metal != nil || w.GPU != nil || w.Prepared != nil {
			return false
		}
	}
	dispatchIQRows(weights, x, outputs)
	return true
}

// A single projection, gate/up or Q/K/V shares one worker dispatch. Keep
// each projection's packed dot kernel and its floating-point order intact.
type iqRowsTask struct {
	x      []float32
	typ    GGMLType
	cols   int
	n      int
	planes [3]struct {
		raw []byte
		out []float32
	}
}

func (t *iqRowsTask) runRows(start, end int) {
	base := 0
	for _, p := range t.planes[:t.n] {
		next := base + len(p.out)
		if lo, hi := clippedRange(start, end, base, next); lo < hi {
			w := Weight{Raw: p.raw, Type: t.typ, Cols: t.cols, Rows: len(p.out)}
			dotIQRows(w, t.x, lo-base, hi-base, p.out)
		}
		base = next
	}
}

var iqRowsTaskPool = sync.Pool{New: func() any { return new(iqRowsTask) }}

func dispatchIQRows(weights []Weight, x []float32, outputs []*[]float32) {
	task := iqRowsTaskPool.Get().(*iqRowsTask)
	task.x, task.typ, task.cols, task.n = x, weights[0].Type, weights[0].Cols, len(weights)
	total := 0
	for i, w := range weights {
		ensureLenNoClear(outputs[i], w.Rows)
		task.planes[i].raw, task.planes[i].out = w.Raw, *outputs[i]
		total += w.Rows
	}
	parallelRowsTask(total, task)
	*task = iqRowsTask{} // Release model mappings and activations.
	iqRowsTaskPool.Put(task)
}
