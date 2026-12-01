package engine

// batchRowsInSlab verifies row provenance against an explicitly supplied Go
// slice. Unlike inferring a slab from row capacity, this also accepts clipped
// views without widening their bounds or spanning separate allocations.
func batchRowsInSlab(rows [][]float32, width int, slab []float32) ([]float32, bool) {
	if len(rows) == 0 || width <= 0 || len(rows) > len(slab)/width {
		return nil, false
	}
	flat := slab[:len(rows)*width]
	for i, row := range rows {
		if len(row) != width || &row[0] != &flat[i*width] {
			return nil, false
		}
	}
	return flat, true
}

// The batch workspace owns the complete input/output slabs. Pass them through
// separately so BLAS can skip packing even though every public row view keeps
// its capacity clipped to one token. Unsupported backends retain normal dispatch.
func matvecBatchSlabs(w Weight, xs, outs [][]float32, input, output []float32) {
	matvecBatchWithQ8AndSlabs(w, xs, outs, useQ8Activations.Load(), input, output)
}

func matvecBatch2Slabs(a, b Weight, xs, aOut, bOut [][]float32, input, aFlat, bFlat []float32) {
	if a.hadamard != nil && a.hadamard == b.hadamard {
		scratch := a.hadamard.rotateBatch(xs)
		defer hadamardBatchPool.Put(scratch)
		a.hadamard, b.hadamard = nil, nil
		xs, input = scratch.rows, scratch.flat
	} else if matvecBatchQ8Fused2(a, b, xs, aOut, bOut) {
		return
	}
	if a.Metal != nil && tryMatvecMetalPackedBatchGroup([]Weight{a, b}, xs, [][][]float32{aOut, bOut}, input, [][]float32{aFlat, bFlat}) {
		return
	}
	matvecBatchSlabs(a, xs, aOut, input, aFlat)
	matvecBatchSlabs(b, xs, bOut, input, bFlat)
}

func matvecBatch3Slabs(a, b, c Weight, xs, aOut, bOut, cOut [][]float32, input, aFlat, bFlat, cFlat []float32) {
	if a.hadamard != nil && a.hadamard == b.hadamard && a.hadamard == c.hadamard {
		scratch := a.hadamard.rotateBatch(xs)
		defer hadamardBatchPool.Put(scratch)
		a.hadamard, b.hadamard, c.hadamard = nil, nil, nil
		xs, input = scratch.rows, scratch.flat
	} else if matvecBatchQ8Fused3(a, b, c, xs, aOut, bOut, cOut) {
		return
	}
	if a.Metal != nil && tryMatvecMetalPackedBatchGroup([]Weight{a, b, c}, xs, [][][]float32{aOut, bOut, cOut}, input, [][]float32{aFlat, bFlat, cFlat}) {
		return
	}
	matvecBatchSlabs(a, xs, aOut, input, aFlat)
	matvecBatchSlabs(b, xs, bOut, input, bFlat)
	matvecBatchSlabs(c, xs, cOut, input, cFlat)
}

// Every projection shares one explicit input slab. If a matrix or row view
// cannot use it, let the individual batch dispatches choose their backends.
func tryMatvecMetalPackedBatchGroup(weights []Weight, xs [][]float32, outs [][][]float32, input []float32, slabs [][]float32) bool {
	var handles [3]*MetalWeight
	var output [3][]float32
	cols := weights[0].Cols
	for i, w := range weights {
		if !usesMetalPacked(w) || w.Cols != cols || len(outs[i]) != len(xs) {
			return false
		}
		flat, ok := batchRowsInSlab(outs[i], w.Rows, slabs[i])
		if !ok {
			return false
		}
		handles[i], output[i] = w.Metal, flat
	}
	x, ok := batchRowsInSlab(xs, cols, input)
	return ok && matvecMetalPackedGroupBatch(handles[0], handles[1], handles[2], x, output[0], output[1], output[2], len(xs))
}
