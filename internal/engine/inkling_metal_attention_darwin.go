//go:build darwin && cgo && metal

package engine

import metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"

type metalAttentionGroup struct {
	count   int
	weights [6]*metalbackend.Weight
	types   [6]uint32
	rows    [6]int
}

func prepareInklingMetalAttention(layer *inklingLayer, canBorrow func([]byte) bool) *metalAttentionGroup {
	matrices := [6]Weight{layer.WQ, layer.WK, layer.WV, layer.Rel, layer.SinkProj, layer.Gate}
	var bytes int
	for _, w := range matrices {
		if !canBorrow(w.Raw) {
			return nil
		}
		bytes += len(w.Raw)
	}
	// Small layers do not amortize Metal command submission and readback.
	if bytes < 1<<20 {
		return nil
	}
	return bindMetalAttentionGroup(matrices[:], true)
}

func bindMetalAttentionGroup(matrices []Weight, borrow bool) *metalAttentionGroup {
	if len(matrices) != 3 && len(matrices) != 6 {
		return nil
	}
	w := &metalAttentionGroup{count: len(matrices)}
	for i, matrix := range matrices {
		if matrix.F32 == nil && matrix.Cols == matrices[0].Cols {
			switch matrix.Type {
			case GGMLTypeQ4_K:
				w.weights[i] = metalbackend.PrepareQ4K(matrix.Raw, matrix.Rows, matrix.Cols, borrow)
			case GGMLTypeQ5_K:
				w.weights[i] = metalbackend.PrepareQ5K(matrix.Raw, matrix.Rows, matrix.Cols, borrow)
			case GGMLTypeQ6_K:
				w.weights[i] = metalbackend.PrepareQ6K(matrix.Raw, matrix.Rows, matrix.Cols, borrow)
			case GGMLTypeQ8_0:
				w.weights[i] = metalbackend.PrepareQ8_0(matrix.Raw, matrix.Rows, matrix.Cols, borrow)
			case GGMLTypeBF16:
				if borrow {
					w.weights[i] = metalbackend.PrepareBorrowedBF16Head(matrix.Raw, matrix.Rows, matrix.Cols)
				}
			}
		}
		if w.weights[i] == nil {
			releaseMetalAttentionGroup(w)
			return nil
		}
		w.types[i], w.rows[i] = uint32(matrix.Type), matrix.Rows
	}
	return w
}

func releaseMetalAttentionGroup(w *metalAttentionGroup) {
	for _, weight := range w.weights {
		metalbackend.Release(weight)
	}
}

func inklingMetalAttention(w *metalAttentionGroup, sharedInput bool, buf *DecodeBuffer) bool {
	if w == nil {
		return false
	}
	s := &buf.inkling
	key, value := s.inputs[1], s.inputs[2]
	if sharedInput {
		key, value = nil, nil
	}
	return w.project(s.inputs[0], key, value, [6]*[]float32{&buf.Q, &buf.K, &buf.V, &s.rel, &s.sinks, &buf.AttnGate})
}

func (w *metalAttentionGroup) project(query, key, value []float32, dests [6]*[]float32) bool {
	var outputs [6][]float32
	for i, dest := range dests[:w.count] {
		ensureLenNoClear(dest, w.rows[i])
		outputs[i] = *dest
	}
	return metalbackend.MatvecAttentionGroup(w.weights[:w.count], w.types, query, key, value, outputs)
}
