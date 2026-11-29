//go:build darwin && cgo && metal

package engine

import metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"

type inklingMetalAttentionWeight struct {
	weights [6]*metalbackend.Weight
	types   [6]uint32
	rows    [6]int
}

func prepareInklingMetalAttention(layer *inklingLayer, canBorrow func([]byte) bool) *inklingMetalAttentionWeight {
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
	return bindInklingMetalAttention(matrices, true)
}

func bindInklingMetalAttention(matrices [6]Weight, borrow bool) *inklingMetalAttentionWeight {
	w := &inklingMetalAttentionWeight{}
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
			releaseInklingMetalAttention(w)
			return nil
		}
		w.types[i], w.rows[i] = uint32(matrix.Type), matrix.Rows
	}
	return w
}

func releaseInklingMetalAttention(w *inklingMetalAttentionWeight) {
	for _, weight := range w.weights {
		metalbackend.Release(weight)
	}
}

func inklingMetalAttention(w *inklingMetalAttentionWeight, sharedInput bool, buf *DecodeBuffer) bool {
	if w == nil {
		return false
	}
	s := &buf.inkling
	var outputs [6][]float32
	for i, dest := range [6]*[]float32{&buf.Q, &buf.K, &buf.V, &s.rel, &s.sinks, &buf.AttnGate} {
		ensureLenNoClear(dest, w.rows[i])
		outputs[i] = *dest
	}
	key, value := s.inputs[1], s.inputs[2]
	if sharedInput {
		key, value = nil, nil
	}
	return metalbackend.MatvecInklingAttention(w.weights, w.types, s.inputs[0], key, value, outputs)
}
