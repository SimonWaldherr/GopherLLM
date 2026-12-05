//go:build arm64

package engine

//go:noescape
func gqa4WeightedValuesF32Asm(out, values, scores *float32, dim, stride, span, rows int)

//go:noescape
func gqa4WeightedValuesF16Asm(out *float32, values *uint16, scores *float32, dim, stride, span, rows int)

// Keep the V working set within cache while revisiting rows for each group
// of channels.
const gqa4ValuePositionsPerTile = 256

// gqa4ValueRows bounds the repeated channel traversal to a layout for which
// the V tile remains cacheable. A zero row count is a complete no-op.
func gqa4ValueRows(out, scores []float32, valueLen, dim, stride, span, startT, rows int) (int, int, bool) {
	if dim != 128 || stride < dim || rows <= 0 || span < rows || startT < 0 || dim > len(out)/4 || span > len(scores)/4 || startT > valueLen/stride {
		return 0, 0, false
	}
	offset := startT * stride
	if valueLen-offset < dim {
		return offset, 0, true // The original traversal stops at an incomplete row.
	}
	rows = min(rows, 1+(valueLen-offset-dim)/stride)
	// Keep very short, unmeasured spans on the existing single-row kernel.
	if rows < 16 {
		return 0, 0, false
	}
	// At long contexts, a compact contiguous V stream already makes good use
	// of hardware prefetching. Keep that path and other unmeasured layouts on
	// the existing row kernel. The 1024-element stride is Ministral's eight KV
	// heads and retains the measured benefit through 32k positions.
	if rows > 4096 && stride != 1024 {
		return 0, 0, false
	}
	return offset, rows, true
}

// gqa4WeightedValuesF32 keeps one 16-channel tile from each head in registers
// across the chronological V-row traversal. Each channel retains the original
// ordered FMA sequence, while the output tile is loaded and stored only once.
func gqa4WeightedValuesF32(out, values, scores []float32, dim, stride, span, startT, rows int) bool {
	offset, rows, ok := gqa4ValueRows(out, scores, len(values), dim, stride, span, startT, rows)
	if !ok {
		return false
	}
	for first := 0; first < rows; first += gqa4ValuePositionsPerTile {
		count := min(rows-first, gqa4ValuePositionsPerTile)
		gqa4WeightedValuesF32Asm(&out[0], &values[offset+first*stride], &scores[first], dim, stride, span, count)
	}
	return true
}

// The compact KV path widens each shared V tile once, preserving the same
// FP32 accumulation order as the single-row FP16 kernels.
func gqa4WeightedValuesF16(out []float32, values []uint16, scores []float32, dim, stride, span, startT, rows int) bool {
	offset, rows, ok := gqa4ValueRows(out, scores, len(values), dim, stride, span, startT, rows)
	if !ok {
		return false
	}
	for first := 0; first < rows; first += gqa4ValuePositionsPerTile {
		count := min(rows-first, gqa4ValuePositionsPerTile)
		gqa4WeightedValuesF16Asm(&out[0], &values[offset+first*stride], &scores[first], dim, stride, span, count)
	}
	return true
}
