//go:build darwin && arm64 && cgo

package engine

import (
	"context"

	"github.com/SimonWaldherr/GopherLLM/internal/voxtralblas"
)

func flux3PackedProject(ctx context.Context, w Weight, input, output []float32) (bool, error) {
	rows, cols := w.Rows, w.Cols
	if w.Type != GGMLTypeQ8_0 || w.F32 != nil || cols < 64 || cols%32 != 0 || cols > prefillBLASTileElements ||
		rows < 32 || rows > 1<<31-1 || len(input)%cols != 0 || batchSlicesOverlap(input, output) {
		return false, nil
	}
	tokens := len(input) / cols
	if tokens < imageQ8BLASMinTokens || tokens > imageQ8ProjectionTile ||
		len(output) != tokens*rows || rows < (1<<18)/(tokens*cols) {
		return false, nil
	}
	rowBytes, ok := w.Type.DataSize(cols)
	if !ok || rowBytes <= 0 || rows > len(w.Raw)/rowBytes {
		return false, nil
	}

	scratch := prefillBLASPool.Get().(*prefillBLASScratch)
	defer prefillBLASPool.Put(scratch)
	tileRows, _ := prefillBLASRowTiles(rows, cols, tokens, true)
	ensureLenNoClear(&scratch.weights, tileRows*cols)
	scratch.dequant = prefillBLASDequantTask{
		raw: w.Raw, dequant: DequantRowQ8_0Into, weights: scratch.weights, cols: cols, rowBytes: rowBytes,
	}
	defer func() { scratch.dequant = prefillBLASDequantTask{} }()
	// Input is already a disjoint contiguous slab. The GEMM writes each
	// channel tile directly to its position in that token's output row.
	for start := 0; start < rows; start += tileRows {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		n := min(tileRows, rows-start)
		scratch.dequant.rowBase = start
		parallelRowsBatchedTask(n, &scratch.dequant)
		voxtralblas.MulWithOutputStride(tokens, n, cols, rows, scratch.weights, input, output[start:])
	}
	return true, nil
}
