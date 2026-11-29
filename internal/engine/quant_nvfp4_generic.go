//go:build !arm64

package engine

func dotNVFP4Row(row []byte, x []float32, cols int) float32 {
	return dotNVFP4Scalar(row, x, cols)
}
