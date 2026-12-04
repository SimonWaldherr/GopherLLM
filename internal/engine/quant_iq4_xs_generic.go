//go:build !arm64

package engine

func dotIQ4XSRow(row []byte, x []float32, cols int) float32 {
	return dotIQ4XSScalar(row, x, cols)
}
