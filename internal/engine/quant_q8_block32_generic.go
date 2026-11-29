//go:build !arm64

package engine

func useQ8_0Block32(int) bool { return false }

func dotQ8_0Block32Row(row []byte, q8 []int8, scales []float32) float32 {
	return dotQ8_0Block32Scalar(row, q8, scales)
}
