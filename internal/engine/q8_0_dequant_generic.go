//go:build !arm64

package engine

func dequantQ8_0SIMD(_ []byte, _ []float32, _ int) bool { return false }

func dotQ8_0F32SIMD(_ []byte, _ []float32, _ int) (float32, bool) { return 0, false }
