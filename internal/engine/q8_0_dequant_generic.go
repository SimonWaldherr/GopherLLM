//go:build !arm64

package engine

func dequantQ8_0SIMD(_ []byte, _ []float32, _ int) bool { return false }
