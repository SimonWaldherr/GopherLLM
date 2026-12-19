//go:build !arm64

package engine

func dotQ4_0F32SIMD(_ []byte, _ []float32, _ int) (float32, bool) { return 0, false }
