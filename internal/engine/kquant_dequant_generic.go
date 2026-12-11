//go:build !arm64

package engine

func dequantQ4KSIMD(_ []byte, _ []float32, _ int) bool { return false }
func dequantQ6KSIMD(_ []byte, _ []float32, _ int) bool { return false }
