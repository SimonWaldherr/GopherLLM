//go:build !darwin || !arm64 || !cgo

package engine

func qi21VAEActivateBlock(src, dst, gamma, denom []float32, stride int, scale float32) bool {
	return false
}
