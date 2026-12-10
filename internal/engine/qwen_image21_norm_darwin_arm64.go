//go:build darwin && arm64 && cgo

package engine

import "github.com/SimonWaldherr/GopherLLM/internal/voxtralblas"

func qi21VAEActivateBlock(src, dst, gamma, denom []float32, stride int, scale float32) bool {
	if len(gamma)*len(denom) < 8192 {
		return false
	}
	voxtralblas.NormalizeSiLU(src, dst, gamma, denom, stride, scale)
	return true
}
