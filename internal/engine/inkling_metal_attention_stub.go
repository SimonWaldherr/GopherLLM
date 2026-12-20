//go:build !darwin || !cgo || !metal

package engine

type metalAttentionGroup struct{}

func prepareInklingMetalAttention(*inklingLayer, func([]byte) bool) *metalAttentionGroup {
	return nil
}

func releaseMetalAttentionGroup(*metalAttentionGroup) {}

func inklingMetalAttention(*metalAttentionGroup, bool, *DecodeBuffer) bool { return false }

func bindMetalAttentionGroup([6]Weight, bool) *metalAttentionGroup { return nil }
func (*metalAttentionGroup) project([]float32, []float32, []float32, [6]*[]float32) bool {
	return false
}
