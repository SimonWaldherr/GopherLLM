//go:build !darwin || !cgo || !metal

package engine

type inklingMetalAttentionWeight struct{}

func prepareInklingMetalAttention(*inklingLayer, func([]byte) bool) *inklingMetalAttentionWeight {
	return nil
}

func releaseInklingMetalAttention(*inklingMetalAttentionWeight) {}

func inklingMetalAttention(*inklingMetalAttentionWeight, bool, *DecodeBuffer) bool { return false }
