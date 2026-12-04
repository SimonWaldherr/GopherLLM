//go:build !darwin || !cgo || !metal

package engine

import "context"

type inklingMetalExpertWeight struct{}

func prepareInklingMetalExperts(*SparseMoEWeights) *inklingMetalExpertWeight {
	return nil
}

func prepareQwen4MetalExperts(*SparseMoEWeights, bool) *inklingMetalExpertWeight { return nil }

func releaseInklingMetalExperts(*inklingMetalExpertWeight) {}

func inklingMetalExperts(*inklingMetalExpertWeight, *SparseMoEWeights, []float32, *DecodeBuffer) bool {
	return false
}

func inklingMetalExpertsPrefillReady(*inklingMetalExpertWeight, *SparseMoEWeights, int) bool {
	return false
}

func inklingMetalExpertsPrefill(context.Context, *inklingMetalExpertWeight, *SparseMoEWeights,
	[][]float32, []float32, []float32, *DecodeBuffer) (bool, error) {
	return false, nil
}
