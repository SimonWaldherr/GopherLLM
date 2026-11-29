//go:build !darwin || !cgo || !metal

package engine

import "context"

type inklingResidentGraph struct{}
type inklingDecode struct{}

func (*inklingDecode) prefilled() int    { return 0 }
func (*inklingDecode) layerBatched() int { return 0 }
func (*inklingDecode) moeBatched() int   { return 0 }

func prepareInklingResident(Config, *inklingWeights, func([]byte) bool) *inklingResidentGraph {
	return nil
}
func (*inklingResidentGraph) close()                                                {}
func releaseInklingDecode(*KVCache)                                                 {}
func (*Runner) restoreInklingDecode(context.Context, *KVCache, *DecodeBuffer) error { return nil }
func (*Runner) tryInklingResidentRaw(context.Context, *KVCache, *DecodeBuffer, uint32, int, *[]float32) (bool, error) {
	return false, nil
}
func (*Runner) tryPrefillInklingResident(context.Context, *KVCache, *DecodeBuffer, []uint32, int, *[]float32) (bool, error) {
	return false, nil
}
