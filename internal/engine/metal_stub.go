//go:build !darwin || !cgo || !metal

package engine

import "context"

func prepareNemoIQ4XS(Weight, bool) *MetalWeight { return nil }

func prepareNemoLatent(Weight) *MetalWeight { return nil }

func newNemoDevice() nemoDevice { return nil }

type MetalWeight struct{}

type metalHadamardSigns struct{}

func releaseMetalHadamardSigns(*metalHadamardSigns) {}

func prepareMetalQwen35HadamardFFN(Qwen35FFNWeights) {}

func matvecMetalQwen35HadamardFFN(Qwen35FFNWeights, []float32, int, *[]float32) bool {
	return false
}

func MetalAvailable() bool { return false }

func (*Runner) metalKVAutoEligible() bool { return false }

func applyMetalDenseRows(int) {}

func metalDenseDefaultRows(Config, ModelWeights, *KVCache, *DecodeBuffer) int { return 0 }

func matvecMetalQ8_0Into(_ *MetalWeight, _ []float32, _, _ int, _ *[]float32) bool { return false }

func argmaxMetalQ8_0Penalized(_ *MetalWeight, _ []float32, _ []uint32, _ float32) (uint32, bool) {
	return 0, false
}

func MetalError() string { return "not built with CGO_ENABLED=1 -tags metal on macOS" }

func prepareMetalWeight(_ []byte, _ GGMLType, _, _ int, _ bool) *MetalWeight {
	return nil
}

func metalWeightUsesDirect(_ *MetalWeight) bool { return false }

func matvecMetalPackedInto(_ *MetalWeight, _ []float32, _, _ int, _ *[]float32) bool { return false }

func matvecMetalPackedBatch(_ *MetalWeight, _, _ []float32, _ int) bool { return false }

func matvecMetalPackedGroup(_, _, _ *MetalWeight, _ []float32, _, _, _ *[]float32) bool {
	return false
}

func matvecMetalPackedGroupBatch(_, _, _ *MetalWeight, _, _, _, _ []float32, _ int) bool {
	return false
}

func argmaxMetalPackedPenalized(_ *MetalWeight, _ []float32, _ []uint32, _ float32) (uint32, bool) {
	return 0, false
}

func qwen35OverlapDeltaInputs(Qwen35DeltaNetWeights, []float32, *DecodeBuffer) bool {
	return false
}

func matvecMetalQ4KInto(_ *MetalWeight, _ []float32, _, _ int, _ *[]float32) bool {
	return false
}

func matvecMetalQ5KInto(_ *MetalWeight, _ []float32, _, _ int, _ *[]float32) bool {
	return false
}

func matvecMetalQ6KInto(_ *MetalWeight, _ []float32, _, _ int, _ *[]float32) bool {
	return false
}

func matvecMetalQ6KDecodeBatchInto(_ *MetalWeight, _ []float32, _ int, _ *[]float32) bool {
	return false
}

func argmaxMetalQ6K(_ *MetalWeight, _ []float32) (uint32, bool) { return 0, false }

func argmaxMetalQ6KPenalized(_ *MetalWeight, _ []float32, _ []uint32, _ float32) (uint32, bool) {
	return 0, false
}

func argmaxMetalQ6KBatch(_ *MetalWeight, _ []float32, _ []uint32, _ int) bool { return false }

func argmaxMetalQ6KBatchPenalized(_ *MetalWeight, _ []float32, _ []uint32, _ [][]uint32, _ float32) bool {
	return false
}

func matvecMetalQ4K2Into(_, _ *MetalWeight, _ []float32, _, _, _ int, _, _ *[]float32) bool {
	return false
}

func matvecMetalQ4K2Q6KInto(_, _, _ *MetalWeight, _ []float32, _, _, _, _ int, _, _, _ *[]float32) bool {
	return false
}

func matvecMetalSwiGLUInto(_, _, _ *MetalWeight, _ []float32, _ *[]float32) bool {
	return false
}

func matvecMetalSwiGLUBatchInto(_, _, _ *MetalWeight, _ []float32, _ int, _ *[]float32) bool {
	return false
}

func metalQwen35FFNBatchReady(_, _, _ *MetalWeight) bool { return false }

func matvecMetalSwiGLUDecodeBatchInto(gate, up, down *MetalWeight, x []float32, batch int, out *[]float32) bool {
	return false
}

func matvecMetalQwen35SwiGLUInto(gate, up, down *MetalWeight, x []float32, out *[]float32) bool {
	return false
}

func (r *Runner) metalBatchFFNPrefillChunk() int { return 0 }

func releaseMetalWeight(_ *MetalWeight) {}

type metalDenseState struct{}

func metalDenseModelEligible(Config, ModelWeights) bool { return false }

func tryMetalDenseVerify(context.Context, Config, ModelWeights, *KVCache, *DecodeBuffer, []uint32, int, [][]uint32, float32, *[]uint32) ([][]float32, bool, error) {
	return nil, false, nil
}

func tryMetalDensePrefill(context.Context, Config, ModelWeights, *KVCache, *DecodeBuffer, int, int, bool, bool, bool) (bool, error) {
	return false, nil
}

func tryMetalDenseDecode(Config, ModelWeights, *KVCache, *DecodeBuffer, uint32, int) bool {
	return false
}

func tryMetalDenseDecodeOutput(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, token uint32, pos int, logits *[]float32) bool {
	return false
}

func (*metalDenseState) close() {}

func tryMetalDenseGreedy(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, token uint32, pos int, recent []uint32, penalty float32) (uint32, bool) {
	return 0, false
}

func makeKVF32(n int) []float32 { return make([]float32, n) }
func makeKVF16(n int) []uint16  { return make([]uint16, n) }

func metalGemmaEnabled() bool                                                          { return false }
func prepareMetalGeluWeight(*Weight, bool)                                             {}
func matvecMetalGeGLUInto(g, u, d Weight, x []float32, batch int, out *[]float32) bool { return false }

func matvecMetalGemmaOutputInto(w Weight, x []float32, out *[]float32) bool { return false }
func argmaxMetalGemmaOutput(w Weight, x []float32, recent []uint32, penalty float32) (uint32, bool) {
	return 0, false
}

func prepareMetalDenseBatch(Config, ModelWeights, *KVCache, *DecodeBuffer, int) bool    { return false }
func metalDenseBatchProjection(*DecodeBuffer, int, int, []float32, []float32, int) bool { return false }
func metalDenseBatchProjectionQKV(*DecodeBuffer, int, []float32, []float32, []float32, []float32, int) bool {
	return false
}
func metalDenseBatchAttention(*DecodeBuffer, int, *KVCache, []float32, int, int, []float32) bool {
	return false
}

func releaseTransientMetalCache(*DecodeBuffer, *KVCache, *KVCache) {}
