//go:build darwin && cgo && metal

package engine

import (
	"context"
	"slices"
	"testing"
	"unsafe"
)

func TestMetalDenseF16KVPrefillDecodeAndRestore(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	t.Setenv("GOPHERLLM_METAL_DENSE_SHARED_KV", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_F16_KV", "1")
	c, cpu, gpu := fusedVerifierFixture(t, true)
	c.SlidingWindow, c.SWAPattern = 7, []bool{true, false}
	ck := NewKVCacheF16(c.NLayers, c.KVDim, c.KVDim, 192)
	gk := NewKVCacheF16(c.NLayers, c.KVDim, c.KVDim, 192)
	cb := NewDecodeBuffer(c, c.HeadDim, c.NKVHeads, c.ValueDim)
	gb := NewDecodeBuffer(c, c.HeadDim, c.NKVHeads, c.ValueDim)
	t.Cleanup(func() {
		if gb.metalDense != nil {
			gb.metalDense.close()
		}
	})
	ctx := context.Background()
	var want, got []float32
	for _, chunk := range []struct{ start, count int }{{0, 112}, {112, 17}} {
		tokens := metalPrefillTokens(chunk.count)
		for i, token := range tokens {
			ForwardInto(c, cpu, ck, cb, token, chunk.start+i, &want)
		}
		prepareDenseBatchInputs(c, gpu, gb, tokens, chunk.start)
		ok, err := tryMetalDensePrefill(ctx, c, gpu, gk, gb, chunk.start, len(tokens), false, false, true)
		if !ok || err != nil {
			t.Fatalf("whole FP16 prefill=%v/%v: %s", ok, err, MetalError())
		}
		assertMetalFiniteClose(t, gb.batch.XN[len(tokens)-1], cb.XN)
	}
	state := gb.metalDense
	if state.format != kvF16 || state.sharedK[0] != unsafe.Pointer(&gk.K16[0][0]) || state.sharedV[0] != unsafe.Pointer(&gk.V16[0][0]) {
		t.Fatal("GPU decoder did not borrow canonical FP16 storage")
	}
	ForwardInto(c, cpu, ck, cb, 3, 129, &want)
	if !tryMetalDenseDecodeOutput(c, gpu, gk, gb, 3, 129, &got) {
		t.Fatal("FP16 decode failed:", MetalError())
	}
	assertMetalFiniteClose(t, got, want)
	t.Run("separate RoPE and KV writes", func(t *testing.T) {
		t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_ROPE_KV", "0")
		if !tryMetalDenseDecodeOutput(c, gpu, gk, gb, 3, 129, &got) {
			t.Fatal("FP16 decode with separate RoPE and KV writes failed:", MetalError())
		}
		assertMetalFiniteClose(t, got, want)
	})

	// Copy the borrowed prefix into new backing storage, then restore a
	// branch at the same cache address. The GPU must use the new prefix.
	replacement := makeKVF16(len(gk.K16[1]))
	copy(replacement, gk.K16[1])
	gk.K16[1] = replacement
	for _, cache := range []*KVCache{ck, gk} {
		for i := range cache.K16[1][:32] {
			cache.K16[1][i] = F32ToF16(0.375)
			cache.V16[1][i] = F32ToF16(-0.25)
		}
	}
	tokens := metalPrefillTokens(4)
	recent := make([][]uint32, len(tokens))
	expected := make([]uint32, len(tokens))
	for i, token := range tokens {
		ForwardInto(c, cpu, ck, cb, token, 12+i, &want)
		expected[i] = argmaxFiniteToken(want)
	}
	var predictions []uint32
	_, ok, err := tryMetalDenseVerify(ctx, c, gpu, gk, gb, tokens, 12, recent, 1, &predictions)
	if !ok || err != nil || gb.metalDense == state || !slices.Equal(predictions, expected) {
		t.Fatalf("FP16 verify=%v/%v, got %v want %v: %s", ok, err, predictions, expected, MetalError())
	}
	assertMetalFiniteClose(t, gb.XN, cb.XN)

	// Cancel the backend after submission. Pending half rows and speculative
	// output must not leak into the authoritative Go cache.
	beforeK, beforeV := make([][]uint16, c.NLayers), make([][]uint16, c.NLayers)
	for i := range beforeK {
		beforeK[i], beforeV[i] = slices.Clone(gk.K16[i]), slices.Clone(gk.V16[i])
	}
	prepareDenseBatchInputs(c, gpu, gb, tokens, 130)
	work := &gb.batch
	canceled := &prefillCancelContext{Context: ctx}
	ok, err = gb.metalDense.decoder.VerifyBatchF16(canceled, work.XFlat, work.RopeSinFlat, work.RopeCosFlat, work.RopeTemperature, 130, 4, ropeInterleaved(c.Arch), true, gk.K16, gk.V16, work.XFlat, work.XNFlat, recent, 1, predictions)
	if ok || err != context.Canceled || !slices.Equal(predictions, expected) {
		t.Fatalf("canceled FP16 verify=%v/%v, predictions=%v", ok, err, predictions)
	}
	for i := range beforeK {
		if !slices.Equal(gk.K16[i], beforeK[i]) || !slices.Equal(gk.V16[i], beforeV[i]) {
			t.Fatalf("canceled prefill changed FP16 cache layer %d", i)
		}
	}

	// An externally supplied unaligned cache must decline Metal. The CPU
	// can still consume rows produced by GPU prefill and verification.
	unaligned := makeKVF16(len(gk.K16[0]) + 1)[1:]
	copy(unaligned, gk.K16[0])
	gk.K16[0] = unaligned
	if tryMetalDenseDecode(c, gpu, gk, gb, 7, 16) || gb.metalDense != nil {
		t.Fatal("unaligned FP16 cache acquired a decoder")
	}
	ForwardInto(c, cpu, gk, gb, 7, 16, &got)
	ForwardInto(c, cpu, ck, cb, 7, 16, &want)
	assertMetalFiniteClose(t, got, want)
}
