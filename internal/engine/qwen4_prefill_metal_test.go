package engine

import (
	"slices"
	"testing"
)

func TestQwen4MetalPrefillWithoutGraphKeepsCPUPath(t *testing.T) {
	r, err := RunnerFromGGUFBytes(tinyQwen4GGUF(t, 6))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	const count = 33
	tokens := slices.Repeat([]uint32{3, 5, 6, 8}, 9)[:count]
	var want, got []float32
	a, b := new(KVCache), new(KVCache)
	ab, bb := new(DecodeBuffer), new(DecodeBuffer)
	t.Setenv("GOPHERLLM_QWEN4_METAL_PREFILL", "0")
	if err := r.prefillQwen4(t.Context(), a, ab, tokens, &want); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPHERLLM_QWEN4_METAL_PREFILL", "1")
	if err := r.prefillQwen4(t.Context(), b, bb, tokens, &got); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) || bb.qwen4.prefill.metalInputBatches != 0 || bb.qwen4.prefill.metalOutputBatches != 0 {
		t.Fatal("unavailable graph changed CPU results or reported GPU work")
	}
	r.forwardTokenInto(a, ab, 5, count, &want)
	r.forwardTokenInto(b, bb, 5, count, &got)
	if !slices.Equal(got, want) {
		t.Fatal("CPU fallback prefill changed subsequent decoding")
	}
}
