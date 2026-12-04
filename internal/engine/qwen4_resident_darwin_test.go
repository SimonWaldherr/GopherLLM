//go:build darwin && cgo && metal

package engine

import (
	"context"
	"errors"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func TestQwen4CanceledPrefillDiscardsRetainedMetalState(t *testing.T) {
	r, err := RunnerFromGGUFBytes(tinyQwen4GGUF(t, 6))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	cache, buf := r.generationWorkspace(16)
	state, _ := r.qwen4Workspace(cache, buf, 0)
	// Model the retained handle after rewind without allocating a device.
	// Keep the detached workspace so the test can check that it was reset.
	state.device.state = new(metalbackend.Qwen4GraphState)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	err = r.prefillQwen4(ctx, cache, buf, []uint32{3, 5, 6, 3}, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("prefill returned %v, want context cancellation", err)
	}
	if cache.qwen4 != nil || state.device.state != nil {
		t.Fatal("canceled prefill kept the partial workspace or its retained Metal state")
	}
}
