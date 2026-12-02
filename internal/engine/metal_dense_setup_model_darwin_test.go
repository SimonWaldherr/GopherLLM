//go:build darwin && cgo && metal

package engine

import (
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"
	"unsafe"
)

// TestMetalMinistralKVBindSetup measures warmed construction against a single
// aligned F32 cache and mapped checkpoint. Run it on each revision to compare.
func TestMetalMinistralKVBindSetup(t *testing.T) {
	const env = "GOPHERLLM_MINISTRAL_KV_BIND_"
	path := os.Getenv(env + "MODEL")
	if path == "" {
		t.Skip("set " + env + "MODEL to a local Ministral GGUF")
	}
	parameter := func(name string, fallback, low, high int) int {
		t.Helper()
		raw := os.Getenv(env + name)
		if raw == "" {
			return fallback
		}
		value, err := strconv.Atoi(raw)
		if err != nil || value < low || value > high {
			t.Fatalf("%s%s must be within %d..%d", env, name, low, high)
		}
		return value
	}
	capacity := parameter("CONTEXT", 8192, 1, metalDenseMaxKVLen)
	samples := parameter("SAMPLES", 12, 2, 64)
	setPerformanceThreads(t, 8)
	if !MetalAvailable() {
		t.Fatal(MetalError())
	}
	t.Setenv("GOPHERLLM_METAL_DENSE_SHARED_KV", "1")
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, Prefault: MmapPrefaultNone, LogWriter: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	c := r.config
	if r.kind != loadedStandard || (r.arch != "mistral3" && r.arch != "ministral") || !r.IsMapped() || len(r.metalMapping) == 0 {
		t.Fatal("requires a mapped standard Ministral checkpoint")
	}
	if capacity > c.MaxSeqLen {
		t.Fatal("requested cache capacity exceeds the model context")
	}
	kDim, vDim, _, _, _ := r.cacheDims()
	cache := NewKVCache(c.NLayers, kDim, vDim, capacity)
	if !metalDenseEligible(c, r.standard, cache) {
		t.Fatal("checkpoint is ineligible for resident Metal decode")
	}
	run := func() time.Duration {
		t.Helper()
		start := time.Now()
		state := newMetalDenseState(c, r.standard, cache, r.metalMapping)
		elapsed := time.Since(start)
		if state == nil {
			t.Fatal("decoder setup declined:", MetalError())
		}
		defer state.close()
		if state.format != kvF32 || state.cache != cache || state.copiedWeightBytes != 0 {
			t.Fatal("decoder lost its F32 cache or copied mapped weights")
		}
		for layer := range cache.K {
			if state.sharedK[layer] != unsafe.Pointer(&cache.K[layer][0]) || state.sharedV[layer] != unsafe.Pointer(&cache.V[layer][0]) {
				t.Fatalf("layer %d did not bind shared cache", layer)
			}
		}
		return elapsed
	}
	for range 4 {
		run()
	}
	times := make([]time.Duration, 0, samples)
	for range samples {
		times = append(times, run())
	}
	t.Logf("%s, F32 cache positions=%d bytes=%d, setup median=%s range=%s..%s, samples=%d",
		filepath.Base(path), capacity, kvCacheStorageBytes(cache), specABDuration(times), slices.Min(times), slices.Max(times), samples)
}
