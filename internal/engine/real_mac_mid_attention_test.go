//go:build darwin && cgo && metal

package engine

import (
	"context"
	"io"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

// TestRealMacDecodeMidAttention reuses an actual prefetched Metal history.
// Each run overwrites its suffix from identical token embeddings.
func TestRealMacDecodeMidAttention(t *testing.T) {
	path, kind := os.Getenv("GOPHERLLM_REAL_MAC_MODEL"), os.Getenv("GOPHERLLM_REAL_MAC_KIND")
	if path == "" {
		t.Skip("set GOPHERLLM_REAL_MAC_MODEL")
	}
	if kind != "ministral" && kind != "voxtral" {
		t.Fatal("set GOPHERLLM_REAL_MAC_KIND to ministral or voxtral")
	}
	if !MetalAvailable() {
		t.Fatal(MetalError())
	}
	setPerformanceThreads(t, 8)
	pairs := 8
	if limit := os.Getenv("GOPHERLLM_REAL_MAC_PAIRS"); limit != "" {
		n, err := strconv.Atoi(limit)
		if err != nil || n < 2 || n > 32 || n%2 != 0 {
			t.Fatal("GOPHERLLM_REAL_MAC_PAIRS must be an even number in 2..32")
		}
		pairs = n
	}
	steps := 48
	if raw := os.Getenv("GOPHERLLM_REAL_MAC_STEPS"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 1 || n > 128 {
			t.Fatal("GOPHERLLM_REAL_MAC_STEPS must be in 1..128")
		}
		steps = n
	}
	option, candidate := "GOPHERLLM_METAL_DENSE_MID_ATTENTION", ""
	switch os.Getenv("GOPHERLLM_REAL_MAC_ATTENTION") {
	case "force-mid":
		candidate = "1"
	case "force-128":
		candidate = "128"
	case "wide":
		option = "GOPHERLLM_METAL_DENSE_WIDE_ATTENTION"
	case "force-wide":
		option, candidate = "GOPHERLLM_METAL_DENSE_WIDE_ATTENTION", "1"
	case "":
	default:
		t.Fatal("GOPHERLLM_REAL_MAC_ATTENTION must be force-mid, force-128, wide or force-wide")
	}
	compare := func(depth int, cacheInfo func() map[string]any, run func([]uint32)) {
		t.Helper()
		tokens := make([]uint32, steps)
		var want string
		sample := func(pair int, optimized bool) {
			if optimized {
				t.Setenv(option, candidate)
			} else {
				t.Setenv(option, "0")
			}
			_, _, _, before, ok := metalbackend.ProcessMemory()
			if !ok {
				t.Fatal("Mach page-in counter unavailable")
			}
			start := time.Now()
			run(tokens)
			elapsed := time.Since(start).Seconds()
			_, _, _, after, ok := metalbackend.ProcessMemory()
			if !ok {
				t.Fatal("Mach page-in counter unavailable")
			}
			digest := specABDigest(tokens)
			if want != "" && want != digest {
				t.Fatalf("context %d: different predicted tokens with alternate attention=%t", depth, optimized)
			}
			want = digest
			fields := cacheInfo()
			for k, v := range map[string]any{
				"depth": depth, "pair": pair, "optimized": optimized, "seconds": elapsed,
				"tokens": steps, "tokens_per_second": float64(steps) / elapsed, "token_digest": digest,
				"decode_pageins": after - before,
			} {
				fields[k] = v
			}
			realMacRecord(t, "ab_decode", fields)
		}
		sample(-1, false)
		sample(-1, true)
		for i := range pairs {
			sample(i, i%2 == 1)
			sample(i, i%2 == 0)
		}
	}

	depths := []int{1536, 4096}
	if raw := os.Getenv("GOPHERLLM_REAL_MAC_DEPTHS"); raw != "" {
		depths = nil
		for _, field := range strings.Split(raw, ",") {
			n, err := strconv.Atoi(field)
			if err != nil || n < 1 || n > metalDenseMaxKVLen-steps || len(depths) > 0 && n <= depths[len(depths)-1] {
				t.Fatal("GOPHERLLM_REAL_MAC_DEPTHS must list increasing valid prefix lengths")
			}
			depths = append(depths, n)
		}
	}
	ctx := context.Background()
	if kind == "voxtral" {
		m, err := OpenVoxtral(ctx, path, WithVoxtralMetal(true))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		c, w := m.source.cfg, m.source.weights
		state, err := NewVoxtralRealtimeDecoderState(c, w, c.Time.DefaultNumDelayTokens)
		if err != nil {
			t.Fatal(err)
		}
		fast := newVoxtralFastDecoder(c, w, state, m.source.metalMapping)
		if fast == nil {
			t.Fatal("Voxtral Metal decoder inactive")
		}
		defer fast.Close()
		gpu := fast.(*voxtralMetalDecoder)
		decode := func(pos int, generate bool) uint32 {
			in, err := EmbedVoxtralRealtimeToken(c, w, (pos+10)%c.Decoder.VocabSize)
			if err != nil {
				t.Fatal(err)
			}
			token, err := fast.Step(in, pos, generate)
			if err != nil {
				t.Fatal(err)
			}
			return uint32(token)
		}
		for _, depth := range depths {
			if depth+steps > gpu.window {
				t.Fatalf("context %d exceeds Voxtral window %d", depth+steps, gpu.window)
			}
			t.Setenv("GOPHERLLM_METAL_DENSE_MID_ATTENTION", "0")
			for pos := gpu.physical; pos < depth; pos++ {
				decode(pos, false)
			}
			compare(depth, func() map[string]any {
				return map[string]any{"kv_capacity": gpu.capacity, "kv_bytes": 4 * int64(gpu.capacity) * 2 * 128 * int64(c.Decoder.NKVHeads) * int64(len(w.Decoder.Layers)), "copied_weight_bytes": gpu.copiedWeightBytes, "dim": c.Decoder.HiddenSize, "heads": c.Decoder.NHeads, "kvheads": c.Decoder.NKVHeads}
			}, func(tokens []uint32) {
				gpu.physical = depth
				for i := range tokens {
					tokens[i] = decode(depth+i, true)
				}
			})
			gpu.physical = depth
		}
		return
	}

	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, Prefault: MmapPrefaultCore, LogWriter: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	c, weights := r.config, r.standard
	ids := make([]uint32, depths[len(depths)-1]+steps)
	seed := uint32(1)
	for i := range ids {
		seed = seed*1664525 + 1013904223
		ids[i] = seed % uint32(c.VocabSize)
	}
	cache, buf := r.generationWorkspace(len(ids))
	defer releaseTransientMetalCache(buf, cache, r.workspaceCache)
	for _, depth := range depths {
		if err := r.prefillBatchedAt(ctx, cache, buf, ids[:depth], 0, nil); err != nil {
			t.Fatal(err)
		}
		compare(depth, func() map[string]any {
			return map[string]any{"kv_capacity": cache.MaxLen, "kv_bytes": kvCacheStorageBytes(cache), "kv_format": cache.kvFormat(), "copied_weight_bytes": buf.metalDense.copiedWeightBytes, "dim": c.Dim, "heads": c.NHeads, "kvheads": c.NKVHeads}
		}, func(tokens []uint32) {
			for i := range tokens {
				var ok bool
				tokens[i], ok = tryMetalDenseGreedy(c, weights, cache, buf, ids[depth+i], depth+i, nil, 1)
				if !ok {
					t.Fatal("dense Metal decoder inactive")
				}
			}
		})
	}
}
