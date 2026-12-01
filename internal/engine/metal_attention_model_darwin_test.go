//go:build darwin && cgo && metal

package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"
)

// Pair complete decode steps on one mapped model, overwriting the same cache
// position in ABBA order. Loading, prefill and state comparisons are untimed.
func TestMetalConfiguredAttentionBenchmark(t *testing.T) {
	path := os.Getenv("GOPHERLLM_ATTENTION_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_ATTENTION_MODEL to compare complete dense decode steps")
	}
	if !MetalAvailable() {
		t.Fatal(MetalError())
	}
	setPerformanceThreads(t, 8)
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, Prefault: MmapPrefaultNone, LogWriter: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.kind != loadedStandard {
		t.Fatal("requires a supported dense decoder")
	}
	const steps = 32
	axis := "fused"
	setting := "GOPHERLLM_METAL_DENSE_FUSED_ATTENTION"
	if os.Getenv("GOPHERLLM_ATTENTION_PAIRED_AB") == "1" {
		axis = "paired"
		setting = "GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION"
	} else if os.Getenv("GOPHERLLM_DECODE_KERNEL_AB") == "1" {
		axis, setting = "kernels", "GOPHERLLM_METAL_DENSE_Q4_WORD_HEADER"
	} else if os.Getenv("GOPHERLLM_ATTENTION_WIDE_AB") == "1" {
		axis, setting = "wide", "GOPHERLLM_METAL_DENSE_WIDE_ATTENTION"
	}
	wideTiles := axis == "wide"
	depth := 160
	if axis == "paired" {
		depth = 4096
	}
	if wideTiles {
		depth = 8192
	}
	if value := os.Getenv("GOPHERLLM_ATTENTION_DEPTH"); value != "" {
		depth, err = strconv.Atoi(value)
		if err != nil || depth < 32 || depth > 8192 {
			t.Fatal("GOPHERLLM_ATTENTION_DEPTH must be between 32 and 8192")
		}
	}
	if axis == "paired" && (depth < 512 || r.config.KVMul%2 != 0) {
		t.Fatal("paired attention requires more than 512 visible positions and an even query-to-KV head ratio")
	}
	if wideTiles && (depth < 8191 || r.config.Dim != 3072 || r.config.NHeads != 32 || r.config.NKVHeads != 8) {
		t.Fatal("wide attention comparison requires at least 8192 visible positions and Ministral 3B geometry")
	}
	if wideTiles {
		t.Setenv("GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION", "")
	} else {
		// Keep the 32-position split in comparisons of other kernels.
		t.Setenv("GOPHERLLM_METAL_DENSE_WIDE_ATTENTION", "0")
	}
	if axis == "kernels" {
		t.Setenv("GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION", "")
	}
	modes := [2]string{"0", "1"}
	if wideTiles || axis == "kernels" || (axis == "paired" && depth >= 4096 && r.config.NHeads == 32 && r.config.NKVHeads == 8) {
		modes[1] = "" // Exercise the runtime default.
	}
	setMode := func(mode int) {
		t.Setenv(setting, modes[mode])
		if axis == "kernels" {
			t.Setenv("GOPHERLLM_METAL_DENSE_PARALLEL_MAX", modes[mode])
		}
	}
	order := []int{0, 1, 1, 0}
	cache, buffer := r.generationWorkspace(depth + steps)
	tokens := make([]uint32, depth+steps)
	seed := uint32(1)
	for i := range tokens {
		seed = seed*1664525 + 1013904223
		tokens[i] = seed % uint32(r.config.VocabSize)
	}
	if err := r.prefillBatchedAt(context.Background(), cache, buffer, tokens[:depth], 0, nil); err != nil {
		t.Fatal(err)
	}
	if buffer.metalDense == nil || buffer.metalDense.copiedWeightBytes != 0 || buffer.metalDense.borrowedWeightBytes == 0 {
		t.Fatal("mapped dense decoder required")
	}
	for _, mode := range order {
		setMode(mode)
		if _, ok := tryMetalDenseGreedy(r.config, r.standard, cache, buffer, tokens[depth], depth, tokens[depth-31:depth+1], 1.1); !ok {
			t.Fatal("dense warmup declined:", MetalError())
		}
	}
	var timings [2][]time.Duration
	var savings []time.Duration
	var samples []map[string]any
	bitwise := true
	var maxRelative float64
	optimized := axis + "_ns"
	for pos := depth; pos < depth+steps; pos++ {
		var elapsed [2]time.Duration
		var state string
		var prediction uint32
		var reference [][]float32
		for i, mode := range order {
			setMode(mode)
			begin := time.Now()
			next, ok := tryMetalDenseGreedy(r.config, r.standard, cache, buffer, tokens[pos], pos, tokens[pos-31:pos+1], 1.1)
			duration := time.Since(begin)
			if !ok {
				t.Fatal("dense decode declined:", MetalError())
			}
			values := [][]float32{buffer.X, buffer.XN}
			for layer := range cache.K {
				values = append(values, cache.K[layer][pos*cache.PerPosKDim:(pos+1)*cache.PerPosKDim], cache.V[layer][pos*cache.PerPosVDim:(pos+1)*cache.PerPosVDim])
			}
			digest := ministralDecodeFloatDigest(t, values...)
			if i == 0 {
				state, prediction = digest, next
				if wideTiles {
					for _, row := range values {
						reference = append(reference, slices.Clone(row))
					}
				}
			} else {
				if next != prediction {
					t.Fatalf("position %d: greedy token %d, want %d", pos, next, prediction)
				}
				if digest != state {
					if !wideTiles {
						t.Fatalf("position %d: paired decode changed its live state", pos)
					}
					bitwise = false
					for j, row := range values {
						maxRelative = max(maxRelative, checkAttentionRelativeL2(t, row, reference[j]))
					}
				}
			}
			elapsed[mode] += duration / 2
		}
		for i := range timings {
			timings[i] = append(timings[i], elapsed[i])
		}
		if wideTiles && (pos == depth || pos == depth+steps-1) {
			var logits [2][]float32
			for _, mode := range []int{1, 0} {
				setMode(mode)
				if !tryMetalDenseDecodeOutput(r.config, r.standard, cache, buffer, tokens[pos], pos, &logits[mode]) {
					t.Fatal("dense logits unavailable:", MetalError())
				}
			}
			maxRelative = max(maxRelative, checkAttentionRelativeL2(t, logits[1], logits[0]))
		}
		savings = append(savings, elapsed[0]-elapsed[1])
		samples = append(samples, map[string]any{"position": pos, "separate_ns": elapsed[0].Nanoseconds(), optimized: elapsed[1].Nanoseconds()})
	}
	if wideTiles && bitwise {
		t.Fatal("wide attention comparison did not observe a change in FP32 state")
	}
	result := map[string]any{
		"model": filepath.Base(path), "samples": samples, "bitwise_equal": bitwise, "max_relative_l2": maxRelative, "variant": axis,
		"prefill_tokens":     depth,
		"separate_median_ns": specABDuration(timings[0]).Nanoseconds(), axis + "_median_ns": specABDuration(timings[1]).Nanoseconds(),
		"paired_saving_median_ns": specABDuration(savings).Nanoseconds(),
		"borrowed_weight_bytes":   buffer.metalDense.borrowedWeightBytes, "copied_weight_bytes": buffer.metalDense.copiedWeightBytes,
	}
	if wideTiles {
		// The A/B timing overwrites the same position in both modes. Also
		// follow each mode's own predictions and KV suffix for a full sequence.
		var sequence [2][]uint32
		for mode := range sequence {
			setMode(mode)
			token := tokens[depth]
			recent := recentTokenWindowInto(nil, tokens[:depth])
			for pos := depth; pos < depth+steps; pos++ {
				recent = append(recent, token)
				recent = recent[max(0, len(recent)-repeatPenaltyWindow):]
				next, ok := tryMetalDenseGreedy(r.config, r.standard, cache, buffer, token, pos, recent, 1.1)
				if !ok {
					t.Fatal("autoregressive dense decode declined:", MetalError())
				}
				sequence[mode] = append(sequence[mode], next)
				token = next
			}
		}
		if !slices.Equal(sequence[0], sequence[1]) {
			t.Fatalf("autoregressive tokens differ: %v vs %v", sequence[0], sequence[1])
		}
		result["autoregressive_matches"] = len(sequence[0])
	}
	raw, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println("METAL_ATTENTION_JSON " + string(raw))
}

func checkAttentionRelativeL2(t *testing.T, got, want []float32) float64 {
	t.Helper()
	if len(got) != len(want) || len(want) == 0 {
		t.Fatal("different attention result lengths")
	}
	var diff, norm float64
	for i, v := range want {
		if !finite32(got[i]) || !finite32(v) {
			t.Fatal("nonfinite attention result")
		}
		d := float64(got[i]) - float64(v)
		diff += d * d
		norm += float64(v) * float64(v)
	}
	relative := math.Sqrt(diff / max(norm, 1e-30))
	if relative > 1e-4 {
		t.Fatalf("relative attention L2 error %g exceeds %g", relative, 1e-4)
	}
	return relative
}
