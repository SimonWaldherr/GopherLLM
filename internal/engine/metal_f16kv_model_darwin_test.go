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
	"strings"
	"testing"
	"time"
)

// TestMetalMinistralF16KV compares decode steps on one mapped checkpoint with
// independent, warmed resident caches. Loading, prefill and numerical checks
// stay outside the per-token timings. Set GOPHERLLM_MINISTRAL_F16_KV_POLICY_AB=1
// to select both caches through the normal generation workspace policy.
func TestMetalMinistralF16KV(t *testing.T) {
	const env = "GOPHERLLM_MINISTRAL_F16_KV_"
	path := os.Getenv(env + "MODEL")
	if path == "" {
		t.Skip("set " + env + "MODEL to a local Ministral GGUF")
	}
	parameter := func(name string, fallback, low, high int) int {
		t.Helper()
		value := os.Getenv(env + name)
		if value == "" {
			return fallback
		}
		n, err := strconv.Atoi(value)
		if err != nil || n < low || n > high {
			t.Fatalf("%s%s must be within %d..%d", env, name, low, high)
		}
		return n
	}
	depth := parameter("CONTEXT", 8192, 32, 16383)
	steps := parameter("STEPS", 32, 2, 128)
	policyAB := os.Getenv(env+"POLICY_AB") == "1"
	if depth+steps > 16384 {
		t.Fatal("prompt and decode must fit the resident decoder's 16384-position limit")
	}
	if !MetalAvailable() {
		t.Fatal(MetalError())
	}
	setPerformanceThreads(t, 8)
	t.Setenv("GOPHERLLM_METAL_DENSE_SHARED_KV", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_F16_KV", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_PREFILL", "1")
	t.Setenv("GOPHERLLM_METAL_WHOLE_PREFILL", "1")
	if policyAB {
		// The candidate must come from the requested auto policy, even if the
		// test process started with a forced FP16 or Q8 cache.
		previousF16, previousI8 := useF16KVCache.Swap(false), useI8KVCache.Swap(false)
		t.Cleanup(func() {
			useF16KVCache.Store(previousF16)
			useI8KVCache.Store(previousI8)
		})
	}
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, Prefault: MmapPrefaultNone, LogWriter: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	c := r.config
	if r.kind != loadedStandard || (r.arch != "mistral3" && r.arch != "ministral") || !r.IsMapped() {
		t.Fatal("requires a mapped standard Ministral checkpoint")
	}
	if depth+steps > c.MaxSeqLen {
		t.Fatal("prompt and decode exceed the model context")
	}
	text := "Maps of the coast record a city's history. A traveller can follow the river from its source to the sea. " +
		"Der Weg durch die Stadt führt vom Bahnhof über den Marktplatz bis zum Hafen. " +
		"Un carnet permet de noter la date, la météo et les observations de chaque voyage. "
	pieces := r.tok.EncodeWithoutBOS(strings.Repeat(text, 4))
	if len(pieces) == 0 {
		t.Fatal("fixture text encoded to no tokens")
	}
	tokens := make([]uint32, depth+steps)
	for i := 0; i < len(tokens); {
		i += copy(tokens[i:], pieces)
	}
	if r.tok.AddBOS {
		tokens[0] = r.tok.BOSID
	}
	kDim, vDim, head, kvHeads, value := r.cacheDims()
	type candidate struct {
		cache   *KVCache
		buf     *DecodeBuffer
		times   []time.Duration
		logits  []float32
		greedy  []uint32
		rollout []uint32
		prefill time.Duration
	}
	var cases [2]candidate
	names := [2]string{"f32", "f16"}
	formats := [2]kvFormat{kvF32, kvF16}
	policies := [2]string{"0", "auto"}
	if !policyAB {
		cases[0].cache = NewKVCache(c.NLayers, kDim, vDim, len(tokens))
		cases[1].cache = NewKVCacheF16(c.NLayers, kDim, vDim, len(tokens))
	}
	const penalty float32 = 1.1
	greedy := func(mode, pos int, token uint32, recent []uint32) uint32 {
		target := &cases[mode]
		next, ok := tryMetalDenseGreedy(c, r.standard, target.cache, target.buf, token, pos, recent, penalty)
		if !ok {
			t.Fatalf("%s resident greedy decode declined at position %d: %s", names[mode], pos, MetalError())
		}
		return next
	}
	recentAt := func(pos int) []uint32 { return tokens[max(0, pos+1-repeatPenaltyWindow) : pos+1] }
	for i := range cases {
		target := &cases[i]
		if policyAB {
			t.Setenv("GOPHERLLM_KV_F16", policies[i])
			target.cache, target.buf = r.generationWorkspace(len(tokens))
			// Transfer ownership to this trial so the next workspace call
			// allocates independent scratch with the same mapped weights.
			r.workspaceCache, r.workspaceBuf = nil, nil
			if got := target.cache.kvFormat(); got != formats[i] {
				t.Fatalf("GOPHERLLM_KV_F16=%s selected KV format %d, want %s", policies[i], got, names[i])
			}
		} else {
			target.buf = NewDecodeBuffer(c, head, kvHeads, value)
			target.buf.metalMapping = r.metalMapping
		}
		t.Cleanup(func() {
			if target.buf.metalDense != nil {
				target.buf.metalDense.close()
			}
		})
		target.times = make([]time.Duration, steps)
		target.greedy = make([]uint32, steps)
		target.rollout = make([]uint32, steps)
		start := time.Now()
		if err := r.prefillBatchedAt(context.Background(), target.cache, target.buf, tokens[:depth], 0, &target.logits); err != nil {
			t.Fatal(err)
		}
		target.prefill = time.Since(start)
		state := target.buf.metalDense
		if state == nil || state.cache != target.cache || state.format != target.cache.kvFormat() || state.decoder.PrefillScratchBytes() == 0 || state.copiedWeightBytes != 0 {
			t.Fatalf("%s did not prefill in a resident decoder with mapped weights", names[i])
		}
		for layer := range c.NLayers {
			if state.sharedK[layer] == nil || state.sharedV[layer] == nil {
				t.Fatalf("%s layer %d does not have shared resident KV storage", names[i], layer)
			}
		}
	}
	logitErrors := func(pos int) (relative, absolute float64) {
		t.Helper()
		if len(cases[0].logits) != c.VocabSize || len(cases[1].logits) != c.VocabSize {
			t.Fatalf("invalid logit length at position %d", pos)
		}
		var squaredDiff, squaredNorm float64
		for j, a := range cases[0].logits {
			b := cases[1].logits[j]
			if !finite32(a) || !finite32(b) {
				t.Fatalf("non-finite logits at position %d and vocabulary ID %d", pos, j)
			}
			diff := float64(a) - float64(b)
			absolute = max(absolute, math.Abs(diff))
			squaredDiff += diff * diff
			squaredNorm += float64(a) * float64(a)
		}
		return math.Sqrt(squaredDiff / max(squaredNorm, 1e-30)), absolute
	}
	prefillRelative, prefillAbsolute := logitErrors(depth - 1)
	for i := range cases {
		applyRepeatPenalty(cases[i].logits, recentAt(depth-1), penalty)
		cases[i].rollout[0] = argmaxFiniteToken(cases[i].logits)
	}
	for _, mode := range []int{0, 1, 1, 0} {
		greedy(mode, depth, tokens[depth], recentAt(depth))
	}
	for step := range steps {
		pos := depth + step
		first := step % 2
		recent := recentAt(pos)
		for _, mode := range [2]int{first, 1 - first} {
			start := time.Now()
			next := greedy(mode, pos, tokens[pos], recent)
			cases[mode].times[step] = time.Since(start)
			cases[mode].greedy[step] = next
		}
	}
	var maxRelative, maxAbsolute float64
	var matched int
	for step := range steps {
		pos := depth + step
		for mode := range cases {
			target := &cases[mode]
			if !tryMetalDenseDecodeOutput(c, r.standard, target.cache, target.buf, tokens[pos], pos, &target.logits) {
				t.Fatalf("%s resident logits declined at position %d: %s", names[mode], pos, MetalError())
			}
			finishLogits(c, r.standard, &target.logits)
		}
		relative, absolute := logitErrors(pos)
		maxRelative, maxAbsolute = max(maxRelative, relative), max(maxAbsolute, absolute)
		for mode := range cases {
			applyRepeatPenalty(cases[mode].logits, recentAt(pos), penalty)
			if next := argmaxFiniteToken(cases[mode].logits); next != cases[mode].greedy[step] {
				t.Fatalf("%s GPU greedy token differs from materialized logits at position %d", names[mode], pos)
			}
		}
		if cases[0].greedy[step] == cases[1].greedy[step] {
			matched++
		}
	}
	for mode := range cases {
		// Rewrite only the suffix, leaving the warmed prompt intact. Give each
		// dtype its own greedy inputs, including any divergence in predictions.
		token := cases[mode].rollout[0]
		recent := recentTokenWindowInto(nil, tokens[:depth])
		for step := 1; step < steps; step++ {
			recent = append(recent, token)
			recent = recent[max(0, len(recent)-repeatPenaltyWindow):]
			token = greedy(mode, depth+step-1, token, recent)
			cases[mode].rollout[step] = token
		}
	}
	common := 0
	for common < steps && cases[0].rollout[common] == cases[1].rollout[common] {
		common++
	}
	variants := make(map[string]any, len(cases))
	for i, target := range cases {
		sorted := slices.Clone(target.times)
		slices.Sort(sorted)
		metrics := map[string]any{
			"kv_payload_bytes": kvCacheStorageBytes(target.cache), "median_ns": specABDuration(target.times).Nanoseconds(),
			"p95_ns": sorted[(95*steps+99)/100-1].Nanoseconds(), "sample_ns": target.times, "prefill_ns": target.prefill.Nanoseconds(),
			"autoregressive_tokens": target.rollout,
		}
		if policyAB {
			metrics["kv_f16_setting"] = policies[i]
		}
		variants[names[i]] = metrics
	}
	report := map[string]any{
		"model": filepath.Base(path), "threads": 8, "prefill_tokens": depth, "decode_steps": steps, "variants": variants,
		"matched_prefix_top1": matched, "autoregressive_common_prefix": common, "max_relative_l2": maxRelative, "max_absolute_error": maxAbsolute,
		"prefill_last_relative_l2": prefillRelative, "prefill_last_max_absolute_error": prefillAbsolute,
	}
	label := "MINISTRAL_METAL_F16_KV_JSON"
	if policyAB {
		label = "MINISTRAL_METAL_F16_KV_POLICY_JSON"
		report["comparison"] = "generation_workspace_kv_policy"
	}
	raw, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println(label + " " + string(raw))
	if max(maxRelative, prefillRelative) > 0.002 {
		t.Fatalf("FP16 KV drift too large: decode relative L2 = %g, prefill relative L2 = %g", maxRelative, prefillRelative)
	}
}
