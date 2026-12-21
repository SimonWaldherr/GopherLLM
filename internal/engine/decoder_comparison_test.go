//go:build darwin || linux

package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/SimonWaldherr/GopherLLM/internal/benchmetrics"
)

// TestDecoderComparison is the GopherLLM side of benchmarks/metal/compare-decoders.py.
// By default decode consumes recorded IDs. Autoregressive runs feed each
// model its own predictions for the requested number of steps.
func TestDecoderComparison(t *testing.T) {
	path := os.Getenv("GOPHERLLM_COMPARE_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_COMPARE_MODEL to run the fixed-workload decoder comparison")
	}
	integer := func(name string) int {
		t.Helper()
		n, err := strconv.Atoi(os.Getenv("GOPHERLLM_COMPARE_" + name))
		if err != nil || n <= 0 {
			t.Fatalf("invalid GOPHERLLM_COMPARE_%s", name)
		}
		return n
	}
	threads, runs := integer("THREADS"), integer("RUNS")
	prompt, decode, contextLen := integer("PROMPT"), integer("DECODE"), integer("CONTEXT")
	if decode > contextLen || prompt > contextLen-decode {
		t.Fatal("prompt and decode exceed comparison context")
	}
	setPerformanceThreads(t, threads)
	switch format := os.Getenv("GOPHERLLM_COMPARE_KV_FORMAT"); format {
	case "f32":
		t.Setenv("GOPHERLLM_KV_I8", "0")
		t.Setenv("GOPHERLLM_KV_F16", "0")
	case "f16":
		t.Setenv("GOPHERLLM_KV_I8", "0")
		t.Setenv("GOPHERLLM_KV_F16", "1")
	case "":
	default:
		t.Fatalf("invalid comparison KV format %q", format)
	}
	useMetal := os.Getenv("GOPHERLLM_COMPARE_METAL") == "1"
	if useMetal && !MetalAvailable() {
		t.Fatalf("Metal unavailable: %s", MetalError())
	}
	ids, err := os.ReadFile(os.Getenv("GOPHERLLM_COMPARE_IDS"))
	if err != nil {
		t.Fatal(err)
	}
	fields := strings.Fields(string(ids))
	generate := os.Getenv("GOPHERLLM_COMPARE_AUTOREGRESSIVE") == "1"
	required := prompt + decode
	if generate {
		required = prompt
	}
	if len(fields) != required {
		t.Fatalf("got %d input IDs, want %d", len(fields), required)
	}
	started := time.Now()
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: useMetal, Prefault: MmapPrefaultCore, LogWriter: os.Stderr})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	comparisonRecord(t, map[string]any{"phase": "setup", "ns": time.Since(started).Nanoseconds(), "arch": r.config.Arch, "mmap": r.IsMapped()})
	if contextLen > r.config.MaxSeqLen || r.kind == loadedBERT {
		t.Fatal("checkpoint cannot run the requested decoder context")
	}
	tokens := make([]uint32, len(fields))
	for i, s := range fields {
		id, err := strconv.ParseUint(s, 10, 32)
		if err != nil || id >= uint64(r.config.VocabSize) {
			t.Fatalf("invalid ID %q at position %d, vocabulary %d", s, i, r.config.VocabSize)
		}
		tokens[i] = uint32(id)
	}
	greedy := os.Getenv("GOPHERLLM_COMPARE_LOGITS") != "1"
	ctx := context.Background()
	for rep := range runs {
		cache, buf := r.generationWorkspace(contextLen)
		logits := buf.Logits[:0]
		predictions := make([]uint32, 1+decode)
		var expertBefore qwen4ExpertCacheStats
		if hot := r.qwen4.expertCache; hot != nil {
			expertBefore = hot.stats
		}
		var beforeHits, beforeMisses uint64
		if q := cache.qwen4; q != nil {
			beforeHits, beforeMisses = q.ple.hits, q.ple.misses
		}
		started = time.Now()
		predictions[0], err = comparisonPrefill(r, cache, buf, tokens[:prompt], greedy, &logits)
		if err != nil {
			t.Fatal(err)
		}
		if r.kind == loadedQwen4 {
			r.prepareQwen4GPUDecode(cache)
		}
		prefill := time.Since(started)
		residentPrefill, residentDecode := 0, 0
		layerBatched, moeBatched := 0, 0
		if cache.inkling != nil {
			residentPrefill = cache.inkling.decode.prefilled()
			layerBatched = cache.inkling.decode.layerBatched()
			moeBatched = cache.inkling.decode.moeBatched()
		}
		stepTimes := make([]time.Duration, decode)
		started = time.Now()
		stepStarted := started
		for i := range decode {
			token := predictions[i]
			if !generate {
				token = tokens[prompt+i]
			}
			var chosen uint32
			var selected bool
			if r.kind == loadedInkling {
				var resident bool
				if greedy {
					chosen, selected, resident, err = r.forwardInklingGreedyContext(ctx, cache, buf, token, prompt+i, nil, 1, &logits)
				} else {
					resident, err = r.forwardInklingTokenContext(ctx, cache, buf, token, prompt+i, &logits)
				}
				if err != nil {
					t.Fatal(err)
				}
				if resident {
					residentDecode++
				}
			} else if greedy {
				chosen, selected = r.forwardGreedyToken(cache, buf, token, prompt+i, nil, 1, &logits)
			} else {
				r.forwardTokenInto(cache, buf, token, prompt+i, &logits)
			}
			if !selected {
				chosen, err = comparisonArgmax(logits)
				if err != nil {
					t.Fatal(err)
				}
			}
			predictions[i+1] = chosen
			finished := time.Now()
			stepTimes[i] = finished.Sub(stepStarted)
			stepStarted = finished
		}
		elapsed := time.Since(started)
		slices.Sort(stepTimes)
		releaseInklingDecode(cache)
		resident := buf.metalDense != nil
		record := map[string]any{
			"phase": "sample", "rep": rep, "prefill_ns": prefill.Nanoseconds(), "decode_ns": elapsed.Nanoseconds(),
			"decode_step_p95_ns": stepTimes[(95*len(stepTimes)+99)/100-1].Nanoseconds(),
			"predictions":        predictions, "cpu_kv_bytes": kvCacheStorageBytes(cache), "kv_format": [...]string{"f32", "f16", "q8_0"}[cache.kvFormat()],
			"metal_dense_resident":            resident,
			"inkling_resident_prefill_tokens": residentPrefill, "inkling_resident_decode_tokens": residentDecode,
			"inkling_layer_batched_tokens": layerBatched, "inkling_moe_batched_tokens": moeBatched,
		}
		if useMetal {
			if bytes := benchmetrics.MetalAllocatedBytes(); bytes != 0 {
				record["metal_allocated_bytes"] = bytes
			}
		}
		releaseTransientMetalCache(buf, cache, r.workspaceCache)
		if hot := r.qwen4.expertCache; hot != nil {
			s := hot.stats
			record["qwen4_expert_cache_hits"], record["qwen4_expert_cache_misses"] = s.hits-expertBefore.hits, s.misses-expertBefore.misses
			record["qwen4_expert_cache_admissions"], record["qwen4_expert_cache_evictions"] = s.admissions-expertBefore.admissions, s.evictions-expertBefore.evictions
			record["qwen4_expert_cache_copied_bytes"] = s.copiedBytes - expertBefore.copiedBytes
			record["qwen4_expert_cache_allocated_bytes"], record["qwen4_expert_cache_reserved_bytes"] = s.allocatedBytes, hot.reservedBytes
		}
		if q := cache.qwen4; q != nil {
			record["qwen4_resident_decode_tokens"] = q.device.count()
			record["qwen4_resident_prefill_tokens"] = q.device.prefilled()
			record["qwen4_metal_prefill_input_batches"] = buf.qwen4.prefill.metalInputBatches
			record["qwen4_metal_prefill_output_batches"] = buf.qwen4.prefill.metalOutputBatches
			q.device.benchmarkStats(record)
			if useMetal && os.Getenv("GOPHERLLM_QWEN4_RESIDENT") == "1" && q.device.count() != decode {
				t.Errorf("Qwen4 resident decoder ran %d of %d decode steps", q.device.count(), decode)
			}
			if useMetal && os.Getenv("GOPHERLLM_QWEN4_RESIDENT") == "1" && os.Getenv("GOPHERLLM_QWEN4_GPU_PREFILL") == "1" &&
				q.device.prefilled() != prompt {
				t.Errorf("Qwen4 resident graph prefilled %d of %d tokens", q.device.prefilled(), prompt)
			}
			if r.qwen4.qsa.CacheF16 {
				record["kv_format"] = "f16"
			}
			record["qwen4_recurrent_bytes"] = q.delta.bytes()
			if r.qwen4.ple.enabled() {
				hits, misses := q.ple.hits-beforeHits, q.ple.misses-beforeMisses
				record["qwen4_ple_hits"], record["qwen4_ple_misses"] = hits, misses
				if hits+misses != 0 {
					record["qwen4_ple_hit_rate"] = float64(hits) / float64(hits+misses)
				}
			}
		}
		comparisonRecord(t, record)
	}
}

func comparisonPrefill(r *Runner, cache *KVCache, buf *DecodeBuffer, tokens []uint32, greedy bool, logits *[]float32) (uint32, error) {
	var output *[]float32
	if !greedy {
		output = logits
	}
	ctx := context.Background()
	var err error
	switch {
	case r.canBatchQwen35Metal(cache) || r.canBatchQwen35():
		err = r.prefillQwen35At(ctx, cache, buf, tokens, 0, output)
	case r.kind == loadedNemoChonk:
		err = r.prefillNemo(ctx, cache, buf, tokens, 0, output)
	case r.kind == loadedInkling:
		err = r.prefillInklingAt(ctx, cache, buf, tokens, 0, output)
	case r.kind == loadedQwen4:
		token, resident, prefillErr := r.tryQwen4ResidentPrefill(ctx, cache, buf, tokens, nil, 1, output)
		if prefillErr != nil {
			return 0, prefillErr
		}
		if resident {
			if greedy {
				return token, nil
			}
			return comparisonArgmax(*logits)
		}
		err = r.prefillQwen4(ctx, cache, buf, tokens, output)
	case r.canBatchPrefill() || r.canBatchNativeGemma4():
		err = r.prefillBatchedAt(ctx, cache, buf, tokens, 0, output)
	default:
		for pos, token := range tokens {
			r.prefetchQwen4Prompt(cache, tokens, pos)
			if pos == len(tokens)-1 && !greedy {
				r.forwardTokenInto(cache, buf, token, pos, logits)
			} else {
				r.forwardPrefillToken(cache, buf, token, pos)
			}
		}
	}
	if err != nil {
		return 0, err
	}
	if greedy {
		if token, ok := r.greedyOutputToken(buf, nil, 1, logits); ok {
			return token, nil
		}
	}
	return comparisonArgmax(*logits)
}

func comparisonArgmax(logits []float32) (uint32, error) {
	if len(logits) != 0 {
		token := argmaxFiniteToken(logits)
		if finite32(logits[token]) {
			return token, nil
		}
	}
	return 0, fmt.Errorf("no finite logits")
}

func comparisonRecord(t *testing.T, record map[string]any) {
	t.Helper()
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		t.Fatal(err)
	}
	rss := usage.Maxrss
	if runtime.GOOS == "linux" {
		rss *= 1024
	}
	record["peak_rss_bytes"] = rss
	record["major_faults"] = usage.Majflt
	record["block_input_ops"] = usage.Inblock
	if bytes, ok := benchmetrics.DiskReadBytes(); ok {
		record["disk_read_bytes"] = bytes
	}
	data, err := json.Marshal(record)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println("COMPARE_JSON " + string(data))
}
