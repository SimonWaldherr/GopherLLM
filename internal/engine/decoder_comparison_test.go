//go:build darwin || linux

package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestDecoderComparison is the GopherLLM side of benchmarks/metal/compare-decoders.py.
// Each decode step consumes a recorded input ID independently of the prediction.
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
	useMetal := os.Getenv("GOPHERLLM_COMPARE_METAL") == "1"
	if useMetal && !MetalAvailable() {
		t.Fatalf("Metal unavailable: %s", MetalError())
	}
	ids, err := os.ReadFile(os.Getenv("GOPHERLLM_COMPARE_IDS"))
	if err != nil {
		t.Fatal(err)
	}
	fields := strings.Fields(string(ids))
	if len(fields) != prompt+decode {
		t.Fatalf("got %d input IDs, want %d", len(fields), prompt+decode)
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
		started = time.Now()
		predictions[0], err = comparisonPrefill(r, cache, buf, tokens[:prompt], greedy, &logits)
		prefill := time.Since(started)
		if err != nil {
			t.Fatal(err)
		}
		residentPrefill, residentDecode := 0, 0
		layerBatched, moeBatched := 0, 0
		if cache.inkling != nil {
			residentPrefill = cache.inkling.decode.prefilled()
			layerBatched = cache.inkling.decode.layerBatched()
			moeBatched = cache.inkling.decode.moeBatched()
		}
		started = time.Now()
		for i, token := range tokens[prompt:] {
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
		}
		elapsed := time.Since(started)
		releaseInklingDecode(cache)
		releaseTransientMetalCache(buf, cache, r.workspaceCache)
		comparisonRecord(t, map[string]any{
			"phase": "sample", "rep": rep, "prefill_ns": prefill.Nanoseconds(), "decode_ns": elapsed.Nanoseconds(),
			"predictions": predictions, "cpu_kv_bytes": kvCacheStorageBytes(cache), "kv_format": [...]string{"f32", "f16", "q8_0"}[cache.kvFormat()],
			"inkling_resident_prefill_tokens": residentPrefill, "inkling_resident_decode_tokens": residentDecode,
			"inkling_layer_batched_tokens": layerBatched, "inkling_moe_batched_tokens": moeBatched,
		})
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
	case r.kind == loadedInkling:
		err = r.prefillInklingAt(ctx, cache, buf, tokens, 0, output)
	case r.canBatchPrefill() || r.canBatchNativeGemma4():
		err = r.prefillBatchedAt(ctx, cache, buf, tokens, 0, output)
	default:
		for pos, token := range tokens {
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
	data, err := json.Marshal(record)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println("COMPARE_JSON " + string(data))
}
