package engine

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"testing"
)

func qwen4MTPFixture(t *testing.T, engram bool) *Runner {
	t.Helper()
	r, err := RunnerFromGGUFBytes(tinyQwen4GGUF(t, 6))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	// Admission is request-local and deterministic; real loads use the OS
	// pressure probe, which is deliberately unavailable in some test sandboxes.
	r.qwen4.mtpMemoryNormal = func() bool { return true }
	if engram {
		c, w := r.config, &r.qwen4
		p := &w.ple
		*p = qwen4PLEWeights{
			layer: 0, modelDim: c.Dim, streams: w.streams,
			headsPerNGram: 2, rowDim: 2, rowBytes: 2, kernel: 3,
			eos: 6, multipliers: []uint64{3, 5},
			heads: []qwen4PLEHead{{size: 3}, {offset: 3, size: 5}},
			table: []byte{1, 2, 3, 4, 5, 6, 8, 7, 6, 5, 4, 3, 2, 1, 5, 3}, scale: 1,
			decodeRow: func(raw []byte, out []float32) {
				out[0], out[1] = float32(raw[0])/64, float32(raw[1])/128
			},
		}
		wide := c.Dim * w.streams
		p.key = Weight{F32: slices.Repeat([]float32{.5, -.25, .75, .125}, wide)}
		p.value = Weight{F32: slices.Repeat([]float32{.75, .125, -.5, .25}, c.Dim)}
		p.normKey, p.normQuery, p.normConv = make([]float32, wide), make([]float32, wide), make([]float32, wide)
		for i := range wide {
			p.normKey[i], p.normQuery[i], p.normConv[i] = 1, 1, 1
		}
		p.conv = slices.Repeat([]float32{.125, .25, -.0625}, wide)
	}
	return r
}

func qwen4MTPAdvance(r *Runner, cache *KVCache, b *DecodeBuffer, draft *qwen4DraftState, tokens []uint32, start int) {
	for i, token := range tokens {
		draft.step(r, token, start+i)
		r.forwardQwen4Body(cache, b, token, start+i)
		copy(draft.pending, b.qwen4.residual)
	}
}

func qwen4MTPRequireFloats(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s lengths %d/%d", name, len(got), len(want))
	}
	for i, v := range want {
		if !finite32(got[i]) || math.Abs(float64(got[i]-v)) > 2e-5*math.Max(1, math.Abs(float64(v))) {
			t.Fatalf("%s[%d]=%g, want %g", name, i, got[i], v)
		}
	}
}

func qwen4MTPRequireQSA(t *testing.T, cfg qwen4QSAConfig, got, want *qwen4QSACache) {
	t.Helper()
	if got.next != want.next {
		t.Fatalf("QSA boundary %d, want %d", got.next, want.next)
	}
	qwen4MTPRequireFloats(t, "unfinished index pool", got.tail, want.tail)
	width := 2 * cfg.KVHeads * cfg.HeadDim
	for pos := range want.next {
		if cfg.CacheF16 {
			if !slices.Equal(qwen4QSAReadRow(got.pages16, pos, width), qwen4QSAReadRow(want.pages16, pos, width)) {
				t.Fatalf("QSA F16 row %d differs", pos)
			}
		} else {
			qwen4MTPRequireFloats(t, "QSA K/V", qwen4QSAReadRow(got.pages, pos, width), qwen4QSAReadRow(want.pages, pos, width))
		}
	}
	if cfg.IndexPool != 0 {
		for pos := range want.next / cfg.IndexPool {
			qwen4MTPRequireFloats(t, "pooled index", qwen4QSAReadRow(got.indexPages, pos, cfg.IndexDim), qwen4QSAReadRow(want.indexPages, pos, cfg.IndexDim))
		}
	}
}

func qwen4MTPRequireBoundary(t *testing.T, r *Runner, gotCache, wantCache *KVCache, gotBuf, wantBuf *DecodeBuffer, gotDraft, wantDraft *qwen4DraftState) {
	t.Helper()
	g, w := gotCache.qwen4, wantCache.qwen4
	if g.next != w.next {
		t.Fatalf("target boundary %d, want %d", g.next, w.next)
	}
	qwen4MTPRequireFloats(t, "DeltaNet convolution", g.delta.Conv, w.delta.Conv)
	qwen4MTPRequireFloats(t, "DeltaNet state", g.delta.State, w.delta.State)
	qwen4MTPRequireFloats(t, "Engram convolution", g.ple.conv, w.ple.conv)
	if g.ple.tokens != w.ple.tokens || g.ple.tokenCount != w.ple.tokenCount || g.ple.convNext != w.ple.convNext || g.ple.convCount != w.ple.convCount {
		t.Fatal("Engram token/convolution boundary differs")
	}
	for i := range g.qsa {
		qwen4MTPRequireQSA(t, r.qwen4.qsa, &g.qsa[i], &w.qsa[i])
	}
	qwen4MTPRequireQSA(t, r.qwen4.qsa, &gotDraft.attention, &wantDraft.attention)
	qwen4MTPRequireFloats(t, "target residual", gotBuf.qwen4.residual, wantBuf.qwen4.residual)
	qwen4MTPRequireFloats(t, "target head", gotBuf.XN, wantBuf.XN)
	qwen4MTPRequireFloats(t, "draft target boundary", gotDraft.pending, wantDraft.pending)
}

func TestQwen4MTPBlockStatesAndRollback(t *testing.T) {
	for _, f16 := range []bool{false, true} {
		for _, start := range []int{1, 3, 61} {
			for _, keep := range []int{0, 1, 2, 4, 8} {
				t.Run(fmt.Sprintf("F16=%t/start=%d/keep=%d", f16, start, keep), func(t *testing.T) {
					r := qwen4MTPFixture(t, true)
					r.qwen4.qsa.CacheF16 = f16
					prefix := slices.Repeat([]uint32{3, 5, 6, 8, 7}, (start+4)/5)[:start]
					gotCache, wantCache := &KVCache{MaxLen: 128, qwen4DeviceDisabled: true}, &KVCache{MaxLen: 128, qwen4DeviceDisabled: true}
					gotBuf, wantBuf := new(DecodeBuffer), new(DecodeBuffer)
					gotDraft, wantDraft := new(qwen4DraftState), new(qwen4DraftState)
					qwen4MTPAdvance(r, gotCache, gotBuf, gotDraft, prefix, 0)
					qwen4MTPAdvance(r, wantCache, wantBuf, wantDraft, prefix, 0)
					drafts, err := gotDraft.propose(t.Context(), r, 5, start, 7, prefix, 1.1)
					if err != nil {
						t.Fatal(err)
					}
					// Use a complete controlled block to exercise every rollback
					// boundary even if the untrained fixture predicts an early EOS.
					inputs := []uint32{5, 8, 7, 3, 6, 5, 8, 7}
					_ = drafts
					if err := gotDraft.prepareBlock(t.Context(), r, gotCache, gotBuf, inputs[0], start, inputs[1:], append(slices.Clone(prefix), inputs[0]), 1.1); err != nil {
						t.Fatal(err)
					}
					// Every head is compared on the identical input and repetition
					// history, independently of whether that candidate is accepted.
					serialCache, serialBuf := &KVCache{MaxLen: 128}, new(DecodeBuffer)
					serialDraft := new(qwen4DraftState)
					qwen4MTPAdvance(r, serialCache, serialBuf, serialDraft, prefix, 0)
					recent := recentTokenWindowInto(nil, prefix)
					for i, token := range inputs {
						recent = recentTokenWindowInto(recent, append(slices.Clone(recent), token))
						r.forwardQwen4Body(serialCache, serialBuf, token, start+i)
						var logits []float32
						ProjectLogitsInto(r.config, ModelWeights{Output: r.qwen4.output}, serialBuf, &logits)
						applyRepeatPenalty(logits, recent, 1.1)
						if want := argmaxFiniteToken(logits); gotDraft.block.predictions[i] != want {
							t.Fatalf("row %d argmax %d, want %d", i, gotDraft.block.predictions[i], want)
						}
						qwen4MTPRequireFloats(t, "per-position hidden", gotDraft.block.hidden[i], serialBuf.XN)
					}
					if keep == 0 {
						gotDraft.abortBlock(gotCache, gotBuf)
					} else if err := gotDraft.finishBlock(t.Context(), r, gotCache, gotBuf, keep); err != nil {
						t.Fatal(err)
					}
					qwen4MTPAdvance(r, wantCache, wantBuf, wantDraft, inputs[:keep], start)
					qwen4MTPRequireBoundary(t, r, gotCache, wantCache, gotBuf, wantBuf, gotDraft, wantDraft)
					// New decoding must overwrite abandoned rows and partial pools.
					qwen4MTPAdvance(r, gotCache, gotBuf, gotDraft, []uint32{6, 3, 5}, start+keep)
					qwen4MTPAdvance(r, wantCache, wantBuf, wantDraft, []uint32{6, 3, 5}, start+keep)
					qwen4MTPRequireBoundary(t, r, gotCache, wantCache, gotBuf, wantBuf, gotDraft, wantDraft)
				})
			}
		}
	}
}

func TestQwen4MTPPrefillAndCancellation(t *testing.T) {
	r := qwen4MTPFixture(t, true)
	prompt := slices.Repeat([]uint32{3, 5, 6, 3, 8, 7}, 6)
	gotCache, wantCache := &KVCache{MaxLen: 128}, &KVCache{MaxLen: 128}
	gotBuf, wantBuf := new(DecodeBuffer), new(DecodeBuffer)
	gotDraft, wantDraft := new(qwen4DraftState), new(qwen4DraftState)
	if err := r.prefillQwen4Draft(t.Context(), gotCache, gotBuf, gotDraft, prompt, nil); err != nil {
		t.Fatal(err)
	}
	qwen4MTPAdvance(r, wantCache, wantBuf, wantDraft, prompt, 0)
	qwen4MTPRequireBoundary(t, r, gotCache, wantCache, gotBuf, wantBuf, gotDraft, wantDraft)
	if !r.canVerifyQwen4Block(gotCache, gotBuf, gotDraft) {
		t.Fatal("loaded fixture budget rejected a bounded checkpoint")
	}
	ctx, cancel := context.WithCancel(t.Context())
	drafts, err := gotDraft.propose(ctx, r, 5, len(prompt), 3, prompt, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := gotDraft.prepareBlock(ctx, r, gotCache, gotBuf, 5, len(prompt), drafts, append(slices.Clone(prompt), 5), 1); err != nil {
		t.Fatal(err)
	}
	cancel()
	if err := gotDraft.finishBlock(ctx, r, gotCache, gotBuf, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled commit = %v", err)
	}
	qwen4MTPRequireBoundary(t, r, gotCache, wantCache, gotBuf, wantBuf, gotDraft, wantDraft)
}

func TestQwen4MTPAdmission(t *testing.T) {
	r := qwen4MTPFixture(t, false)
	cache, b, draft := &KVCache{MaxLen: 128}, new(DecodeBuffer), new(qwen4DraftState)
	qwen4MTPAdvance(r, cache, b, draft, []uint32{3, 5, 6}, 0)
	if r.qwen4.cacheBudget <= 0 || !r.canVerifyQwen4Block(cache, b, draft) {
		t.Fatal("model cache budget was not retained for NextN admission")
	}
	r.qwen4.mtpMemoryNormal = func() bool { return false }
	if r.canVerifyQwen4Block(cache, b, draft) {
		t.Fatal("memory pressure allowed an extra recurrent checkpoint")
	}
	r.qwen4.mtpMemoryNormal = func() bool { return true }
	budget := r.qwen4.cacheBudget
	r.qwen4.cacheBudget = qwen4CheckpointBytes(cache.qwen4, b, draft)
	if r.canVerifyQwen4Block(cache, b, draft) {
		t.Fatal("checkpoint escaped the loaded model cache budget")
	}
	r.qwen4.cacheBudget = budget
	r.outOfCore = true
	if r.canVerifyQwen4Block(cache, b, draft) {
		t.Fatal("out-of-core request entered the chunked verifier")
	}
	r.outOfCore = false
	t.Setenv("GOPHERLLM_NO_BLOCK_VERIFY", "1")
	if r.canVerifyQwen4Block(cache, b, draft) {
		t.Fatal("disabled block verifier remained eligible")
	}
}

func TestQwen4MTPRuntimeGreedyParity(t *testing.T) {
	for _, penalty := range []float32{1, 1.1} {
		for _, maxTokens := range []int{1, 2, 4, 12} {
			r := qwen4MTPFixture(t, true)
			opts := DefaultGenerationOptions()
			opts.SystemPrompt, opts.MaxTokens, opts.Sampler.Temperature, opts.Sampler.RepeatPenalty = "", maxTokens, 0, penalty
			want, err := r.Generate("hello", opts)
			if err != nil {
				t.Fatal(err)
			}
			for _, count := range []int{1, 2, 3, 7} {
				opts.MTPDraftTokens = count
				got, err := r.Generate("hello", opts)
				if err != nil {
					t.Fatal(err)
				}
				speculativeRequireSameResult(t, got, want)
			}
		}
	}
}

func TestQwen4MTPRuntimeAcceptedStopAndCancel(t *testing.T) {
	for _, mode := range []string{"length", "stop", "callback", "context"} {
		r := qwen4MTPFixture(t, true)
		clear(r.qwen4.output.F32) // Both target and NextN always choose token0.
		r.tok.Vocab[0] = "a"
		opts := DefaultGenerationOptions()
		opts.SystemPrompt, opts.MaxTokens, opts.Sampler.Temperature, opts.Sampler.RepeatPenalty = "", 12, 0, 1
		if mode == "stop" {
			opts.StopSequences = []string{"aaaa"}
		}
		var results [2]GenerationResult
		var returned [2]error
		for i := range 2 {
			opts.MTPDraftTokens = i * 7
			ctx, cancel := context.WithCancel(t.Context())
			calls := 0
			results[i], returned[i] = r.GenerateChatStreamUntil([]ChatMessage{UserMessage("hello")}, opts.WithContext(ctx), func(string) bool {
				calls++
				if calls == 3 {
					if mode == "context" {
						cancel()
					}
					if mode == "callback" {
						return false
					}
				}
				return true
			})
			cancel()
		}
		speculativeRequireSameResult(t, results[1], results[0])
		if mode == "callback" && !errors.Is(returned[1], ErrGenerationCanceled) || mode == "context" && !errors.Is(returned[1], context.Canceled) {
			t.Fatalf("mode %s returned %v", mode, returned)
		}
		if results[1].Stats.Speculation == nil || results[1].Stats.Speculation.Blocks == 0 || results[1].Stats.Speculation.AcceptedTokens == 0 {
			t.Fatalf("mode %s did not exercise accepted speculative output: %+v", mode, results[1].Stats.Speculation)
		}
	}
}

func TestQwen4MTPRuntimeBacksOffRepeatedMisses(t *testing.T) {
	r := qwen4MTPFixture(t, true)
	// An all-zero draft mixer predicts token0; the normal target retains its
	// nontrivial vocabulary head and recurrent graph.
	clear(r.qwen4.draft.head.norm)
	opts := DefaultGenerationOptions()
	opts.SystemPrompt, opts.MaxTokens, opts.Sampler.Temperature, opts.Sampler.RepeatPenalty = "", 40, 0, 1
	want, err := r.Generate("hello", opts)
	if err != nil {
		t.Fatal(err)
	}
	opts.MTPDraftTokens = 7
	got, err := r.Generate("hello", opts)
	if err != nil {
		t.Fatal(err)
	}
	speculativeRequireSameResult(t, got, want)
	s := got.Stats.Speculation
	if s == nil || s.Blocks == 0 || s.AcceptedTokens != 0 || s.Blocks >= opts.MaxTokens/2 {
		t.Fatalf("repeated draft misses did not enter target-only intervals: %+v", s)
	}
}

func TestQwen4MTPPressureFallbackStaysTargetOnly(t *testing.T) {
	r := qwen4MTPFixture(t, true)
	clear(r.qwen4.output.F32)
	r.tok.Vocab[0] = "a"
	opts := DefaultGenerationOptions()
	opts.SystemPrompt, opts.MaxTokens, opts.Sampler.Temperature, opts.Sampler.RepeatPenalty = "", 12, 0, 1
	want, err := r.Generate("hello", opts)
	if err != nil {
		t.Fatal(err)
	}
	checks := 0
	r.qwen4.mtpMemoryNormal = func() bool {
		checks++
		return checks != 3 // Calibrate, accept one block, then lose admission.
	}
	opts.MTPDraftTokens = 3
	got, err := r.Generate("hello", opts)
	if err != nil {
		t.Fatal(err)
	}
	speculativeRequireSameResult(t, got, want)
	if checks != 3 || got.Stats.Speculation == nil || got.Stats.Speculation.Blocks != 1 || got.Stats.Speculation.DraftedTokens != 3 {
		t.Fatalf("pressure fallback resumed drafting: checks=%d stats=%+v", checks, got.Stats.Speculation)
	}
}

func TestQwen4MTPValidationAndFallback(t *testing.T) {
	r := qwen4MTPFixture(t, false)
	opts := DefaultGenerationOptions()
	opts.Sampler.Temperature = 0
	for _, count := range []int{1, 2, 3, 7} {
		opts.MTPDraftTokens = count
		if got, err := r.mtpDraftTokenCount(opts); err != nil || got != count {
			t.Fatalf("MTP%d validation = %d, %v", count, got, err)
		}
	}
	for _, count := range []int{-1, 8, 32} {
		opts.MTPDraftTokens = count
		if _, err := r.mtpDraftTokenCount(opts); err == nil {
			t.Fatalf("unsupported Qwen4 MTP%d accepted", count)
		}
	}
	opts.MTPDraftTokens, opts.Sampler.Temperature, opts.Sampler.TopK = 3, .7, 40
	if _, err := r.mtpDraftTokenCount(opts); err == nil {
		t.Fatal("stochastic Qwen4 NextN accepted without a correction sampler")
	}
	opts.Sampler.TopK = 1
	if _, err := r.mtpDraftTokenCount(opts); err != nil {
		t.Fatal(err)
	}
	opts.SystemPrompt, opts.MaxTokens = "", 12
	opts.MTPDraftTokens = 0
	want, err := r.Generate("hello", opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPHERLLM_NO_BLOCK_VERIFY", "1")
	opts.MTPDraftTokens = 3
	got, err := r.Generate("hello", opts)
	if err != nil {
		t.Fatal(err)
	}
	speculativeRequireSameResult(t, got, want)
	if got.Stats.Speculation == nil || got.Stats.Speculation.Blocks != 0 || got.Stats.Speculation.DraftedTokens != 0 {
		t.Fatalf("disabled block verification ran legacy NextN probes: %+v", got.Stats.Speculation)
	}
}

func TestQwen4MTPStaticFallbackSkipsDraftPrefill(t *testing.T) {
	for _, outOfCore := range []bool{false, true} {
		name := "block verification disabled"
		if outOfCore {
			name = "out of core"
		}
		t.Run(name, func(t *testing.T) {
			r := qwen4MTPFixture(t, false)
			r.outOfCore = outOfCore
			if !outOfCore {
				t.Setenv("GOPHERLLM_NO_BLOCK_VERIFY", "1")
			}
			clear(r.qwen4.output.F32)
			r.tok.Vocab[0] = "a"
			opts := DefaultGenerationOptions()
			opts.SystemPrompt, opts.MaxTokens, opts.Sampler.Temperature = "", 8, 0
			want, err := r.Generate("hello", opts)
			if err != nil {
				t.Fatal(err)
			}
			// The draft remains advertised by the model. Running it would
			// reach the missing per-stream norms in prompt prefill.
			norm := r.qwen4.draft.hnorm
			r.qwen4.draft.hnorm = nil
			opts.MTPDraftTokens = 3
			got, err := r.Generate("hello", opts)
			if err != nil {
				t.Fatal(err)
			}
			speculativeRequireSameResult(t, got, want)
			r.qwen4.draft.hnorm = norm
			opts.MTPDraftTokens = 1
			serial, err := r.Generate("hello", opts)
			if err != nil {
				t.Fatal(err)
			}
			speculativeRequireSameResult(t, serial, want)
			if serial.Stats.Speculation == nil || serial.Stats.Speculation.DraftedTokens == 0 {
				t.Fatal("explicit NextN1 did not run its serial verifier")
			}
		})
	}
}

func TestQwen4MTPConfiguredModelParity(t *testing.T) {
	path := os.Getenv("GOPHERLLM_QWEN4_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_QWEN4_MODEL for same-settings CPU NextN0/1/3 comparison")
	}
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{Prefault: MmapPrefaultNone, LogWriter: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.kind != loadedQwen4 {
		t.Fatal("configured model is not Qwen4")
	}
	opts := DefaultGenerationOptions()
	opts.MaxTokens, opts.Seed, opts.Sampler.Temperature, opts.Sampler.RepeatPenalty = 8, 41, 0, 1
	var baseline GenerationResult
	for _, count := range []int{0, 1, 3} {
		if count == 3 {
			probe := &qwen4DraftState{pending: make([]float32, r.config.Dim*r.qwen4.streams)}
			t.Logf("MTP3 admission pressure_normal=%t checkpoint_bytes=%d cache_budget=%d eligible=%t",
				qwen4MemoryPressureNormal(), qwen4CheckpointBytes(r.workspaceCache.qwen4, r.workspaceBuf, probe), r.qwen4.cacheBudget,
				r.canVerifyQwen4Block(r.workspaceCache, r.workspaceBuf, probe))
		}
		opts.MTPDraftTokens = count
		got, err := r.Generate("Explain why the Moon has phases in one sentence.", opts)
		if err != nil {
			t.Fatal(err)
		}
		if count == 0 {
			baseline = got
		} else {
			speculativeRequireSameResult(t, got, baseline)
		}
		t.Logf("MTP%d tokens=%d prefill=%v decode=%v speculation=%+v", count, got.Stats.GeneratedTokens, got.Stats.PrefillTime, got.Stats.DecodeTime, got.Stats.Speculation)
	}
}
