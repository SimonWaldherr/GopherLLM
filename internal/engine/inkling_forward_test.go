package engine

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestInklingExpertScaleOrder(t *testing.T) {
	scalar := func(value float32) ExpertWeight {
		return ExpertWeight{Weight: Weight{F32: []float32{value}}, Input: 1, Output: 1, Experts: 1}
	}
	w := &SparseMoEWeights{
		Router: Weight{F32: []float32{1}}, Gate: scalar(1), Up: scalar(2), Down: scalar(3),
		ExpertUsed: 1, NormalizeTopK: true, RoutingSigmoid: true, Scale: 2,
		SituGateCap: 4, SituUpCap: 25, GateUpScale: []float32{0.25}, DownScale: []float32{0.5},
	}
	var buf DecodeBuffer
	sparseMoEForward(w, []float32{2}, &buf)
	want := 4 * math.Tanh(0.5/4) * (1 / (1 + math.Exp(-0.5))) * 25 * math.Tanh(1.0/25) * 3 * 0.5 * 2
	if got := float64(buf.Proj[0]); math.Abs(got-want) > 1e-6 {
		t.Fatalf("scaled expert = %g, want %g", got, want)
	}
}

func TestInklingConvolutionHistory(t *testing.T) {
	weights := []float32{2, 3, 5, -1, 2, 4}
	history := make([]float32, 4)
	inputs := [][]float32{{1, 5}, {2, 7}, {3, 11}, {4, 13}}
	for _, dynamic := range [][]float32{nil, {3, 2, 1, 1, 3, -2}} {
		for pos, input := range inputs {
			got := slices.Clone(input)
			inklingConvolve(got, weights, dynamic, history, 3, 1, pos)
			for ch := range input {
				want := float64(input[ch])
				for lag := 0; lag < min(3, pos+1); lag++ {
					tap := weights[3*ch+2-lag]
					if dynamic != nil {
						tap += dynamic[3*ch+lag]
					}
					want += float64(tap) * float64(inputs[pos-lag][ch])
				}
				divisor := 4.0
				if dynamic != nil {
					divisor = 7
				}
				want /= math.Sqrt(divisor)
				if math.Abs(float64(got[ch])-want) > 1e-5 {
					t.Fatalf("position %d channel %d = %g, want %g", pos, ch, got[ch], want)
				}
			}
		}
	}
}

func TestInklingRelativeAttentionAndSink(t *testing.T) {
	state := &inklingVisitCache{}
	for pos := 0; pos < 5; pos++ {
		state.storeKV([]float32{float32(pos)}, []float32{float32(pos * 2)}, pos, 3)
	}
	task := inklingAttentionTask{
		state: state, query: []float32{1, 2}, relative: []float32{2, -1},
		bias: []float32{0.5, 0.25}, sinks: []float32{3, 1}, out: make([]float32, 2),
		start: 2, pos: 4, dim: 1, relDim: 1, width: 1, groups: 2, scale: 0.5,
	}
	task.runRows(0, len(task.out))
	for head, logits := range [][]float64{{1, 2, 3, 3}, {2, 2.75, 3.5, 1}} {
		var numerator, denominator float64
		for i, logit := range logits {
			weight := math.Exp(logit)
			denominator += weight
			if i < 3 {
				numerator += weight * float64(4+2*i)
			}
		}
		want := numerator / denominator
		if math.Abs(float64(task.out[head])-want) > 1e-6 {
			t.Fatalf("head %d = %g, want %g", head, task.out[head], want)
		}
	}
}

func TestInklingLoopFromGGUF(t *testing.T) {
	data, _ := inklingGGUFFixture(t)
	path := filepath.Join(t.TempDir(), "inkling-2-mini.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{OutOfCore: true})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.kind != loadedInkling {
		t.Fatalf("unexpected execution graph %s", r.Architecture())
	}
	entry, err := inspectModel(filepath.Dir(path), path)
	if err != nil || !entry.IsSupported || !entry.Reasoning || entry.ContextLength != r.config.MaxSeqLen {
		t.Fatalf("unexpected model catalog entry %+v, %v", entry, err)
	}
	opt := GenerationOptions{MaxTokens: 3, Sampler: SamplerConfig{TopP: 1, RepeatPenalty: 1}}
	first, err := r.Generate("abcde", opt)
	if err != nil {
		t.Fatal(err)
	}
	if first.Stats.GeneratedTokens == 0 || first.Stats.PromptTokens <= r.inkling.SlidingWindow {
		t.Fatalf("test did not exercise generation beyond the local window: %+v", first.Stats)
	}
	cache := r.workspaceCache
	if r.prefixCacheSupported(cache) || r.canVerifyBlock(cache) || r.canBatchPrefill() {
		t.Fatal("Inkling opted into a generic fast path that cannot preserve its recurrence")
	}
	for slot, layer := range []int{0, 1, 2, 1, 2, 3} {
		visit := &cache.inkling.visits[slot]
		if len(visit.conv) == 0 || len(visit.key) == 0 {
			t.Fatalf("cache slot %d for layer %d is empty", slot, layer)
		}
		if r.inkling.Layers[layer].SWA && len(visit.key) != r.config.KVDim*r.inkling.SlidingWindow {
			t.Fatalf("sliding slot %d did not use a bounded ring", slot)
		}
	}
	if slices.Equal(cache.inkling.visits[1].key, cache.inkling.visits[3].key) ||
		slices.Equal(cache.inkling.visits[2].conv, cache.inkling.visits[4].conv) {
		t.Fatal("loop passes must process distinct KV and convolution states")
	}
	if _, err := r.Generate("fedabc", opt); err != nil {
		t.Fatal(err)
	}
	again, err := r.Generate("abcde", opt)
	if err != nil {
		t.Fatal(err)
	}
	if again.Text != first.Text || again.ReasoningText != first.ReasoningText || again.Stats.GeneratedTokens != first.Stats.GeneratedTokens {
		t.Fatalf("previous request changed generation: first=%+v repeated=%+v", first, again)
	}
	if !r.isStopToken(15) || r.isStopToken(14) {
		t.Fatal("sampling must end on the dedicated stop token")
	}
	transient, _ := r.inklingWorkspace(int(maxReusableKVCacheBytes))
	if transient == cache || r.workspaceCache != cache || kvCacheStorageBytes(transient) != 0 {
		t.Fatal("long requests must start with lazily allocated, non-retained cache rows")
	}
	if _, _, err := RunnerFromPathWithOptions(path, LoadOptions{VisionProjectorBytes: []byte{1}}); err == nil || !strings.Contains(err.Error(), "vision projectors are unsupported") {
		t.Fatalf("expected explicit vision error, got %v", err)
	}
}

func TestInklingRealGGUF(t *testing.T) {
	path := os.Getenv("GOPHERLLM_INKLING_TEST_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_INKLING_TEST_MODEL to the published Inkling 2 Mini GGUF")
	}
	useMetal := os.Getenv("GOPHERLLM_INKLING_TEST_METAL") == "1"
	repeats := 1
	if raw := os.Getenv("GOPHERLLM_INKLING_TEST_REPEAT"); raw != "" {
		var err error
		repeats, err = strconv.Atoi(raw)
		if err != nil || repeats < 1 || repeats > 20 {
			t.Fatal("GOPHERLLM_INKLING_TEST_REPEAT must be an integer from 1 to 20")
		}
	}
	r, info, err := RunnerFromPathWithOptions(path, LoadOptions{
		OutOfCore: !useMetal, UseMetal: useMetal, Prefault: MmapPrefaultCore, LogWriter: os.Stderr,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	t.Logf("model setup %s, %.2f GiB", info.LoadTime, float64(info.FileSizeBytes)/(1<<30))
	if r.kind != loadedInkling || r.config.NLayers != 24 || r.inkling.LoopCount != 3 {
		t.Fatalf("unexpected Inkling 2 Mini graph: architecture=%s layers=%d passes=%d", r.arch, r.config.NLayers, r.inkling.LoopCount)
	}
	if useMetal {
		layers := 0
		for _, layer := range r.inkling.Layers {
			if layer.MetalExperts != nil {
				layers++
			}
		}
		if layers == 0 {
			t.Fatal("Metal requested but no Inkling expert banks were bound")
		}
		t.Logf("Metal expert banks bound for %d of %d physical layers", layers, len(r.inkling.Layers))
	}
	prompt := r.renderInklingMessages([]ChatMessage{UserMessage("Answer with one word. What is the capital of France?")}, "", nil)
	wantPrompt := []uint32{
		200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000,
		200004, 3256, 149899, 150011, 151290, 13, 150721, 149884, 149876, 151451, 149879, 151194, 30, 200010,
	}
	if !slices.Equal(prompt, wantPrompt) {
		t.Fatalf("prompt IDs = %v, want %v", prompt, wantPrompt)
	}
	var reference *os.File
	if path := os.Getenv("GOPHERLLM_INKLING_TEST_LOGITS"); path != "" {
		reference, err = os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer reference.Close()
	}
	for range repeats {
		if reference != nil {
			if _, err := reference.Seek(0, 0); err != nil {
				t.Fatal(err)
			}
		}
		runInklingRealGGUF(t, r, prompt, reference)
	}
}

func runInklingRealGGUF(t *testing.T, r *Runner, prompt []uint32, reference *os.File) {
	t.Helper()
	const steps = 12
	cache, buf := r.generationWorkspace(len(prompt) + steps)
	defer releaseInklingDecode(cache)
	requireResident := os.Getenv("GOPHERLLM_INKLING_TEST_RESIDENT") == "1"
	start := time.Now()
	if err := r.prefillInklingAt(context.Background(), cache, buf, prompt, 0, &buf.Logits); err != nil {
		t.Fatal(err)
	}
	prefilled := cache.inkling.decode.prefilled()
	if os.Getenv("GOPHERLLM_INKLING_TEST_RESIDENT_PREFILL") == "1" && prefilled != len(prompt) {
		t.Fatalf("resident Metal prefilled %d of %d tokens: %s", prefilled, len(prompt), MetalError())
	}
	t.Logf("prefill %d tokens in %s (%d resident Metal, %d layer-batched, %d grouped MoE), CPU KV and convolution storage %d bytes",
		len(prompt), time.Since(start), prefilled, cache.inkling.decode.layerBatched(), cache.inkling.decode.moeBatched(), kvCacheStorageBytes(cache))
	var generated strings.Builder
	referenceLogits := make([]float32, r.config.VocabSize)
	evaluated, resident := 0, 0
	var decodeTime time.Duration
	for i := 0; i < steps; i++ {
		for _, logit := range buf.Logits {
			if !finite32(logit) {
				t.Fatalf("non-finite logit at step %d", i)
			}
		}
		next := argmaxFiniteToken(buf.Logits)
		piece := r.tok.DecodeToken(next)
		t.Logf("step %d: token=%d logit=%.6f decoded=%q", i, next, buf.Logits[next], piece)
		generated.WriteString(piece)
		if reference != nil {
			if err := binary.Read(reference, binary.LittleEndian, referenceLogits); err != nil {
				t.Fatalf("read reference logits at step %d: %v", i, err)
			}
			var total, largest float64
			for j, want := range referenceLogits {
				if !finite32(want) {
					t.Fatalf("non-finite reference logit at step %d index %d", i, j)
				}
				delta := math.Abs(float64(buf.Logits[j]) - float64(want))
				total += delta
				largest = max(largest, delta)
			}
			wantNext := argmaxFiniteToken(referenceLogits)
			t.Logf("reference step %d: token=%d, mean absolute logit difference=%.6f, max=%.6f", i, wantNext,
				total/float64(len(referenceLogits)), largest)
			if next != wantNext {
				t.Errorf("step %d: greedy token %d, reference %d", i, next, wantNext)
				// Keep both decoders on the reference sequence for subsequent logits.
				next = wantNext
			}
		}
		if r.isStopToken(next) {
			break
		}
		if i+1 < steps {
			start = time.Now()
			if r.forwardInklingToken(cache, buf, next, len(prompt)+i, &buf.Logits) {
				resident++
			}
			decodeTime += time.Since(start)
			evaluated++
		}
	}
	if requireResident && (evaluated != steps-1 || resident != evaluated) {
		t.Fatalf("resident Metal executed %d of %d steps: %s", resident, evaluated, MetalError())
	}
	t.Logf("decode %d steps in %s (%d resident Metal): %q", evaluated, decodeTime, resident, generated.String())
}
