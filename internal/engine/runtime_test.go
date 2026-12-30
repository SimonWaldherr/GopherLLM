package engine

import (
	"math"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestCompleteStreamPreservesTextBeforeStop(t *testing.T) {
	for _, tc := range []struct{ token, stop, want string }{
		{"Grüße!END", "!END", "Grüße"},
		{"äbc", "cä", "äb"},
		{"a🙂", "xyz", "a🙂a🙂"},
		{"€!", "!", "€"},
		{"Hallo", "", "HalloHallo"},
	} {
		t.Run(tc.token, func(t *testing.T) {
			r, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			clear(r.standard.Output.F32)
			r.tok.Vocab[0] = tc.token
			opts := DefaultGenerationOptions()
			opts.MaxTokens = 2
			opts.Sampler.Temperature = 0
			if tc.stop != "" {
				opts.StopSequences = []string{tc.stop}
			}
			var stream strings.Builder
			result, err := r.CompleteStream("a b", opts, func(s string) {
				if s == "" || !utf8.ValidString(s) {
					t.Fatalf("invalid stream chunk %q", s)
				}
				stream.WriteString(s)
			})
			if err != nil || stream.String() != tc.want || result.Text != tc.want {
				t.Fatalf("stream=%q text=%q want=%q err=%v", stream.String(), result.Text, tc.want, err)
			}
			plain, err := r.Complete("a b", opts)
			if err != nil || plain.Text != tc.want || plain.FinishReason != result.FinishReason || plain.Stats.GeneratedTokens != result.Stats.GeneratedTokens {
				t.Fatalf("completion with no callback: %+v, %v", plain, err)
			}
		})
	}
}

func BenchmarkCompleteTokenDelivery(b *testing.B) {
	for _, name := range []string{"buffered", "stream"} {
		b.Run(name, func(b *testing.B) {
			r, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
			if err != nil {
				b.Fatal(err)
			}
			defer r.Close()
			clear(r.standard.Output.F32)
			r.tok.Vocab[0] = " Grüße"
			opts := DefaultGenerationOptions()
			opts.MaxTokens = 16
			opts.Sampler.Temperature = 0
			var emit func(string)
			if name == "stream" {
				emit = func(string) {}
			}
			b.ReportAllocs()
			for b.Loop() {
				got, err := r.CompleteStream("a b", opts, emit)
				if err != nil || got.Stats.GeneratedTokens != opts.MaxTokens {
					b.Fatalf("completion: %+v, %v", got, err)
				}
			}
		})
	}
}

func TestCompleteStreamsLiteralContinuation(t *testing.T) {
	r, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	clear(r.standard.Output.F32)
	r.tok.Vocab[0] = " <think>literal</think> "
	prompt := "a b"
	options := DefaultGenerationOptions()
	options.MaxTokens = 2
	options.Sampler.Temperature = 0
	options.Sampler.RepeatPenalty = 1
	options.SystemPrompt = "Never insert the default system prompt into a continuation."
	var streamed strings.Builder
	result, err := r.CompleteStream(prompt, options, func(text string) { streamed.WriteString(text) })
	if err != nil {
		t.Fatal(err)
	}
	wantIDs := r.tok.Encode(prompt)
	if result.Stats.PromptTokens != len(wantIDs) || len(r.prefixCache.tokens) < len(wantIDs) || !slices.Equal(r.prefixCache.tokens[:len(wantIDs)], wantIDs) {
		t.Fatalf("completion prefix tokens differ from tokenizer: got %v, want %v", r.prefixCache.tokens, wantIDs)
	}
	wantText := strings.Repeat(r.tok.Vocab[0], options.MaxTokens)
	if result.Text != wantText || streamed.String() != wantText || result.ReasoningText != "" {
		t.Fatalf("completion must preserve literal output: final=%q stream=%q reasoning=%q", result.Text, streamed.String(), result.ReasoningText)
	}
}

func TestMeanPoolScalesBySampleCount(t *testing.T) {
	v := []float32{6, -3, 9}
	meanPoolInPlace(v, 3)
	want := []float32{2, -1, 3}
	for i := range want {
		if v[i] != want[i] {
			t.Fatalf("v[%d] = %v, want %v", i, v[i], want[i])
		}
	}
}

func TestL2NormalizeProducesUnitVector(t *testing.T) {
	v := []float32{3, 4}
	l2NormalizeInPlace(v)
	norm := math.Sqrt(float64(v[0]*v[0] + v[1]*v[1]))
	if math.Abs(norm-1) > 1e-6 {
		t.Fatalf("norm = %v, want 1", norm)
	}
}

func sequentialDecoderEmbeddingForTest(r *Runner, tokens []uint32) []float32 {
	kDim, vDim, maxHead, maxKV, maxVal := r.cacheDims()
	cache := NewKVCache(r.config.NLayers, kDim, vDim, len(tokens)+1)
	buf := NewDecodeBuffer(r.config, maxHead, maxKV, maxVal)
	sum := make([]float32, r.config.Dim)
	for pos, token := range tokens {
		h := r.forwardHiddenToken(cache, buf, token, pos)
		addInPlace(sum, h)
	}
	meanPoolInPlace(sum, len(tokens))
	l2NormalizeInPlace(sum)
	return sum
}

func TestEmbedBatchedMatchesSequentialMultiChunk(t *testing.T) {
	oldChunk := prefillChunkOverrideValue()
	SetPrefillChunk(7)
	defer SetPrefillChunk(oldChunk)

	prompt := strings.Repeat("a b c ", 30)
	// gemma2/gemma3 load through LoadGemma4Model, but for these non-"gemma4"
	// archs that loader does nothing gemma4-specific: it calls the same
	// LoadModel as loadedStandard and keeps the result in
	// Gemma4Weights.Standard (see LoadGemma4Model). canBatchPrefill widening
	// to loadedGemma4-non-native relies on that equivalence, so it belongs in
	// this same batched-vs-sequential parity check.
	for _, arch := range []string{"llama", "stablelm", "gemma2", "gemma3"} {
		t.Run(arch, func(t *testing.T) {
			r, err := RunnerFromGGUFBytes(buildTinyStandardGGUF(arch))
			if err != nil {
				t.Fatal(err)
			}
			if !r.canBatchPrefill() {
				t.Fatal("expected batched embedding prefill")
			}
			tokens := r.tok.Encode(prompt)
			if len(tokens) <= 7 {
				t.Fatalf("need multiple chunks, got %d tokens", len(tokens))
			}
			want := sequentialDecoderEmbeddingForTest(r, tokens)
			got, err := r.Embed(prompt)
			if err != nil {
				t.Fatal(err)
			}
			if got.TokenCount != len(tokens) || len(got.Embedding) != len(want) {
				t.Fatalf("embedding shape got=%d/%d want=%d/%d", got.TokenCount, len(got.Embedding), len(tokens), len(want))
			}
			for i := range want {
				if d := math.Abs(float64(got.Embedding[i] - want[i])); d > 1e-3*math.Max(1, math.Abs(float64(want[i]))) {
					t.Fatalf("value %d: batched=%v sequential=%v", i, got.Embedding[i], want[i])
				}
			}
		})
	}
}

func TestCompatibleDenseDecoderArchitecturesLoadAndGenerate(t *testing.T) {
	for _, arch := range []string{"phi3", "granite", "exaone", "internlm2", "stablelm"} {
		t.Run(arch, func(t *testing.T) {
			r, err := RunnerFromGGUFBytes(buildTinyStandardGGUF(arch))
			if err != nil {
				t.Fatal(err)
			}
			if arch == "stablelm" && (!r.config.UseLayerNorm || r.config.ParallelResidual) {
				t.Fatalf("stablelm config = %+v, want tensor-selected sequential LayerNorm residual", r.config)
			}
			opts := DefaultGenerationOptions()
			opts.MaxTokens = 1
			opts.Sampler.Temperature = 0
			if _, err := r.Generate("hello", opts); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestCosineSimilarityRejectsInvalidInputs(t *testing.T) {
	if _, err := CosineSimilarity(nil, nil); err == nil {
		t.Fatal("empty vectors should fail")
	}
	if _, err := CosineSimilarity([]float32{1}, []float32{1, 2}); err == nil {
		t.Fatal("dimension mismatch should fail")
	}
	if _, err := CosineSimilarity([]float32{0, 0}, []float32{1, 2}); err == nil {
		t.Fatal("zero-norm vector should fail")
	}
}

func TestRopeInterleavedArchitectureSelection(t *testing.T) {
	// llama.cpp's llama_model_rope_type() (src/llama-model.cpp) classifies
	// these under "operating on pairs of consecutive head values" (i.e.
	// interleaved), verified directly against current upstream source on
	// 2026-08-08: granite/granite_moe, command-r, chatglm, and minicpm all
	// sit in that same case block as llama/mistral/internlm2.
	for _, arch := range []string{
		"llama", "llama2", "llama3", "mistral", "mistral3", "mixtral", "ministral", "internlm2",
		"granite", "granitemoe", "command-r", "chatglm", "glm4", "minicpm", "gptj",
	} {
		if !ropeInterleaved(arch) {
			t.Fatalf("ropeInterleaved(%q) = false, want true", arch)
		}
	}
	// deepseek2 is intentionally excluded here even though upstream classifies
	// it as interleaved too: GopherLLM's MLA forward path (deepseek2.go) never
	// consults ropeInterleaved at all, hardcoding its own rotation convention
	// directly, so this generic switch's value for it is moot dead code.
	for _, arch := range []string{"qwen2", "phi3", "deepseek2"} {
		if ropeInterleaved(arch) {
			t.Fatalf("ropeInterleaved(%q) = true, want false", arch)
		}
	}
}

// TestInternLM2NeedsInterleavedRope guards a real bug: internlm2's GGUF
// conversion keeps the original interleaved (adjacent-pair) rotary layout
// rather than permuting weights for the split-half convention most
// HF-native architectures use. Defaulting to split-half left positional
// encoding subtly wrong -- early tokens looked fine, but generation drifted
// into wrong word choices and glued-together words as position grew
// (verified live: "42" for 6*7 and clean prose for the other two answers
// once interleaved rope was enabled, versus math gibberish and words like
// "theEiffy" beforehand).
func TestInternLM2NeedsInterleavedRope(t *testing.T) {
	if !ropeInterleaved("internlm2") {
		t.Fatal("internlm2 must use interleaved RoPE")
	}
}

func TestGenerationOptionsRejectsInvalidFloatsAndTopK(t *testing.T) {
	opts := DefaultGenerationOptions()
	opts.Sampler.Temperature = float32(math.Inf(1))
	if err := opts.Validate(); err == nil {
		t.Fatal("infinite temperature should fail")
	}

	opts = DefaultGenerationOptions()
	opts.Sampler.TopP = float32(math.Inf(1))
	if err := opts.Validate(); err == nil {
		t.Fatal("infinite top_p should fail")
	}

	opts = DefaultGenerationOptions()
	opts.Sampler.RepeatPenalty = float32(math.Inf(1))
	if err := opts.Validate(); err == nil {
		t.Fatal("infinite repeat_penalty should fail")
	}

	opts = DefaultGenerationOptions()
	opts.Sampler.TopK = -1
	if err := opts.Validate(); err == nil {
		t.Fatal("negative top_k should fail")
	}
}

func TestGreedyOutputFastPathAllowsRepeatPenalty(t *testing.T) {
	r := &Runner{}
	opts := DefaultGenerationOptions()
	opts.Sampler.Temperature = 0
	opts.Sampler.RepeatPenalty = 1.1
	if !r.canGreedyOutputFastPath(opts) {
		t.Fatal("deterministic decoding with repeat penalty should use the penalized argmax path")
	}
	opts.Sampler.Temperature = 0.7
	opts.Sampler.TopK = 40
	if r.canGreedyOutputFastPath(opts) {
		t.Fatal("sampling configuration should not use the argmax path")
	}
}

func TestPrefillChunkSizeEnvOverride(t *testing.T) {
	t.Setenv("GOPHERLLM_PREFILL_CHUNK", "")
	if got := prefillChunkSize(Config{Dim: 4096, HiddenDim: 14336}); got != 32 {
		t.Fatalf("large-model default chunk = %d, want 32", got)
	}
	if got := prefillChunkSize(Config{Dim: 3072, HiddenDim: 9216}); got != 128 {
		t.Fatalf("small-model default chunk = %d, want 128", got)
	}
	t.Setenv("GOPHERLLM_PREFILL_CHUNK", "64")
	if got := prefillChunkSize(Config{Dim: 3072, HiddenDim: 9216}); got != 64 {
		t.Fatalf("override chunk = %d, want 64", got)
	}
	t.Setenv("GOPHERLLM_PREFILL_CHUNK", "999")
	if got := prefillChunkSize(Config{}); got != 256 {
		t.Fatalf("clamped chunk = %d, want 256", got)
	}
	t.Setenv("GOPHERLLM_PREFILL_CHUNK", "nope")
	if got := prefillChunkSize(Config{}); got != 32 {
		t.Fatalf("invalid chunk = %d, want 32", got)
	}
}

// The runner-specific resolver must retain the exported/global resolver's
// override order. The Metal-only preference itself is covered by the tagged
// Metal test; this portable check prevents an explicit operator or autotuner
// choice from being bypassed on every other build.
func TestRunnerPrefillChunkSizeHonorsExplicitSettings(t *testing.T) {
	old := prefillChunkOverrideValue()
	defer SetPrefillChunk(old)
	SetPrefillChunk(0)
	r := &Runner{config: Config{Dim: 3072, HiddenDim: 9216}}
	t.Setenv("GOPHERLLM_PREFILL_CHUNK", "64")
	if got := r.prefillChunkSize(); got != 64 {
		t.Fatalf("environment override chunk = %d, want 64", got)
	}
	SetPrefillChunk(96)
	if got := r.prefillChunkSize(); got != 96 {
		t.Fatalf("global override chunk = %d, want 96", got)
	}
}

func TestGenerationWorkspaceReusesAndGrowsBuffers(t *testing.T) {
	r := &Runner{config: Config{
		Dim: 8, HiddenDim: 16, NLayers: 2, NHeads: 2, NKVHeads: 1,
		HeadDim: 4, ValueDim: 4, KVDim: 4, MaxSeqLen: 128,
	}}
	cache1, buf1 := r.generationWorkspace(16)
	cache2, buf2 := r.generationWorkspace(8)
	if cache2 != cache1 || buf2 != buf1 {
		t.Fatal("workspace was not reused for a smaller request")
	}
	cache3, buf3 := r.generationWorkspace(32)
	if cache3 == cache1 {
		t.Fatal("KV cache did not grow for a larger request")
	}
	if cache3.MaxLen < 32 || cache3.MaxLen > r.config.MaxSeqLen || buf3 != buf1 {
		t.Fatalf("grown workspace: cache len=%d buffer reused=%v", cache3.MaxLen, buf3 == buf1)
	}
}

func TestCopyKVPrefixCopiesF32AndF16Rows(t *testing.T) {
	for _, f16 := range []bool{false, true} {
		t.Run(map[bool]string{false: "f32", true: "f16"}[f16], func(t *testing.T) {
			var src, dst *KVCache
			if f16 {
				src = NewKVCacheF16(2, 3, 2, 5)
				dst = NewKVCacheF16(2, 3, 2, 5)
				for layer := range src.K16 {
					for i := range src.K16[layer] {
						src.K16[layer][i] = uint16(i + 1 + layer*100)
					}
					for i := range src.V16[layer] {
						src.V16[layer][i] = uint16(i + 1 + layer*100)
					}
				}
			} else {
				src = NewKVCache(2, 3, 2, 5)
				dst = NewKVCache(2, 3, 2, 5)
				for layer := range src.K {
					for i := range src.K[layer] {
						src.K[layer][i] = float32(i + 1 + layer*100)
					}
					for i := range src.V[layer] {
						src.V[layer][i] = float32(i + 1 + layer*100)
					}
				}
			}
			if copied := copyKVPrefix(dst, src, 3); copied != 3 {
				t.Fatalf("copied positions = %d, want 3", copied)
			}
			for layer := 0; layer < 2; layer++ {
				if f16 {
					for i := 0; i < 3*src.PerPosKDim; i++ {
						if dst.K16[layer][i] != src.K16[layer][i] {
							t.Fatalf("layer %d K16[%d] = %d, want %d", layer, i, dst.K16[layer][i], src.K16[layer][i])
						}
					}
					if dst.K16[layer][3*src.PerPosKDim] != 0 {
						t.Fatalf("layer %d copied a K16 suffix", layer)
					}
					for i := 0; i < 3*src.PerPosVDim; i++ {
						if dst.V16[layer][i] != src.V16[layer][i] {
							t.Fatalf("layer %d V16[%d] = %d, want %d", layer, i, dst.V16[layer][i], src.V16[layer][i])
						}
					}
					continue
				}
				for i := 0; i < 3*src.PerPosKDim; i++ {
					if dst.K[layer][i] != src.K[layer][i] {
						t.Fatalf("layer %d K[%d] = %v, want %v", layer, i, dst.K[layer][i], src.K[layer][i])
					}
				}
				if dst.K[layer][3*src.PerPosKDim] != 0 {
					t.Fatalf("layer %d copied a K suffix", layer)
				}
				for i := 0; i < 3*src.PerPosVDim; i++ {
					if dst.V[layer][i] != src.V[layer][i] {
						t.Fatalf("layer %d V[%d] = %v, want %v", layer, i, dst.V[layer][i], src.V[layer][i])
					}
				}
			}
		})
	}
}

func TestGenerateChatReusesKVPrefixForFollowup(t *testing.T) {
	r, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	opts := DefaultGenerationOptions()
	opts.SystemPrompt = ""
	opts.MaxTokens = 1
	opts.Seed = 7
	opts.Sampler.Temperature = 0
	opts.Sampler.TopK = 1

	initial := []ChatMessage{UserMessage("a b c")}
	first, err := r.GenerateChat(initial, opts)
	if err != nil {
		t.Fatal(err)
	}
	if first.PromptCache == nil || first.PromptCache.Mode != "prefix" || first.PromptCache.Hit {
		t.Fatalf("first prompt cache = %+v, want a cold prefix cache", first.PromptCache)
	}

	followup := []ChatMessage{initial[0], AssistantMessage(first.Text), UserMessage("d e f")}
	cached, err := r.GenerateChat(followup, opts)
	if err != nil {
		t.Fatal(err)
	}
	if cached.PromptCache == nil || !cached.PromptCache.Hit || cached.PromptCache.ReusedTokens <= 0 {
		t.Fatalf("follow-up prompt cache = %+v, want reused prefix", cached.PromptCache)
	}
	if cached.PromptCache.ReusedTokens > cached.Stats.PromptTokens {
		t.Fatalf("reused %d of %d prompt tokens", cached.PromptCache.ReusedTokens, cached.Stats.PromptTokens)
	}

	cold, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	want, err := cold.GenerateChat(followup, opts)
	if err != nil {
		t.Fatal(err)
	}
	if cached.Text != want.Text {
		t.Fatalf("cached follow-up = %q, cold = %q", cached.Text, want.Text)
	}
}

func TestLowLevelStreamingAllowsNilCallbacks(t *testing.T) {
	opts := DefaultGenerationOptions()
	opts.SystemPrompt = ""
	opts.MaxTokens = 4
	opts.Sampler.Temperature = 0
	opts.Sampler.TopK = 1

	tests := []struct {
		name     string
		generate func(*Runner) (GenerationResult, error)
	}{
		{
			name: "prompt",
			generate: func(r *Runner) (GenerationResult, error) {
				return r.GenerateStream("hi", opts, nil)
			},
		},
		{
			name: "chat",
			generate: func(r *Runner) (GenerationResult, error) {
				return r.GenerateChatStream([]ChatMessage{UserMessage("hi")}, opts, nil)
			},
		},
		{
			name: "until",
			generate: func(r *Runner) (GenerationResult, error) {
				return r.GenerateChatStreamUntil([]ChatMessage{UserMessage("hi")}, opts, nil)
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			result, err := tt.generate(r)
			if err != nil {
				t.Fatal(err)
			}
			if result.Stats.GeneratedTokens == 0 || result.Text == "" {
				t.Fatalf("fixture must produce streamed text, got %#v", result)
			}
		})
	}
}

func TestGenerateChatPrefixCacheKeepsSamplingDeterministic(t *testing.T) {
	r, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	opts := DefaultGenerationOptions()
	opts.SystemPrompt = ""
	opts.MaxTokens = 4
	opts.Seed = 37
	// Keep the normal repeat penalty and stochastic sampler enabled: sampling
	// mutates logits, so a prefix cache must never retain that altered vector.
	opts.Sampler.Temperature = 0.8
	opts.Sampler.TopK = 8
	messages := []ChatMessage{UserMessage("a b c")}
	if _, err := r.GenerateChat(messages, opts); err != nil {
		t.Fatal(err)
	}
	cached, err := r.GenerateChat(messages, opts)
	if err != nil {
		t.Fatal(err)
	}
	if cached.PromptCache == nil || !cached.PromptCache.Hit || cached.PromptCache.ReusedTokens != cached.Stats.PromptTokens {
		t.Fatalf("same-prompt cache = %+v for %d tokens, want full prompt reuse", cached.PromptCache, cached.Stats.PromptTokens)
	}
	cold, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	want, err := cold.GenerateChat(messages, opts)
	if err != nil {
		t.Fatal(err)
	}
	if cached.Text != want.Text {
		t.Fatalf("cached same-prompt = %q, cold = %q", cached.Text, want.Text)
	}
}

func TestGreedyQuantizedPrefillAvoidsLogitsAndCachesToken(t *testing.T) {
	// The tiny Mistral fixture uses a genuine Q6_K vocabulary head. With a
	// unit repeat penalty the CPU argmax is exact too, so this verifies both
	// the no-logits prefill handoff and the compact exact-prompt cache entry
	// without depending on Metal being available in this build.
	data := buildTinyQuantizedMistralGGUF()
	fast, err := RunnerFromGGUFBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	defer fast.Close()
	opts := DefaultGenerationOptions()
	opts.SystemPrompt = ""
	opts.MaxTokens = 4
	opts.Seed = 17
	opts.Sampler.Temperature = 0
	opts.Sampler.TopK = 1
	opts.Sampler.RepeatPenalty = 1
	prompt := "a b c"

	first, err := fast.Generate(prompt, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !fast.prefixCache.promptHasGreedyToken {
		t.Fatal("greedy Q6_K prefill did not retain its exact next token")
	}
	if len(fast.prefixCache.promptLogits) != 0 {
		t.Fatalf("greedy Q6_K prefill retained %d materialized logits", len(fast.prefixCache.promptLogits))
	}
	second, err := fast.Generate(prompt, opts)
	if err != nil {
		t.Fatal(err)
	}
	if second.PromptCache == nil || !second.PromptCache.Hit || second.PromptCache.ReusedTokens != second.Stats.PromptTokens {
		t.Fatalf("same-prompt greedy cache = %+v, want full direct-token reuse", second.PromptCache)
	}
	if !fast.prefixCache.promptHasGreedyToken || len(fast.prefixCache.promptLogits) != 0 {
		t.Fatalf("same-prompt reuse lost compact greedy cache: %+v", fast.prefixCache)
	}

	// The escape hatch makes prefill materialize logits and use the generic
	// sampler. Its generated text must remain bit-for-bit equivalent.
	t.Setenv("GOPHERLLM_NO_GREEDY_ARGMAX", "1")
	baseline, err := RunnerFromGGUFBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	defer baseline.Close()
	want, err := baseline.Generate(prompt, opts)
	if err != nil {
		t.Fatal(err)
	}
	if first.Text != want.Text || second.Text != want.Text {
		t.Fatalf("greedy prefill text first=%q second=%q, materialized baseline=%q", first.Text, second.Text, want.Text)
	}
}

func TestEmbeddingInvalidatesKVPrefix(t *testing.T) {
	r, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	opts := DefaultGenerationOptions()
	opts.SystemPrompt = ""
	opts.MaxTokens = 1
	opts.Sampler.Temperature = 0
	opts.Sampler.TopK = 1
	if _, err := r.Generate("a b c", opts); err != nil {
		t.Fatal(err)
	}
	if r.prefixCache.cache == nil {
		t.Fatal("generation did not warm the prefix cache")
	}
	if _, err := r.Embed("a b c"); err != nil {
		t.Fatal(err)
	}
	if r.prefixCache.cache != nil {
		t.Fatal("embedding retained stale chat KV metadata")
	}
	result, err := r.Generate("a b c", opts)
	if err != nil {
		t.Fatal(err)
	}
	if result.PromptCache == nil || result.PromptCache.Hit {
		t.Fatalf("prompt cache after embedding = %+v, want cold", result.PromptCache)
	}
}

func TestGenerationCacheLenCapsBeforeMaxTokensCanOverflow(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	if got := generationCacheLen(1024, 128, maxInt); got != 1024 {
		t.Fatalf("overflow-safe cache len = %d, want 1024", got)
	}
	if got := generationCacheLen(1024, 128, 5); got != 134 {
		t.Fatalf("ordinary cache len = %d, want 134", got)
	}
}

func TestRecentTokenWindowKeepsOnlyTrailingTokens(t *testing.T) {
	tokens := make([]uint32, repeatPenaltyWindow+8)
	for i := range tokens {
		tokens[i] = uint32(i)
	}
	recent := recentTokenWindowInto(nil, tokens)
	if len(recent) != repeatPenaltyWindow {
		t.Fatalf("window length = %d, want %d", len(recent), repeatPenaltyWindow)
	}
	if recent[0] != 8 || recent[len(recent)-1] != uint32(len(tokens)-1) {
		t.Fatalf("window = %v...%v, want 8...%d", recent[0], recent[len(recent)-1], len(tokens)-1)
	}
	tokens[len(tokens)-1] = 999
	if recent[len(recent)-1] == 999 {
		t.Fatal("recent window aliases the full prompt token slice")
	}
}

func TestValidUTF8PrefixLenKeepsIncompleteRuneBuffered(t *testing.T) {
	b := []byte{'H', 'i', ' ', 0xe2, 0x82}
	if got := validUTF8PrefixLen(b); got != 3 {
		t.Fatalf("prefix length = %d, want 3", got)
	}
}

func TestValidUTF8PrefixLenAcceptsCompletedRune(t *testing.T) {
	b := []byte{'H', 'i', ' ', 0xe2, 0x82, 0xac}
	if got := validUTF8PrefixLen(b); got != len(b) {
		t.Fatalf("prefix length = %d, want %d", got, len(b))
	}
}
