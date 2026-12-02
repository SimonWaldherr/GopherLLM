package engine

import (
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

func buildTinyBERTGGUF() []byte { return buildTinyBERTGGUFWithArch("bert") }

func buildTinyBERTGGUFWithArch(arch string) []byte {
	return buildTinyBERTGGUFWithArchAndFusedQKV(arch, false)
}

func buildTinyBERTGGUFWithFusedQKV(arch string) []byte {
	return buildTinyBERTGGUFWithArchAndFusedQKV(arch, true)
}

func buildTinyBERTGGUFWithArchAndFusedQKV(arch string, fusedQKV bool) []byte {
	const (
		dim    = 4
		heads  = 2
		hidden = 8
		vocab  = 12
	)
	tokens := make([]any, vocab)
	scores := make([]any, vocab)
	for i := range tokens {
		tokens[i] = string(rune('a' + i))
		scores[i] = float32(0)
	}
	// llama.cpp converts a raw WordPiece vocabulary to phantom-space form:
	// first pieces gain ▁ and continuation pieces lose their ## prefix.
	tokens[0], tokens[1], tokens[2] = "[UNK]", "[CLS]", "[SEP]"
	tokens[3], tokens[4], tokens[5], tokens[6] = "▁a", "b", "c", "▁nomic"
	kvs := []ggufKV{
		{"general.architecture", ggufStr, arch},
		{"general.name", ggufStr, "tiny bert embedding"},
		{arch + ".embedding_length", ggufU32, uint32(dim)},
		{arch + ".block_count", ggufU32, uint32(1)},
		{arch + ".attention.head_count", ggufU32, uint32(heads)},
		{arch + ".feed_forward_length", ggufU32, uint32(hidden)},
		{arch + ".context_length", ggufU32, uint32(16)},
		{arch + ".attention.layer_norm_epsilon", ggufF32, float32(1e-5)},
		{arch + ".pooling_type", ggufU32, uint32(1)},
		{"tokenizer.ggml.model", ggufStr, "bert"},
		{"tokenizer.ggml.tokens", ggufArr, ggufArray{ggufStr, tokens}},
		{"tokenizer.ggml.scores", ggufArr, ggufArray{ggufF32, scores}},
		{"tokenizer.ggml.bos_token_id", ggufU32, uint32(1)},
		{"tokenizer.ggml.eos_token_id", ggufU32, uint32(2)},
		{"tokenizer.ggml.unknown_token_id", ggufU32, uint32(0)},
		{"tokenizer.ggml.seperator_token_id", ggufU32, uint32(2)},
		{"tokenizer.ggml.add_bos_token", ggufBool, true},
		{"tokenizer.ggml.add_sep_token", ggufBool, true},
		{"tokenizer.ggml.normalizer.lowercase", ggufBool, true},
	}
	f32t := func(name string, rows, cols, seed int) ggufTensor {
		return ggufTensor{name: name, dims: []uint64{uint64(cols), uint64(rows)}, dtype: GGMLTypeF32, data: f32Bytes(smallWeights(rows*cols, seed))}
	}
	vec := func(name string, n int, values []float32) ggufTensor {
		if values == nil {
			values = onesF32(n)
		}
		return ggufTensor{name: name, dims: []uint64{uint64(n)}, dtype: GGMLTypeF32, data: f32Bytes(values)}
	}
	zeros := make([]float32, dim)
	qData := smallWeights(dim*dim, 3)
	kData := smallWeights(dim*dim, 4)
	vData := smallWeights(dim*dim, 5)
	matrix := func(name string, rows, cols int, values []float32) ggufTensor {
		return ggufTensor{name: name, dims: []uint64{uint64(cols), uint64(rows)}, dtype: GGMLTypeF32, data: f32Bytes(values)}
	}
	attention := []ggufTensor{
		matrix("blk.0.attn_q.weight", dim, dim, qData),
		matrix("blk.0.attn_k.weight", dim, dim, kData),
		matrix("blk.0.attn_v.weight", dim, dim, vData),
	}
	if fusedQKV {
		fused := make([]float32, 0, 3*dim*dim)
		fused = append(fused, qData...)
		fused = append(fused, kData...)
		fused = append(fused, vData...)
		attention = []ggufTensor{matrix("blk.0.attn_qkv.weight", 3*dim, dim, fused)}
	}
	tensors := []ggufTensor{
		f32t("token_embd.weight", vocab, dim, 1),
		f32t("position_embd.weight", 16, dim, 2),
		vec("token_embd_norm.weight", dim, nil),
		vec("token_embd_norm.bias", dim, zeros),
		vec("token_types.weight", dim, zeros),
		f32t("blk.0.attn_output.weight", dim, dim, 6),
		vec("blk.0.attn_q.bias", dim, zeros),
		vec("blk.0.attn_k.bias", dim, zeros),
		vec("blk.0.attn_v.bias", dim, zeros),
		vec("blk.0.attn_output.bias", dim, zeros),
		vec("blk.0.attn_output_norm.weight", dim, nil),
		vec("blk.0.attn_output_norm.bias", dim, zeros),
		f32t("blk.0.ffn_up.weight", hidden, dim, 7),
		f32t("blk.0.ffn_down.weight", dim, hidden, 8),
		vec("blk.0.ffn_up.bias", hidden, make([]float32, hidden)),
		vec("blk.0.ffn_down.bias", dim, zeros),
		vec("blk.0.layer_output_norm.weight", dim, nil),
		vec("blk.0.layer_output_norm.bias", dim, zeros),
	}
	// Keep the Q/K/V group next to the rest of attention tensors. The exact
	// ordering is immaterial to GGUF, but putting it here makes the fused test
	// fixture resemble the real Nomic v1.5 files.
	tensors = append(tensors[:5], append(attention, tensors[5:]...)...)
	if arch == "nomic-bert" {
		// Nomic-BERT uses RoPE rather than absolute position embeddings.
		tensors = append(tensors[:1], tensors[2:]...)
		tensors = append(tensors, f32t("blk.0.ffn_gate.weight", hidden, dim, 9))
	}
	return buildGGUF(3, kvs, tensors)
}

func TestLoadAndEmbedTinyBERTModel(t *testing.T) {
	if !ArchitectureSupported("bert") {
		t.Fatal("bert must be supported")
	}
	r, err := RunnerFromGGUFBytes(buildTinyBERTGGUF())
	if err != nil {
		t.Fatalf("load bert: %v", err)
	}
	if r.kind != loadedBERT {
		t.Fatalf("kind = %v, want loadedBERT", r.kind)
	}
	emb, err := r.Embed("abc")
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	if len(emb.Embedding) != r.Config().Dim || emb.TokenCount != 5 {
		t.Fatalf("embedding=%d tokens=%d", len(emb.Embedding), emb.TokenCount)
	}
	var norm float64
	for _, v := range emb.Embedding {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite embedding %v", v)
		}
		norm += float64(v * v)
	}
	if math.Abs(math.Sqrt(norm)-1) > 1e-4 {
		t.Fatalf("embedding norm = %v, want 1", math.Sqrt(norm))
	}
	if _, err := r.Generate("hello", DefaultGenerationOptions()); err == nil {
		t.Fatal("embedding model unexpectedly generated")
	}
}

func TestBERTFloatBatchPreferenceHonorsArchitectureAndOverride(t *testing.T) {
	t.Setenv("GOPHERLLM_Q8_ACTIVATIONS", "")
	granite := Config{Dim: 768, HiddenDim: 3072, NLayers: 12, NHeads: 12, MaxSeqLen: 512}
	if got, want := bertPreferFloatBatch(granite, BERTWeights{}, 2), hasFastDotF32x4; got != want {
		t.Fatalf("Granite float-batch preference = %v, want %v", got, want)
	}
	if bertPreferFloatBatch(granite, BERTWeights{}, 1) {
		t.Fatal("single-token BERT must retain its established sequential path")
	}
	if got, want := bertPreferFloatBatch(granite, BERTWeights{UseRoPE: true}, 127), false; got != want {
		t.Fatalf("short Nomic float-batch preference = %v, want %v", got, want)
	}
	if got, want := bertPreferFloatBatch(granite, BERTWeights{UseRoPE: true}, 128), hasFastDotF32x4; got != want {
		t.Fatalf("long Nomic float-batch preference = %v, want %v", got, want)
	}
	if bertPreferFloatBatch(Config{Dim: 1024, HiddenDim: 4096, NLayers: 24, NHeads: 16, MaxSeqLen: 8192}, BERTWeights{}, 512) {
		t.Fatal("BGE-style BERT must retain its Q8 batch preference")
	}
	t.Setenv("GOPHERLLM_Q8_ACTIVATIONS", "1")
	if bertPreferFloatBatch(granite, BERTWeights{}, 128) {
		t.Fatal("explicit Q8 activation setting must disable BERT auto-selection")
	}
	t.Setenv("GOPHERLLM_Q8_ACTIVATIONS", "0")
	if bertPreferFloatBatch(granite, BERTWeights{}, 128) {
		t.Fatal("explicit float activation setting must disable BERT auto-selection")
	}
}

func TestLoadAndEmbedTinyNomicBERTModel(t *testing.T) {
	if !ArchitectureSupported("nomic-bert") {
		t.Fatal("nomic-bert must be supported")
	}
	r, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithArch("nomic-bert"))
	if err != nil {
		t.Fatalf("load nomic-bert: %v", err)
	}
	if r.kind != loadedBERT {
		t.Fatalf("kind = %v, want loadedBERT", r.kind)
	}
	emb, err := r.Embed("nomic")
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	if emb.TokenCount != 3 {
		t.Fatalf("token count = %d, want CLS/nomic/SEP", emb.TokenCount)
	}
}

func TestLoadAndEmbedTinyFusedQKVNomicBERTModel(t *testing.T) {
	r, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithFusedQKV("nomic-bert"))
	if err != nil {
		t.Fatalf("load fused nomic-bert: %v", err)
	}
	if !r.bert.Layers[0].HasQKV {
		t.Fatal("fused Nomic QKV tensor was not retained as a fused projection")
	}
	if r.bert.Layers[0].Q.F32 != nil || r.bert.Layers[0].K.F32 != nil || r.bert.Layers[0].V.F32 != nil {
		t.Fatal("fused Nomic QKV unexpectedly loaded split Q/K/V weights")
	}
	emb, err := r.Embed("nomic")
	if err != nil {
		t.Fatalf("embed fused nomic-bert: %v", err)
	}
	if len(emb.Embedding) != r.config.Dim || emb.TokenCount == 0 {
		t.Fatalf("embedding=%d tokens=%d", len(emb.Embedding), emb.TokenCount)
	}
}

func TestEmbedFusedBERTQKVMatchesSplit(t *testing.T) {
	split, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithArch("nomic-bert"))
	if err != nil {
		t.Fatalf("load split nomic-bert: %v", err)
	}
	fused, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithFusedQKV("nomic-bert"))
	if err != nil {
		t.Fatalf("load fused nomic-bert: %v", err)
	}
	tokens := []uint32{3, 4, 5, 6}
	want, err := embedBERTWithMatvec(split.config, split.bert, tokens, matvecBERTSequential)
	if err != nil {
		t.Fatalf("embed split nomic-bert: %v", err)
	}
	got, err := EmbedBERT(fused.config, fused.bert, tokens)
	if err != nil {
		t.Fatalf("embed fused nomic-bert: %v", err)
	}
	if got.TokenCount != want.TokenCount || len(got.Embedding) != len(want.Embedding) {
		t.Fatalf("shape got=%d/%d want=%d/%d", got.TokenCount, len(got.Embedding), want.TokenCount, len(want.Embedding))
	}
	for i := range want.Embedding {
		if d := math.Abs(float64(got.Embedding[i] - want.Embedding[i])); d > 1e-5 {
			t.Fatalf("embedding[%d]: fused=%v split=%v", i, got.Embedding[i], want.Embedding[i])
		}
	}
}

func TestRunnerFusedBERTQKVScratchIsReused(t *testing.T) {
	r, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithFusedQKV("nomic-bert"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Embed("nomic"); err != nil {
		t.Fatal(err)
	}
	if len(r.bertScratch.QKVFlat) == 0 {
		t.Fatal("fused BERT QKV scratch was not retained by Runner")
	}
	if len(r.bertScratch.QFlat) != 0 || len(r.bertScratch.KFlat) != 0 || len(r.bertScratch.VFlat) != 0 {
		t.Fatal("fully fused BERT retained separate Q/K/V activation slabs")
	}
	first := &r.bertScratch.QKVFlat[0]
	if _, err := r.Embed("nomic"); err != nil {
		t.Fatal(err)
	}
	if &r.bertScratch.QKVFlat[0] != first {
		t.Fatal("same-shape fused BERT embedding reallocated QKV scratch")
	}
}

func TestEmbedBERTBatchedMatchesSequential(t *testing.T) {
	for _, arch := range []string{"bert", "nomic-bert"} {
		t.Run(arch, func(t *testing.T) {
			r, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithArch(arch))
			if err != nil {
				t.Fatal(err)
			}
			// The tiny tokenizer intentionally has no merges; use valid token
			// IDs directly so this regression covers a genuinely batched pass.
			tokens := []uint32{3, 4, 5, 6}
			for _, pooling := range []uint32{1, 2} {
				r.bert.PoolingType = pooling
				want, err := embedBERTWithMatvec(r.config, r.bert, tokens, matvecBERTSequential)
				if err != nil {
					t.Fatal(err)
				}
				got, err := EmbedBERT(r.config, r.bert, tokens)
				if err != nil {
					t.Fatal(err)
				}
				if got.TokenCount != want.TokenCount || len(got.Embedding) != len(want.Embedding) {
					t.Fatalf("pooling=%d shape got=%d/%d want=%d/%d", pooling, got.TokenCount, len(got.Embedding), want.TokenCount, len(want.Embedding))
				}
				for i := range want.Embedding {
					if d := math.Abs(float64(got.Embedding[i] - want.Embedding[i])); d > 1e-5 {
						t.Fatalf("pooling=%d value %d: batched=%v sequential=%v", pooling, i, got.Embedding[i], want.Embedding[i])
					}
				}
			}
		})
	}
}

func TestRunnerBERTEmbeddingScratchIsReused(t *testing.T) {
	r, err := RunnerFromGGUFBytes(buildTinyBERTGGUF())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Embed("abc"); err != nil {
		t.Fatal(err)
	}
	if len(r.bertScratch.XFlat) == 0 {
		t.Fatal("runner did not retain BERT embedding scratch")
	}
	first := &r.bertScratch.XFlat[0]
	if _, err := r.Embed("abc"); err != nil {
		t.Fatal(err)
	}
	if &r.bertScratch.XFlat[0] != first {
		t.Fatal("same-shape embedding reallocated BERT scratch")
	}
}

func TestPrecomputeBERTRopeTablesMatchesPerPositionScratch(t *testing.T) {
	config := Config{HeadDim: 8, RopeDimensionCount: 8}
	invFreq := []float32{1, 0.1, 0.01, 0.001}
	var scratch bertEmbeddingScratch
	half, pairs := precomputeBERTRopeTables(config, config.HeadDim, 9, invFreq, 0.75, &scratch)
	if half != 4 || pairs != 4 {
		t.Fatalf("geometry = half %d pairs %d, want 4/4", half, pairs)
	}
	for pos := 0; pos < 9; pos++ {
		var wantSin, wantCos []float32
		wantHalf, wantPairs := prepareRopeScratch(pos, config.HeadDim, config.RopeDimensionCount, invFreq, 0.75, &wantSin, &wantCos)
		if half != wantHalf || pairs != wantPairs {
			t.Fatalf("pos %d geometry = %d/%d, want %d/%d", pos, half, pairs, wantHalf, wantPairs)
		}
		gotSin := scratch.RopeSinFlat[pos*pairs : (pos+1)*pairs]
		gotCos := scratch.RopeCosFlat[pos*pairs : (pos+1)*pairs]
		for i := range pairs {
			if gotSin[i] != wantSin[i] || gotCos[i] != wantCos[i] {
				t.Fatalf("pos %d pair %d = sin/cos %g/%g, want %g/%g", pos, i, gotSin[i], gotCos[i], wantSin[i], wantCos[i])
			}
		}
	}
}

func TestBERTAttentionQuadMatchesIndividual(t *testing.T) {
	const (
		n       = 7
		heads   = 2
		headDim = 8
	)
	q := make([][]float32, n)
	k := make([][]float32, n)
	v := make([][]float32, n)
	for i := range n {
		q[i] = make([]float32, heads*headDim)
		k[i] = make([]float32, heads*headDim)
		v[i] = make([]float32, heads*headDim)
		for j := range q[i] {
			q[i][j] = float32((i+1)*(j%5+1)) / 37
			k[i][j] = float32((i+3)*(j%7-3)) / 41
			v[i][j] = float32((i+5)*(j%11-5)) / 43
		}
	}
	individual := make([][]float32, 4)
	quad := make([][]float32, 4)
	for i := range 4 {
		individual[i] = append([]float32(nil), q[i]...)
		quad[i] = append([]float32(nil), q[i]...)
	}
	for i := range 4 {
		attendBERTOne(individual, k, v, i, n, heads, headDim, 0.125, make([]float32, n))
	}
	attendBERTQuad(quad, k, v, 0, n, heads, headDim, 0.125, make([]float32, 4*n))
	for i := range 4 {
		for j := range individual[i] {
			if quad[i][j] != individual[i][j] {
				t.Fatalf("query %d dim %d = %g, want %g", i, j, quad[i][j], individual[i][j])
			}
		}
	}
}

func TestEmbedBERTParallelAttentionMatchesSequential(t *testing.T) {
	r, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithArch("nomic-bert"))
	if err != nil {
		t.Fatal(err)
	}
	// Nomic-BERT uses RoPE and therefore has no absolute-position table to
	// constrain this direct graph test. 64 tokens crosses the parallel
	// attention threshold and verifies each worker owns its score scratch.
	tokens := make([]uint32, 64)
	for i := range tokens {
		tokens[i] = uint32(3 + i%6)
	}
	want, err := embedBERTWithMatvec(r.config, r.bert, tokens, matvecBERTSequential)
	if err != nil {
		t.Fatal(err)
	}
	var scratch bertEmbeddingScratch
	got, err := embedBERTWithScratch(r.config, r.bert, tokens, matvecBERTBatch, &scratch)
	if err != nil {
		t.Fatal(err)
	}
	if len(scratch.AttentionScoresFlat) == 0 {
		t.Fatal("parallel BERT attention did not retain score scratch")
	}
	firstScores := &scratch.AttentionScoresFlat[0]
	if _, err := embedBERTWithScratch(r.config, r.bert, tokens, matvecBERTBatch, &scratch); err != nil {
		t.Fatal(err)
	}
	if &scratch.AttentionScoresFlat[0] != firstScores {
		t.Fatal("same-shape BERT attention reallocated score scratch")
	}
	for i := range want.Embedding {
		if d := math.Abs(float64(got.Embedding[i] - want.Embedding[i])); d > 1e-5 {
			t.Fatalf("value %d: batched=%v sequential=%v", i, got.Embedding[i], want.Embedding[i])
		}
	}
}

func TestBERTAttentionBLASMatchesGo(t *testing.T) {
	if !hasBERTAttentionBLAS {
		t.Skip("Accelerate unavailable")
	}
	setPerformanceThreads(t, 3)
	split, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithArch("nomic-bert"))
	if err != nil {
		t.Fatal(err)
	}
	defer split.Close()
	fused, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithFusedQKV("nomic-bert"))
	if err != nil {
		t.Fatal(err)
	}
	defer fused.Close()
	const n = 257 // Exercise a partial score tile after crossing the threshold.
	tokens := make([]uint32, n)
	for i := range tokens {
		tokens[i] = uint32(3 + i%6)
	}
	mixed := split.bert
	mixed.Layers = []BERTLayerWeights{fused.bert.Layers[0], split.bert.Layers[0]}
	twoSplit := split.bert
	twoSplit.Layers = []BERTLayerWeights{split.bert.Layers[0], split.bert.Layers[0]}
	for _, shape := range []struct {
		name        string
		model, pure BERTWeights
	}{
		{"split", split.bert, split.bert},
		{"fused", fused.bert, split.bert},
		{"mixed", mixed, twoSplit},
	} {
		t.Run(shape.name, func(t *testing.T) {
			config := split.config
			config.NLayers = len(shape.model.Layers)
			want, err := embedBERTWithMatvec(config, shape.pure, tokens, matvecBERTSequential)
			if err != nil {
				t.Fatal(err)
			}
			scratch := bertEmbeddingScratch{AttentionScoresFlat: make([]float32, 0, bertAttentionBLASScoreFloats+1)}
			got, err := embedBERTGraph(config, shape.model, tokens, matvecBERTBatch, matvecBERTBatch2, &scratch, true)
			if err != nil {
				t.Fatal(err)
			}
			if len(scratch.Attention) != n || len(scratch.AttentionScoresFlat) < 128*n ||
				cap(scratch.AttentionScoresFlat) > bertAttentionBLASScoreFloats {
				t.Fatal("missing or oversized Accelerate attention scratch")
			}
			assertBERTEmbeddingParity(t, got, want, 1e-5)
			reused, err := embedBERTGraph(config, shape.model, tokens[:128], matvecBERTBatch, matvecBERTBatch2, &scratch, true)
			if err != nil {
				t.Fatal(err)
			}
			cold, err := embedBERTWithMatvec(config, shape.pure, tokens[:128], matvecBERTSequential)
			if err != nil {
				t.Fatal(err)
			}
			assertBERTEmbeddingParity(t, reused, cold, 1e-5)
		})
	}
}

func TestBERTAttentionBLASDeclinesNonFiniteOutputs(t *testing.T) {
	if !hasBERTAttentionBLAS {
		t.Skip("Accelerate unavailable")
	}
	const n, heads, dim = 128, 2, 2
	const width = heads * dim
	q, k, v := make([]float32, n*width), make([]float32, n*width), make([]float32, n*width)
	qkv, out := make([]float32, n*3*width), make([]float32, n*width)
	for i := range n {
		q[i*width], k[i*width], v[i*width] = math.MaxFloat32, math.MaxFloat32, 1
		qkv[(3*i)*width], qkv[(3*i+1)*width], qkv[(3*i+2)*width] = math.MaxFloat32, math.MaxFloat32, 1
	}
	var scores []float32
	if attendBERTBLAS(n, heads, dim, q, k, v, nil, out, &scores) {
		t.Fatal("split attention accepted overflowed scores")
	}
	if attendBERTBLAS(n, heads, dim, nil, nil, nil, qkv, out, &scores) {
		t.Fatal("fused attention accepted overflowed scores")
	}
	for i := range n {
		if q[i*width] != math.MaxFloat32 || qkv[3*i*width] != math.MaxFloat32 {
			t.Fatal("Accelerate modified the original query required by the Go fallback")
		}
	}
}

func TestBERTAttentionFallsBackWhenProjectionReplacesRows(t *testing.T) {
	if !hasBERTAttentionBLAS {
		t.Skip("Accelerate unavailable")
	}
	setPerformanceThreads(t, 3)
	r, err := RunnerFromGGUFBytes(buildTinyBERTGGUFWithArch("nomic-bert"))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	tokens := make([]uint32, 129)
	for i := range tokens {
		tokens[i] = uint32(3 + i%6)
	}
	want, err := embedBERTWithMatvec(r.config, r.bert, tokens, matvecBERTSequential)
	if err != nil {
		t.Fatal(err)
	}
	var scratch bertEmbeddingScratch
	detached := false
	replaceQueries := func(w Weight, xs, outs [][]float32, input, output []float32) {
		matvecBERTBatch(w, xs, outs, input, output)
		if len(output) != 0 && &output[0] == &scratch.QFlat[0] {
			detached = true
			for i, row := range outs {
				outs[i] = slices.Clone(row)
				clear(row)
			}
		}
	}
	got, err := embedBERTGraph(r.config, r.bert, tokens, replaceQueries, nil, &scratch, true)
	if err != nil {
		t.Fatal(err)
	}
	if !detached || len(scratch.AttentionScoresFlat) == 0 || len(scratch.AttentionScoresFlat) >= 128*len(tokens) {
		t.Fatal("expected per-worker Go score buffers after replacing query rows")
	}
	assertBERTEmbeddingParity(t, got, want, 1e-5)
}

func assertBERTEmbeddingParity(t *testing.T, got, want EmbeddingResult, tolerance float64) {
	t.Helper()
	if got.TokenCount != want.TokenCount || len(got.Embedding) != len(want.Embedding) {
		t.Fatalf("embedding shape differs: got %d × %d, want %d × %d", got.TokenCount, len(got.Embedding), want.TokenCount, len(want.Embedding))
	}
	var delta, dot, aa, bb float64
	for i, value := range got.Embedding {
		a, b := float64(value), float64(want.Embedding[i])
		delta = max(delta, math.Abs(a-b))
		dot += a * b
		aa += a * a
		bb += b * b
	}
	cosine := dot / math.Sqrt(aa*bb)
	if !(delta <= tolerance) || !(cosine >= 1-1e-8) {
		t.Fatalf("embedding changed beyond tolerance: max delta %g, cosine %.12f", delta, cosine)
	}
	t.Logf("%d tokens: max delta %.8g, cosine %.12f", got.TokenCount, delta, cosine)
}

func TestBERTCheckpointAcceleratedParity(t *testing.T) {
	path := os.Getenv("GOPHERLLM_BENCH_EMBED_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_BENCH_EMBED_MODEL to a BERT or Nomic-BERT GGUF")
	}
	r, _, err := RunnerFromPath(path)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.kind != loadedBERT {
		t.Fatalf("expected BERT, got architecture %q", r.config.Arch)
	}
	for _, units := range []int{1, 16, 44, 120} {
		prompt := strings.Repeat("semantic retrieval benchmark ", units)
		tokens := r.tok.Encode(prompt)
		if r.config.MaxSeqLen > 0 && len(tokens) > r.config.MaxSeqLen {
			continue
		}
		matvec, paired := bertBatchMatvec(matvecBERTBatch), bertBatchMatvec2(matvecBERTBatch2)
		if bertPreferFloatBatch(r.config, r.bert, len(tokens)) {
			matvec, paired = matvecBERTBatchNoQ8, matvecBERTBatch2NoQ8
		}
		previous := func(w Weight, xs, outs [][]float32, _, _ []float32) {
			matvec(w, xs, outs, nil, nil)
		}
		want, err := embedBERTGraph(r.config, r.bert, tokens, previous, paired, nil, false)
		if err != nil {
			t.Fatal(err)
		}
		got, err := r.Embed(prompt)
		if err != nil {
			t.Fatal(err)
		}
		assertBERTEmbeddingParity(t, got, want, 1e-5)
	}
}

func TestEmbedBERTPoolingModes(t *testing.T) {
	config := Config{Dim: 2, NHeads: 1, HeadDim: 2}
	weights := BERTWeights{
		TokenEmbd:     Weight{F32: []float32{1, -1, -1, 1}},
		PositionEmbd:  Weight{F32: make([]float32, 4)},
		EmbeddingNorm: []float32{1, 1},
		Epsilon:       1e-5,
		PoolingType:   1,
	}
	mean, err := EmbedBERT(config, weights, []uint32{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(mean.Embedding[0])) > 1e-5 || math.Abs(float64(mean.Embedding[1])) > 1e-5 {
		t.Fatalf("mean pooling = %v, want zero", mean.Embedding)
	}
	weights.PoolingType = 2
	cls, err := EmbedBERT(config, weights, []uint32{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if cls.Embedding[0] <= 0 || cls.Embedding[1] >= 0 {
		t.Fatalf("CLS pooling = %v, want first token direction", cls.Embedding)
	}
}
