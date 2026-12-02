package engine

import (
	"fmt"
	"io"
	"math"
	"os"
	"sync/atomic"
)

// BERTWeights is the encoder-only transformer graph used by GGUF BERT
// embeddings, including Nomic Embed and Granite Embedding models. Unlike the
// causal decoder graph, BERT attends over the complete input in both
// directions and uses LayerNorm after each residual addition.
type BERTWeights struct {
	TokenEmbd     Weight
	PositionEmbd  Weight
	TokenTypes    []float32
	EmbeddingNorm []float32
	EmbeddingBias []float32
	Layers        []BERTLayerWeights
	Epsilon       float32
	PoolingType   uint32
	UseRoPE       bool
}

type BERTLayerWeights struct {
	Q, K, V, Output Weight
	// QKV holds a single [Q; K; V] projection when the GGUF stores the
	// attention projections fused.  Nomic Embed v1.5 uses this layout: its
	// attn_qkv.weight has 3*Dim output rows instead of separate q/k/v tensors.
	QKV                          Weight
	HasQKV                       bool
	QB, KB, VB, QKVB, OutputB    []float32
	AttentionNorm, AttentionBias []float32
	FFNUp, FFNDown, FFNGate      Weight
	FFNUpB, FFNDownB             []float32
	OutputNorm, OutputBias       []float32
}

// bertEmbeddingScratch retains the encoder activation slabs for Runner.Embed.
// A Runner serializes embeddings with genLock, so these are safe to reuse and
// avoid re-allocating several MiB for every repeated API embedding request.
// The exported EmbedBERT function supplies a short-lived instance instead.
type bertEmbeddingScratch struct {
	XFlat, QFlat, KFlat, VFlat, QKVFlat, HiddenFlat, GateFlat []float32
	X, Q, K, V, QKV, Hidden, Gate, Attention                  [][]float32
	Position, RopeSinFlat, RopeCosFlat, Scores                []float32
	AttentionScoresFlat                                       []float32
	attentionScoreNext                                        int64
	// The FFN activation callback is initialized once per reusable scratch.
	// Reusing it avoids one escaping closure (which otherwise captures a large
	// BERT layer value) per layer and embedding request.
	activationHidden [][]float32
	activationGate   [][]float32
	activationBias   []float32
	activationGated  bool
	activationFn     func(start, end int)
}

func (s *bertEmbeddingScratch) activateFFNRange(start, end int) {
	for i := start; i < end; i++ {
		addInPlace(s.activationHidden[i], s.activationBias)
		if s.activationGated {
			for j := range s.activationHidden[i] {
				s.activationHidden[i][j] *= s.activationGate[i][j] / (1 + float32(math.Exp(float64(-s.activationGate[i][j]))))
			}
			continue
		}
		for j := range s.activationHidden[i] {
			s.activationHidden[i][j] = geluExact(s.activationHidden[i][j])
		}
	}
}

const (
	maxReusableBERTScratchBytes  int64 = 128 << 20
	bertAttentionBLASScoreFloats       = 1 << 20
)

func bertCanAccelerateAttention(n int) bool {
	return hasBERTAttentionBLAS && n >= 128 && n <= 8192
}

func bertAttentionScoreWidth() int {
	if hasFastDotF32x4 {
		return 4
	}
	return 1
}

func reusableBERTScratch(n, dim, hidden int, useGate, hasFusedQKV, allFusedQKV bool) bool {
	if n <= 0 || dim <= 0 || hidden < 0 {
		return false
	}
	// X and the FFN output are always needed. Separate Q/K/V slabs are only
	// needed when at least one layer does not use the fused Nomic projection.
	values := int64(n) * (int64(dim) + int64(hidden))
	if !allFusedQKV {
		values += int64(n) * int64(dim) * 3
	}
	if hasFusedQKV {
		// The combined projection is transient (it is split into Q/K/V before
		// attention), but retaining it in Runner scratch avoids a large
		// per-request allocation for Nomic's fused QKV tensor.
		values += int64(n) * int64(dim) * 3
	}
	if useGate {
		values += int64(n) * int64(hidden)
	}
	// Parallel attention needs one independent score row per dispatched chunk.
	// On Apple Silicon the worker pool may over-dispatch up to 8x to balance
	// performance and efficiency cores.
	scoreSlots := min(numThreads(), n)
	if oversubscribeDispatch.Load() && n >= scoreSlots*128 {
		scoreSlots *= 8
	}
	scores := int64(scoreSlots) * int64(n) * int64(bertAttentionScoreWidth())
	if bertCanAccelerateAttention(n) {
		scores = max(scores, bertAttentionBLASScoreFloats)
	}
	values += scores
	return values*4 <= maxReusableBERTScratchBytes
}

// LoadBERTModel loads an encoder-only BERT or Nomic-BERT GGUF. Both use the
// same canonical tensor names; their architecture-specific metadata namespace
// is read from ConfigFromGGUF. This makes Nomic and Granite embedding models
// usable by /embeddings and the history-RAG index without treating them as
// chat models.
func LoadBERTModel(data []byte, gguf *GGUFFile, borrowQuantized, prepareQuantized, useMetal bool, logw io.Writer, outOfCore ...bool) (Config, BERTWeights, error) {
	if logw == nil {
		logw = io.Discard
	}
	config := ConfigFromGGUF(gguf)
	if config.Dim <= 0 || config.NLayers <= 0 || config.NHeads <= 0 || config.HiddenDim <= 0 {
		return config, BERTWeights{}, fmt.Errorf("invalid bert configuration: dim=%d layers=%d heads=%d hidden=%d", config.Dim, config.NLayers, config.NHeads, config.HiddenDim)
	}
	if config.HeadDim <= 0 || config.HeadDim*config.NHeads != config.Dim {
		return config, BERTWeights{}, fmt.Errorf("invalid bert attention shape: dim=%d heads=%d head_dim=%d", config.Dim, config.NHeads, config.HeadDim)
	}
	tensors := indexTensors(gguf)
	inferred := inferTensorSizes(data, gguf)
	lazyScalarWeights := len(outOfCore) > 0 && outOfCore[0]
	load := func(name string) (Weight, error) {
		return loadWeight(data, gguf.DataOffset, name, tensors, inferred, false, borrowQuantized, prepareQuantized, useMetal, lazyScalarWeights)
	}

	tokenEmbd, err := load("token_embd.weight")
	if err != nil {
		return config, BERTWeights{}, err
	}
	var positionEmbd Weight
	if config.Arch == "bert" {
		positionEmbd, err = load("position_embd.weight")
		if err != nil {
			return config, BERTWeights{}, err
		}
	}
	embeddingNorm, err := loadF32Vec(data, gguf.DataOffset, "token_embd_norm.weight", tensors, inferred)
	if err != nil {
		return config, BERTWeights{}, err
	}
	embeddingBias := loadOptionalF32Vec(data, gguf.DataOffset, "token_embd_norm.bias", tensors, inferred, config.Dim)
	tokenTypes := loadOptionalF32VecNil(data, gguf.DataOffset, "token_types.weight", tensors, inferred)

	layers := make([]BERTLayerWeights, 0, config.NLayers)
	for l := range config.NLayers {
		prefix := fmt.Sprintf("blk.%d.", l)
		var q, k, v, qkv Weight
		hasQKV := false
		if info, ok := tensors[prefix+"attn_qkv.weight"]; ok {
			if len(info.Dims) != 2 || int(info.Dims[0]) != config.Dim || int(info.Dims[1]) != 3*config.Dim {
				return config, BERTWeights{}, fmt.Errorf("invalid fused BERT QKV shape for layer %d: got %v, want [%d %d]", l, info.Dims, config.Dim, 3*config.Dim)
			}
			qkv, err = load(prefix + "attn_qkv.weight")
			if err != nil {
				return config, BERTWeights{}, err
			}
			hasQKV = true
		} else {
			q, err = load(prefix + "attn_q.weight")
			if err != nil {
				return config, BERTWeights{}, err
			}
			k, err = load(prefix + "attn_k.weight")
			if err != nil {
				return config, BERTWeights{}, err
			}
			v, err = load(prefix + "attn_v.weight")
			if err != nil {
				return config, BERTWeights{}, err
			}
		}
		output, err := load(prefix + "attn_output.weight")
		if err != nil {
			return config, BERTWeights{}, err
		}
		ffnUp, err := load(prefix + "ffn_up.weight")
		if err != nil {
			return config, BERTWeights{}, err
		}
		ffnDown, err := load(prefix + "ffn_down.weight")
		if err != nil {
			return config, BERTWeights{}, err
		}
		var ffnGate Weight
		if config.Arch == "nomic-bert" {
			ffnGate, err = load(prefix + "ffn_gate.weight")
			if err != nil {
				return config, BERTWeights{}, err
			}
		}
		attentionNorm, err := loadF32Vec(data, gguf.DataOffset, prefix+"attn_output_norm.weight", tensors, inferred)
		if err != nil {
			return config, BERTWeights{}, err
		}
		outputNorm, err := loadF32Vec(data, gguf.DataOffset, prefix+"layer_output_norm.weight", tensors, inferred)
		if err != nil {
			return config, BERTWeights{}, err
		}
		layers = append(layers, BERTLayerWeights{
			Q: q, K: k, V: v, QKV: qkv, HasQKV: hasQKV, Output: output,
			QB:            loadOptionalF32Vec(data, gguf.DataOffset, prefix+"attn_q.bias", tensors, inferred, config.Dim),
			KB:            loadOptionalF32Vec(data, gguf.DataOffset, prefix+"attn_k.bias", tensors, inferred, config.Dim),
			VB:            loadOptionalF32Vec(data, gguf.DataOffset, prefix+"attn_v.bias", tensors, inferred, config.Dim),
			QKVB:          loadOptionalF32Vec(data, gguf.DataOffset, prefix+"attn_qkv.bias", tensors, inferred, 3*config.Dim),
			OutputB:       loadOptionalF32Vec(data, gguf.DataOffset, prefix+"attn_output.bias", tensors, inferred, config.Dim),
			AttentionNorm: attentionNorm,
			AttentionBias: loadOptionalF32Vec(data, gguf.DataOffset, prefix+"attn_output_norm.bias", tensors, inferred, config.Dim),
			FFNUp:         ffnUp, FFNDown: ffnDown, FFNGate: ffnGate,
			FFNUpB:     loadOptionalF32Vec(data, gguf.DataOffset, prefix+"ffn_up.bias", tensors, inferred, config.HiddenDim),
			FFNDownB:   loadOptionalF32Vec(data, gguf.DataOffset, prefix+"ffn_down.bias", tensors, inferred, config.Dim),
			OutputNorm: outputNorm,
			OutputBias: loadOptionalF32Vec(data, gguf.DataOffset, prefix+"layer_output_norm.bias", tensors, inferred, config.Dim),
		})
		if l == 0 || l+1 == config.NLayers || (l+1)%8 == 0 {
			fmt.Fprintf(logw, "  Loaded BERT layer %d/%d\n", l+1, config.NLayers)
		}
	}
	epsilon := gguf.GetF32(config.Arch+".attention.layer_norm_epsilon", 1e-5)
	if epsilon <= 0 {
		epsilon = 1e-5
	}
	return config, BERTWeights{
		TokenEmbd: tokenEmbd, PositionEmbd: positionEmbd, TokenTypes: tokenTypes,
		EmbeddingNorm: embeddingNorm, EmbeddingBias: embeddingBias, Layers: layers,
		Epsilon: epsilon, PoolingType: gguf.GetU32(config.Arch+".pooling_type", 1), UseRoPE: config.Arch == "nomic-bert",
	}, nil
}

func (r *Runner) embedBERT(text string) (EmbeddingResult, error) {
	tokens := r.tok.Encode(text)
	if len(tokens) == 0 {
		return EmbeddingResult{}, fmt.Errorf("embed: input tokenised to zero tokens")
	}
	if r.config.MaxSeqLen > 0 && len(tokens) > r.config.MaxSeqLen {
		return EmbeddingResult{}, fmt.Errorf("embed: input (%d tokens) exceeds the model's context length (%d)", len(tokens), r.config.MaxSeqLen)
	}
	var scratch *bertEmbeddingScratch
	hasFusedQKV := bertHasFusedQKV(r.bert)
	if reusableBERTScratch(len(tokens), r.config.Dim, r.config.HiddenDim, r.bert.UseRoPE, hasFusedQKV, bertAllLayersHaveFusedQKV(r.bert)) {
		scratch = &r.bertScratch
	}
	matvec := bertBatchMatvec(matvecBERTBatch)
	matvec2 := bertBatchMatvec2(matvecBERTBatch2)
	if bertPreferFloatBatch(r.config, r.bert, len(tokens)) {
		// On Apple Silicon, the selected embedding geometry and long Nomic
		// prompts run their row-stationary projections faster after dequantization:
		// NEON's four-token float dot reuses every decoded row effectively,
		// while Q8K pays activation quantization plus per-token scale/min work.
		// This is intentionally a per-Runner choice, never a write to the
		// process-wide useQ8Activations flag.
		matvec = matvecBERTBatchNoQ8
		matvec2 = matvecBERTBatch2NoQ8
	}
	if r.outOfCore {
		// Batching trades more pages held concurrently for speed. The OOC path
		// intentionally streams one activation at a time so the VM can evict
		// cold model pages between projections.
		matvec = matvecBERTSequential
		matvec2 = nil
	}
	return embedBERTGraph(r.config, r.bert, tokens, matvec, matvec2, scratch, !r.outOfCore)
}

// bertPreferFloatBatch selects the faster local BERT projection backend on
// arm64. Granite Embedding 278m's Q6_K-heavy encoder benefits at every batch
// length; Nomic crosses over at a measured long-prompt threshold. BGE-M3 stays
// on Q8 because its relative result is model- and load-dependent. Explicit user
// configuration remains authoritative, including
// GOPHERLLM_Q8_ACTIVATIONS=0 for all models.
func bertPreferFloatBatch(config Config, weights BERTWeights, tokens int) bool {
	switch os.Getenv("GOPHERLLM_Q8_ACTIVATIONS") {
	case "0", "1":
		return false
	}
	if !hasFastDotF32x4 || tokens < 2 {
		return false
	}
	// Nomic's Q8/SDOT path wins on short prompts, but its float/NEON path
	// overtakes it once the batched traversal reaches roughly 128 tokens.
	// Keep the threshold deliberately conservative so chat-sized retrieval
	// queries retain their lower Q8 latency.
	if weights.UseRoPE {
		return tokens >= 128
	}
	// GGUF "bert" covers both Granite and BGE, so architecture alone is too
	// broad. This is Granite Embedding's stable published tensor geometry; the
	// context cap distinguishes it from unrelated 768-wide encoders.
	return config.Dim == 768 && config.HiddenDim == 3072 && config.NLayers == 12 &&
		config.NHeads == 12 && config.MaxSeqLen > 0 && config.MaxSeqLen <= 512
}

func bertHasFusedQKV(weights BERTWeights) bool {
	for i := range weights.Layers {
		if weights.Layers[i].HasQKV {
			return true
		}
	}
	return false
}

// bertAllLayersHaveFusedQKV identifies Nomic-style models where every layer
// writes Q, K, and V into one [Q;K;V] activation. Such a model does not need
// separate Q/K/V backing slabs: the views can point at that combined output.
func bertAllLayersHaveFusedQKV(weights BERTWeights) bool {
	if len(weights.Layers) == 0 {
		return false
	}
	for i := range weights.Layers {
		if !weights.Layers[i].HasQKV {
			return false
		}
	}
	return true
}

func reuseBERTViews(views *[][]float32, n int) [][]float32 {
	if cap(*views) < n {
		*views = make([][]float32, n)
	} else {
		*views = (*views)[:n]
		clear((*views)[n:cap(*views)])
	}
	return *views
}

func (s *bertEmbeddingScratch) prepareParallelAttentionScores(n int) {
	slots := min(numThreads(), n)
	if oversubscribeDispatch.Load() && n >= slots*128 {
		slots *= 8
	}
	ensureLenNoClear(&s.AttentionScoresFlat, slots*n*bertAttentionScoreWidth())
	atomic.StoreInt64(&s.attentionScoreNext, 0)
}

func (s *bertEmbeddingScratch) nextParallelAttentionScores(n int) []float32 {
	slot := int(atomic.AddInt64(&s.attentionScoreNext, 1) - 1)
	width := n * bertAttentionScoreWidth()
	return s.AttentionScoresFlat[slot*width : (slot+1)*width]
}

// precomputeBERTRopeTables materializes Nomic-BERT's position-only RoPE
// coefficients once for the complete embedding sequence. RoPE is identical in
// every transformer layer; recomputing the same Sincos values inside each
// layer was needless work for long inputs. The arithmetic deliberately matches
// prepareRopeScratch bit-for-bit.
func precomputeBERTRopeTables(config Config, headDim, n int, invFreq []float32, mscale float32, scratch *bertEmbeddingScratch) (int, int) {
	ropeDim := config.RopeDimensionCount
	if ropeDim <= 0 || ropeDim > headDim {
		ropeDim = headDim
	}
	ropeDim -= ropeDim % 2
	half := ropeDim / 2
	if half <= 0 {
		return 0, 0
	}
	pairs := min(half, len(invFreq))
	if pairs <= 0 || n <= 0 {
		return half, 0
	}
	ensureLenNoClear(&scratch.RopeSinFlat, n*pairs)
	ensureLenNoClear(&scratch.RopeCosFlat, n*pairs)
	if mscale == 0 {
		mscale = 1
	}
	for pos := range n {
		sin := scratch.RopeSinFlat[pos*pairs : (pos+1)*pairs]
		cos := scratch.RopeCosFlat[pos*pairs : (pos+1)*pairs]
		for i := range pairs {
			angle := float64(float32(pos) * invFreq[i])
			s, c := math.Sincos(angle)
			sin[i] = float32(s) * mscale
			cos[i] = float32(c) * mscale
		}
	}
	return half, pairs
}

func attendBERTOne(q, k, v [][]float32, i, n, nHeads, headDim int, scale float32, scores []float32) {
	scores = scores[:n]
	for h := range nHeads {
		off := h * headDim
		query := q[i][off : off+headDim]
		maxScore := float32(-math.MaxFloat32)
		for j := range n {
			scores[j] = DotF32(query, k[j][off:off+headDim]) * scale
			maxScore = max(maxScore, scores[j])
		}
		denom := float32(0)
		for j := range n {
			scores[j] = float32(math.Exp(float64(scores[j] - maxScore)))
			denom += scores[j]
		}
		// The old implementation started each attention output at zero. Clear
		// only after the query has been fully consumed so the same
		// zero-output behavior is retained for non-finite/degenerate rows.
		clear(query)
		if denom > 0 {
			for j := range n {
				AxpyF32(query, scores[j]/denom, v[j][off:off+headDim])
			}
		}
	}
}

// attendBERTQuad keeps all score arithmetic query-local and identical to four
// calls to attendBERTOne. It only shares a V row during the final weighted sum,
// where ARM's axpyF32x4 loads it once for four independent outputs.
func attendBERTQuad(q, k, v [][]float32, i0, n, nHeads, headDim int, scale float32, scores []float32) {
	s0 := scores[0*n : 1*n]
	s1 := scores[1*n : 2*n]
	s2 := scores[2*n : 3*n]
	s3 := scores[3*n : 4*n]
	for h := range nHeads {
		off := h * headDim
		q0 := q[i0][off : off+headDim]
		q1 := q[i0+1][off : off+headDim]
		q2 := q[i0+2][off : off+headDim]
		q3 := q[i0+3][off : off+headDim]
		m0, m1, m2, m3 := float32(-math.MaxFloat32), float32(-math.MaxFloat32), float32(-math.MaxFloat32), float32(-math.MaxFloat32)
		for j := range n {
			key := k[j][off : off+headDim]
			// arm64's four-way NEON dot keeps this shared key row in registers.
			// It has the same per-query reduction order as DotF32, so only the
			// K-row loads and call overhead change; scores and softmax remain
			// byte-identical to four individual attention calls.
			a, b, c, d := dotF32x4(&q0[0], &q1[0], &q2[0], &q3[0], &key[0], headDim)
			a, b, c, d = a*scale, b*scale, c*scale, d*scale
			s0[j], s1[j], s2[j], s3[j] = a, b, c, d
			m0, m1, m2, m3 = max(m0, a), max(m1, b), max(m2, c), max(m3, d)
		}
		var d0, d1, d2, d3 float32
		for j := range n {
			s0[j] = float32(math.Exp(float64(s0[j] - m0)))
			s1[j] = float32(math.Exp(float64(s1[j] - m1)))
			s2[j] = float32(math.Exp(float64(s2[j] - m2)))
			s3[j] = float32(math.Exp(float64(s3[j] - m3)))
			d0, d1, d2, d3 = d0+s0[j], d1+s1[j], d2+s2[j], d3+s3[j]
		}
		clear(q0)
		clear(q1)
		clear(q2)
		clear(q3)
		if d0 > 0 && d1 > 0 && d2 > 0 && d3 > 0 {
			for j := range n {
				value := v[j][off : off+headDim]
				axpyF32x4(&q0[0], &q1[0], &q2[0], &q3[0], s0[j]/d0, s1[j]/d1, s2[j]/d2, s3[j]/d3, &value[0], headDim)
			}
			continue
		}
		if d0 > 0 {
			for j := range n {
				AxpyF32(q0, s0[j]/d0, v[j][off:off+headDim])
			}
		}
		if d1 > 0 {
			for j := range n {
				AxpyF32(q1, s1[j]/d1, v[j][off:off+headDim])
			}
		}
		if d2 > 0 {
			for j := range n {
				AxpyF32(q2, s2[j]/d2, v[j][off:off+headDim])
			}
		}
		if d3 > 0 {
			for j := range n {
				AxpyF32(q3, s3[j]/d3, v[j][off:off+headDim])
			}
		}
	}
}

// bertBatchMatvec lets the BERT graph use one batched matrix traversal per
// projection while retaining a serial reference implementation for numerical
// regression tests and Metal-only fallbacks.
type bertBatchMatvec func(Weight, [][]float32, [][]float32, []float32, []float32)

// bertBatchMatvec2 handles two independent projections sharing the same input
// batch. Nomic's gated FFN uses it to quantize X once and execute one combined
// worker dispatch on supported CPU weights.
type bertBatchMatvec2 func(Weight, Weight, [][]float32, [][]float32, [][]float32)

func matvecBERTSequential(w Weight, xs, outs [][]float32, _, _ []float32) {
	for i := range xs {
		w.MatvecInto(xs[i], &outs[i])
	}
}

// matvecBERTBatch keeps a direct Metal projection on its established
// single-token route because the Metal backend currently exposes matvec, not
// matmul. CPU quantized and F32 weights use the batched prefill kernel, which
// dequantizes/streams every row once for the whole embedding sequence.
func matvecBERTBatch(w Weight, xs, outs [][]float32, input, output []float32) {
	if len(xs) < 2 || metalWeightUsesDirect(w.Metal) {
		matvecBERTSequential(w, xs, outs, nil, nil)
		return
	}
	matvecBatchSlabs(w, xs, outs, input, output)
}

// matvecBERTBatchNoQ8 has the same batched traversal as matvecBERTBatch but
// keeps quantized rows in the float/NEON path selected by bertPreferFloatBatch.
func matvecBERTBatchNoQ8(w Weight, xs, outs [][]float32, input, output []float32) {
	if len(xs) < 2 || metalWeightUsesDirect(w.Metal) {
		matvecBERTSequential(w, xs, outs, nil, nil)
		return
	}
	matvecBatchWithQ8AndSlabs(w, xs, outs, false, input, output)
}

func matvecBERTBatch2(a, b Weight, xs, aOut, bOut [][]float32) {
	if len(xs) < 2 || metalWeightUsesDirect(a.Metal) || metalWeightUsesDirect(b.Metal) {
		matvecBERTSequential(a, xs, aOut, nil, nil)
		matvecBERTSequential(b, xs, bOut, nil, nil)
		return
	}
	matvecBatch2(a, b, xs, aOut, bOut)
}

func matvecBERTBatch2NoQ8(a, b Weight, xs, aOut, bOut [][]float32) {
	if len(xs) < 2 || metalWeightUsesDirect(a.Metal) || metalWeightUsesDirect(b.Metal) {
		matvecBERTSequential(a, xs, aOut, nil, nil)
		matvecBERTSequential(b, xs, bOut, nil, nil)
		return
	}
	matvecBatch2NoQ8(a, b, xs, aOut, bOut)
}

// EmbedBERT executes one full bidirectional BERT encoder pass and applies the
// GGUF pooling mode (mean=1, CLS=2). It intentionally has no KV cache: every
// token needs to see all other tokens in the input.
func EmbedBERT(config Config, weights BERTWeights, tokens []uint32) (EmbeddingResult, error) {
	matvec := bertBatchMatvec(matvecBERTBatch)
	matvec2 := bertBatchMatvec2(matvecBERTBatch2)
	if bertPreferFloatBatch(config, weights, len(tokens)) {
		matvec = matvecBERTBatchNoQ8
		matvec2 = matvecBERTBatch2NoQ8
	}
	return embedBERTGraph(config, weights, tokens, matvec, matvec2, nil, true)
}

// embedBERTWithMatvec keeps the encoder graph independent from its projection
// strategy. The production path batches F32/quantized rows; tests use the
// single-token projection strategy as an exact graph-level regression oracle.
func embedBERTWithMatvec(config Config, weights BERTWeights, tokens []uint32, matvec bertBatchMatvec) (EmbeddingResult, error) {
	return embedBERTWithScratch(config, weights, tokens, matvec, nil)
}

func embedBERTWithScratch(config Config, weights BERTWeights, tokens []uint32, matvec bertBatchMatvec, scratch *bertEmbeddingScratch) (EmbeddingResult, error) {
	return embedBERTWithScratchWithPair(config, weights, tokens, matvec, nil, scratch)
}

func embedBERTWithScratchWithPair(config Config, weights BERTWeights, tokens []uint32, matvec bertBatchMatvec, matvec2 bertBatchMatvec2, scratch *bertEmbeddingScratch) (EmbeddingResult, error) {
	return embedBERTGraph(config, weights, tokens, matvec, matvec2, scratch, false)
}

func embedBERTGraph(config Config, weights BERTWeights, tokens []uint32, matvec bertBatchMatvec, matvec2 bertBatchMatvec2, scratch *bertEmbeddingScratch, allowAttentionBLAS bool) (EmbeddingResult, error) {
	n := len(tokens)
	if n == 0 {
		return EmbeddingResult{}, fmt.Errorf("embed: no tokens")
	}
	dim := config.Dim
	if !weights.UseRoPE {
		positionRows := weights.PositionEmbd.Rows
		if weights.PositionEmbd.F32 != nil && dim > 0 {
			positionRows = len(weights.PositionEmbd.F32) / dim
		}
		if positionRows < n {
			return EmbeddingResult{}, fmt.Errorf("embed: input (%d tokens) exceeds position embeddings", n)
		}
	}
	if scratch == nil {
		scratch = &bertEmbeddingScratch{}
	}
	x := reuseBatchViews(&scratch.XFlat, &scratch.X, n, dim)
	ensureLenNoClear(&scratch.Position, dim)
	position := scratch.Position
	for i, token := range tokens {
		weights.TokenEmbd.RowInto(int(token), dim, &x[i])
		if !weights.UseRoPE {
			weights.PositionEmbd.RowInto(i, dim, &position)
			addInPlace(x[i], position)
		}
		if len(weights.TokenTypes) >= dim {
			addInPlace(x[i], weights.TokenTypes[:dim])
		}
		layerNormInto(x[i], weights.EmbeddingNorm, weights.EmbeddingBias, weights.Epsilon, &x[i])
	}

	headDim := config.HeadDim
	scale := float32(1 / math.Sqrt(float64(headDim)))
	var ropeInv []float32
	ropeMscale := float32(1)
	ropeHalf, ropePairs := 0, 0
	if weights.UseRoPE {
		ropeInv, ropeMscale = buildRopeInvFreq(config, headDim)
		ropeHalf, ropePairs = precomputeBERTRopeTables(config, headDim, n, ropeInv, ropeMscale, scratch)
	}
	hasFusedQKV := bertHasFusedQKV(weights)
	allFusedQKV := bertAllLayersHaveFusedQKV(weights)
	var q, k, v [][]float32
	if allFusedQKV {
		q = reuseBERTViews(&scratch.Q, n)
		k = reuseBERTViews(&scratch.K, n)
		v = reuseBERTViews(&scratch.V, n)
	} else {
		q = reuseBatchViews(&scratch.QFlat, &scratch.Q, n, dim)
		k = reuseBatchViews(&scratch.KFlat, &scratch.K, n, dim)
		v = reuseBatchViews(&scratch.VFlat, &scratch.V, n, dim)
	}
	var qkv [][]float32
	if hasFusedQKV {
		qkv = reuseBatchViews(&scratch.QKVFlat, &scratch.QKV, n, 3*dim)
	}
	hidden := reuseBatchViews(&scratch.HiddenFlat, &scratch.Hidden, n, config.HiddenDim)
	var attention [][]float32
	var attentionFlat []float32
	if allowAttentionBLAS && bertCanAccelerateAttention(n) && config.NHeads > 1 &&
		headDim > 0 && dim%config.NHeads == 0 && dim/config.NHeads == headDim && config.HiddenDim >= dim {
		// The FFN does not consume its output slab until attention and
		// the residual projection are complete. Reuse it for a disjoint
		// attention output even when Q/K/V share a backing allocation.
		attention = reuseBERTViews(&scratch.Attention, n)
		attentionFlat = scratch.HiddenFlat[:n*dim]
		for i := range n {
			attention[i] = attentionFlat[i*dim : (i+1)*dim : (i+1)*dim]
		}
		if cap(scratch.AttentionScoresFlat) > bertAttentionBLASScoreFloats {
			// A previous long request may have used larger Go score scratch.
			// Drop that slab before retaining the bounded Accelerate tile.
			scratch.AttentionScoresFlat = nil
		}
	} else {
		clear(scratch.Attention)
	}
	var gate [][]float32
	if weights.UseRoPE {
		gate = reuseBatchViews(&scratch.GateFlat, &scratch.Gate, n, config.HiddenDim)
	}
	for l, layer := range weights.Layers {
		var fusedFlat, qFlat, kFlat, vFlat []float32
		if layer.HasQKV {
			fusedFlat = scratch.QKVFlat
			matvec(layer.QKV, x, qkv, scratch.XFlat, fusedFlat)
			for i := range n {
				// Q/K/V are consumed in-place below. Reusing the three contiguous
				// QKV output regions avoids copying 3*Dim values per token and
				// layer for Nomic's fused attention projection.
				q[i] = qkv[i][:dim:dim]
				k[i] = qkv[i][dim : 2*dim : 2*dim]
				v[i] = qkv[i][2*dim : 3*dim : 3*dim]
			}
		} else {
			if l > 0 && weights.Layers[l-1].HasQKV {
				// Switch back to the split backing slabs after a fused
				// layer rewired the per-token row views.
				q = reuseBatchViews(&scratch.QFlat, &scratch.Q, n, dim)
				k = reuseBatchViews(&scratch.KFlat, &scratch.K, n, dim)
				v = reuseBatchViews(&scratch.VFlat, &scratch.V, n, dim)
			}
			qFlat, kFlat, vFlat = scratch.QFlat, scratch.KFlat, scratch.VFlat
			matvec(layer.Q, x, q, scratch.XFlat, qFlat)
			matvec(layer.K, x, k, scratch.XFlat, kFlat)
			matvec(layer.V, x, v, scratch.XFlat, vFlat)
		}
		for i := range n {
			if layer.HasQKV {
				if len(layer.QKVB) >= 3*dim {
					addInPlace(q[i], layer.QKVB[:dim])
					addInPlace(k[i], layer.QKVB[dim:2*dim])
					addInPlace(v[i], layer.QKVB[2*dim:])
				}
			} else {
				addInPlace(q[i], layer.QB)
				addInPlace(k[i], layer.KB)
				addInPlace(v[i], layer.VB)
			}
			if weights.UseRoPE {
				start := i * ropePairs
				sin := scratch.RopeSinFlat[start : start+ropePairs]
				cos := scratch.RopeCosFlat[start : start+ropePairs]
				applyPreparedRope(q[i], headDim, config.NHeads, ropeHalf, ropePairs, sin, cos, false)
				applyPreparedRope(k[i], headDim, config.NHeads, ropeHalf, ropePairs, sin, cos, false)
			}
		}
		attentionRows, attentionSlab := q, qFlat
		var contiguous bool
		if attentionFlat != nil {
			// A projection may replace a row when its output shape differs
			// from the supplied view. Accelerate reads the backing slabs.
			if layer.HasQKV {
				_, contiguous = batchRowsInSlab(qkv, 3*dim, fusedFlat)
			} else {
				_, qOK := batchRowsInSlab(q, dim, qFlat)
				_, kOK := batchRowsInSlab(k, dim, kFlat)
				_, vOK := batchRowsInSlab(v, dim, vFlat)
				contiguous = qOK && kOK && vOK
			}
		}
		if contiguous && attendBERTBLAS(n, config.NHeads, headDim, qFlat, kFlat, vFlat, fusedFlat, attentionFlat, &scratch.AttentionScoresFlat) {
			attentionRows, attentionSlab = attention, attentionFlat
		} else if n >= 64 && config.NHeads > 1 {
			scratch.prepareParallelAttentionScores(n)
			parallelChunks(n, func(start, end int) {
				scores := scratch.nextParallelAttentionScores(n)
				for i := start; i < end; {
					if hasFastDotF32x4 && i+4 <= end {
						attendBERTQuad(q, k, v, i, n, config.NHeads, headDim, scale, scores)
						i += 4
						continue
					}
					attendBERTOne(q, k, v, i, n, config.NHeads, headDim, scale, scores)
					i++
				}
			})
		} else {
			ensureLenNoClear(&scratch.Scores, n)
			for i := range n {
				attendBERTOne(q, k, v, i, n, config.NHeads, headDim, scale, scratch.Scores)
			}
		}
		// All attention rows have consumed V, so its scratch can now
		// receive the projected residual.
		matvec(layer.Output, attentionRows, v, attentionSlab, vFlat)
		for i := range n {
			addInPlace(v[i], layer.OutputB)
			addInPlace(v[i], x[i])
			layerNormInto(v[i], layer.AttentionNorm, layer.AttentionBias, weights.Epsilon, &x[i])
		}
		if weights.UseRoPE && matvec2 != nil {
			// Nomic's gate and up projections share the same X. The fused Q8
			// batch route quantizes it once and dispatches both matrices together;
			// unsupported formats retain the two established projections.
			matvec2(layer.FFNUp, layer.FFNGate, x, hidden, gate)
		} else {
			matvec(layer.FFNUp, x, hidden, scratch.XFlat, scratch.HiddenFlat)
			if weights.UseRoPE {
				matvec(layer.FFNGate, x, gate, scratch.XFlat, scratch.GateFlat)
			}
		}
		// FFN rows are independent once their batched projections have
		// completed. The large embedding models spend a visible serial slice
		// here in exact GELU (or Nomic's gated activation) while the surrounding
		// matvecs already use all cores. Split by token only when a chunk carries
		// enough substantial rows to amortize the persistent worker-pool dispatch.
		scratch.activationHidden = hidden
		scratch.activationGate = gate
		scratch.activationBias = layer.FFNUpB
		scratch.activationGated = weights.UseRoPE
		if scratch.activationFn == nil {
			scratch.activationFn = scratch.activateFFNRange
		}
		if n >= 8 && config.HiddenDim >= 256 {
			parallelChunks(n, scratch.activationFn)
		} else {
			scratch.activateFFNRange(0, n)
		}
		matvec(layer.FFNDown, hidden, v, scratch.HiddenFlat, vFlat)
		for i := range n {
			addInPlace(v[i], layer.FFNDownB)
			addInPlace(v[i], x[i])
			layerNormInto(v[i], layer.OutputNorm, layer.OutputBias, weights.Epsilon, &x[i])
		}
	}

	pooled := make([]float32, dim)
	if weights.PoolingType == 2 { // LLAMA_POOLING_TYPE_CLS
		copy(pooled, x[0])
	} else {
		for i := range n {
			addInPlace(pooled, x[i])
		}
		meanPoolInPlace(pooled, n)
	}
	l2NormalizeInPlace(pooled)
	return EmbeddingResult{Embedding: pooled, TokenCount: n}, nil
}

func geluExact(x float32) float32 {
	return 0.5 * x * (1 + float32(math.Erf(float64(x)/math.Sqrt2)))
}

// layerNormInto is BERT's mean-and-variance LayerNorm (as opposed to the
// RMSNorm used by decoder-only model families).
func layerNormInto(x, weight, bias []float32, epsilon float32, out *[]float32) {
	n := len(x)
	ensureLenNoClear(out, n)
	if n == 0 {
		return
	}
	o := (*out)[:n]
	x = x[:n]

	// Mean with four independent accumulators: a single running sum is a
	// serial float-add dependency chain (4 cycles per element), which made
	// this the slowest per-token op in the BERT/Parakeet/LayerNorm-decoder
	// paths relative to its size.
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += x[i]
		s1 += x[i+1]
		s2 += x[i+2]
		s3 += x[i+3]
	}
	for ; i < n; i++ {
		s0 += x[i]
	}
	mean := ((s0 + s1) + (s2 + s3)) / float32(n)

	// Centre into the output buffer (element i is read before it is written,
	// so out may alias x), then take the variance as a SIMD self-dot product.
	for i, v := range x {
		o[i] = v - mean
	}
	variance := DotF32(o, o) / float32(n)
	scale := float32(1 / math.Sqrt(float64(variance+epsilon)))

	// The affine step runs on the SIMD helpers when weight (and bias) cover the
	// whole row. Splitting (d*scale)*w + b into scale, multiply, add keeps the
	// per-element rounding of the scalar expression: the multiply by 1 and the
	// alpha=1 axpy are exact.
	switch {
	case len(weight) >= n && len(bias) >= n:
		ScaleF32(o, scale)
		mulScaleF32(o, weight[:n], 1, o)
		AxpyF32(o, 1, bias[:n])
	case len(weight) >= n && len(bias) == 0:
		ScaleF32(o, scale)
		mulScaleF32(o, weight[:n], 1, o)
	default:
		// Short or missing weight/bias: missing entries act as the identity
		// (weight 1, bias 0), matching the original per-element handling.
		for i, d := range o {
			w := float32(1)
			if i < len(weight) {
				w = weight[i]
			}
			b := float32(0)
			if i < len(bias) {
				b = bias[i]
			}
			o[i] = d*scale*w + b
		}
	}
}

func releaseBERTMetalWeights(weights *BERTWeights) {
	if weights == nil {
		return
	}
	var releaser weightResourceReleaser
	releaser.release(&weights.TokenEmbd)
	releaser.release(&weights.PositionEmbd)
	for i := range weights.Layers {
		layer := &weights.Layers[i]
		releaser.release(&layer.Q)
		releaser.release(&layer.K)
		releaser.release(&layer.V)
		releaser.release(&layer.QKV)
		releaser.release(&layer.Output)
		releaser.release(&layer.FFNUp)
		releaser.release(&layer.FFNDown)
		releaser.release(&layer.FFNGate)
	}
}
