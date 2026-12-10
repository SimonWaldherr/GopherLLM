package engine

import (
	"fmt"
	"math"
	"os"
	"strconv"
)

const qwen4Arch = "qwen4exp"

func qwen4ResidentPolicy(setting string, outOfCore, cacheF16 bool) (bool, string) {
	switch {
	case outOfCore:
		return false, "Qwen4 is configured for out-of-core CPU inference"
	case cacheF16:
		return false, "Qwen4 resident decoding requires FP32 KV"
	case setting == "0":
		return false, "Qwen4 resident decoding disabled by GOPHERLLM_QWEN4_RESIDENT"
	case setting == "1":
		return true, "Qwen4 resident decoding requested explicitly"
	case !qwen4ResidentAutoAvailable():
		return false, "Qwen4 resident decoding requires macOS 15+ and at least 32 GiB of unified memory"
	default:
		return true, "Qwen4 resident decoding selected for eligible requests"
	}
}

func qwen4PreferSelectiveMetal(setting string, fileBytes int64, capacity uint64) bool {
	// Attaching the full expert bank can displace useful CPU pages when the
	// checkpoint outgrows the host budget, even with Engram demand-paged.
	return setting != "1" && mappedModelExceedsBudget(fileBytes, capacity)
}

func (w *qwen4Weights) residentContextFits(length int) bool {
	return length > 0 && length <= min(w.qsa.IndexTopK, 2048)
}

type qwen4HC struct {
	norm                  []float32
	down, up, inject, cat Weight
}

type qwen4Layer struct {
	attn, ffn          qwen4HC
	delta              Qwen35DeltaNetWeights
	qkvGate, betaAlpha Weight
	qsa                qwen4QSALayer
	moe                *SparseMoEWeights
	metalExperts       *inklingMetalExpertWeight
	expertCache        *qwen4ExpertLayerCache
	recurrent          bool
	slot               int
}

type qwen4Weights struct {
	embedding, output Weight
	layers            []qwen4Layer
	head              qwen4HC
	ple               qwen4PLEWeights
	qsa               qwen4QSAConfig
	streams, lowRank  int
	deltaSlots        int
	qsaSlots          int
	draft             *qwen4DraftWeights
	pleCacheBytes     int
	cacheBudget       int64
	mtpMemoryNormal   func() bool
	expertCache       *qwen4ExpertCache
	batchedExperts    bool
	resident          *qwen4ResidentGraph
}

type qwen4State struct {
	delta  *Qwen35Cache
	qsa    []qwen4QSACache
	ple    qwen4PLECache
	next   int
	device qwen4ResidentDecode
}

type qwen4Scratch struct {
	residual, normed, mixed, low, gate, inject []float32
	qkvGate, betaAlpha                         []float32
	qsa                                        qwen4QSAScratch
	ple                                        qwen4PLEScratch
	prefill                                    qwen4PrefillScratch
	deviceAngles                               []float32
}

type qwen4Loader struct {
	data         []byte
	offset       int
	tensors      map[string]TensorInfo
	sizes        map[string]int
	borrow       bool
	metal        bool
	metalExperts bool
	err          error
}

func (l *qwen4Loader) require(name string, dims ...int) {
	if l.err != nil {
		return
	}
	t, ok := l.tensors[name]
	if !ok {
		l.err = fmt.Errorf("missing tensor %s", name)
		return
	}
	compatible := len(t.Dims) == len(dims)
	if compatible {
		for i, d := range dims {
			if t.Dims[i] != uint64(d) {
				compatible = false
				break
			}
		}
	}
	if !compatible {
		l.err = fmt.Errorf("tensor %s has shape %v, want %v", name, t.Dims, dims)
		return
	}
	n, err := compressionTensorSize(t)
	raw, off := tensorContainer(l.data, l.offset, t)
	if err != nil {
		l.err = err
	} else if !compressionRangeValid(raw, off, 0, n) || l.sizes[name] < n {
		l.err = fmt.Errorf("%s exceeds its GGUF tensor range", name)
	}
}

func (l *qwen4Loader) has(name string) bool {
	_, ok := l.tensors[name]
	return ok
}

func (l *qwen4Loader) matrix(name string, cols, rows int) Weight {
	l.require(name, cols, rows)
	if l.err != nil {
		return Weight{}
	}
	w, err := loadWeight(l.data, l.offset, name, l.tensors, l.sizes, false, l.borrow, false, l.metal, true)
	if err != nil {
		l.err = err
	}
	w.Cols, w.Rows = cols, rows
	w.fp32Input = true
	return w
}

func (l *qwen4Loader) vector(name string, dims ...int) []float32 {
	l.require(name, dims...)
	if l.err != nil {
		return nil
	}
	w, err := loadWeight(l.data, l.offset, name, l.tensors, l.sizes, true, l.borrow, false, false)
	if err != nil {
		l.err = err
	}
	return w.F32
}

func (l *qwen4Loader) streamNorm(name string, dim, streams int) []float32 {
	if len(l.tensors[name].Dims) == 1 {
		return l.vector(name, dim*streams)
	}
	return l.vector(name, dim, streams)
}

func (l *qwen4Loader) hc(prefix string, dim, streams, lowRank int, scatter bool) (w qwen4HC) {
	wide := dim * streams
	w.norm = l.streamNorm(prefix+"norm.weight", dim, streams)
	w.up = l.matrix(prefix+"up.weight", lowRank, wide)
	if scatter && l.has(prefix+"down_inject.weight") {
		w.cat = l.matrix(prefix+"down_inject.weight", wide, lowRank+streams)
	} else {
		w.down = l.matrix(prefix+"down.weight", wide, lowRank)
		if scatter {
			w.inject = l.matrix(prefix+"inject.weight", wide, streams)
		}
	}
	return w
}

func (l *qwen4Loader) layer(prefix string, c Config, w *qwen4Weights, recurrent bool, slot int) (a qwen4Layer) {
	a.recurrent, a.slot = recurrent, slot
	a.attn = l.hc(prefix+"hc_attn_", c.Dim, w.streams, w.lowRank, true)
	a.ffn = l.hc(prefix+"hc_ffn_", c.Dim, w.streams, w.lowRank, true)
	if recurrent {
		m := &a.delta
		m.sigmoidGate = true
		channels := c.SSMInner + 2*c.SSMGroups*c.SSMState
		if l.has(prefix + "attn_qkv_gate.weight") {
			a.qkvGate = l.matrix(prefix+"attn_qkv_gate.weight", c.Dim, channels+c.SSMInner)
		} else {
			m.QKVConv = l.matrix(prefix+"attn_qkv.weight", c.Dim, channels)
			m.Gate = l.matrix(prefix+"attn_gate.weight", c.Dim, c.SSMInner)
		}
		if l.has(prefix + "ssm_beta_alpha.weight") {
			a.betaAlpha = l.matrix(prefix+"ssm_beta_alpha.weight", c.Dim, 2*c.SSMHeads)
		} else {
			m.BetaProj = l.matrix(prefix+"ssm_beta.weight", c.Dim, c.SSMHeads)
			m.AlphaProj = l.matrix(prefix+"ssm_alpha.weight", c.Dim, c.SSMHeads)
		}
		m.A = l.vector(prefix+"ssm_a", c.SSMHeads)
		m.DTBias = l.vector(prefix+"ssm_dt.bias", c.SSMHeads)
		m.Norm = l.vector(prefix+"ssm_norm.weight", c.SSMState)
		m.ConvKernel.F32 = l.vector(prefix+"ssm_conv1d.weight", c.SSMConv, channels)
		m.Out = l.matrix(prefix+"ssm_out.weight", c.SSMInner, c.Dim)
	} else {
		ac := w.qsa
		m := &a.qsa
		m.Q = l.matrix(prefix+"attn_q.weight", c.Dim, 2*c.NHeads*c.HeadDim)
		m.K = l.matrix(prefix+"attn_k.weight", c.Dim, c.KVDim)
		m.V = l.matrix(prefix+"attn_v.weight", c.Dim, c.KVDim)
		m.O = l.matrix(prefix+"attn_output.weight", c.NHeads*c.HeadDim, c.Dim)
		m.QNorm = l.vector(prefix+"attn_q_norm.weight", c.HeadDim)
		m.KNorm = l.vector(prefix+"attn_k_norm.weight", c.HeadDim)
		m.IndexQ = l.matrix(prefix+"indexer.q_proj.weight", c.Dim, ac.IndexDim*ac.IndexHeads)
		m.IndexK = l.matrix(prefix+"indexer.k_proj.weight", c.Dim, ac.IndexDim)
		m.IndexQNorm = l.vector(prefix+"indexer.q_norm.weight", ac.IndexDim)
		m.IndexKNorm = l.vector(prefix+"indexer.k_norm.weight", ac.IndexDim)
	}
	if l.err == nil {
		a.moe, l.err = loadSparseMoEWeights(l.data, l.offset, prefix, c, l.tensors, l.sizes, l.borrow, false, l.metal, true)
		if l.err == nil && a.moe.Gate.Output != c.ExpertFeedForwardDim {
			l.err = fmt.Errorf("%s routed expert width %d, want %d", prefix, a.moe.Gate.Output, c.ExpertFeedForwardDim)
		}
		if l.err == nil {
			// A second activation quantization changed greedy predictions in
			// the published 35B model. Keep the CPU input precision local to
			// these weights so other runners retain their quantized kernels.
			m := a.moe
			for _, weight := range []*Weight{&m.Gate.Weight, &m.Up.Weight, &m.Down.Weight, m.SharedGate, m.SharedUp, m.SharedDown} {
				if weight != nil {
					weight.fp32Input = true
				}
			}
		}
		if l.err == nil && l.metalExperts {
			a.metalExperts = prepareQwen4MetalExperts(a.moe, true)
		}
	}
	return a
}

func qwen4RecurrentLayers(g *GGUFFile, count int) ([]bool, error) {
	layers, ok := g.Metadata[qwen4Arch+".attention.recurrent_layers"].AsBoolArray()
	if !ok || len(layers) != count {
		return nil, fmt.Errorf("attention.recurrent_layers must have %d entries", count)
	}
	return layers, nil
}

func loadQwen4(data []byte, g *GGUFFile, borrow, metal bool) (cfg Config, w qwen4Weights, err error) {
	defer func() {
		if err != nil {
			w.release()
			w = qwen4Weights{}
		}
	}()
	cfg = ConfigFromGGUF(g)
	meta := func(key string) int { return int(g.GetU32(qwen4Arch+"."+key, 0)) }
	cfg.SSMConv, cfg.SSMInner = meta("ssm.conv_kernel"), meta("ssm.inner_size")
	cfg.SSMState, cfg.SSMHeads, cfg.SSMGroups = meta("ssm.state_size"), meta("ssm.time_step_rank"), meta("ssm.group_count")
	cfg.ExpertWeightsNorm = true
	cfg.HiddenDim = max(cfg.ExpertFeedForwardDim, meta("expert_shared_feed_forward_length"))
	w.streams, w.lowRank = meta("hyper_connection.count"), meta("hyper_connection.low_rank")
	draftLayers := meta("nextn_predict_layers")
	if cfg.Dim <= 0 || cfg.Dim > 16384 || cfg.NLayers <= 0 || cfg.NLayers > 256 || cfg.VocabSize <= 0 ||
		cfg.NHeads <= 0 || cfg.NHeads > 256 || cfg.NKVHeads <= 0 || cfg.NHeads%cfg.NKVHeads != 0 ||
		cfg.HeadDim <= 0 || cfg.HeadDim > 512 || cfg.ValueDim != cfg.HeadDim ||
		cfg.RopeDimensionCount <= 0 || cfg.RopeDimensionCount > cfg.HeadDim || cfg.RopeDimensionCount%2 != 0 ||
		cfg.SSMConv <= 0 || cfg.SSMConv > 16 || cfg.SSMState <= 0 || cfg.SSMState > 512 ||
		cfg.SSMGroups <= 0 || cfg.SSMHeads <= 0 || cfg.SSMHeads > 256 || cfg.SSMHeads%cfg.SSMGroups != 0 ||
		cfg.SSMInner != cfg.SSMState*cfg.SSMHeads || cfg.ExpertFeedForwardDim <= 0 ||
		w.streams < 2 || w.streams > 16 || w.lowRank <= 0 || w.lowRank > 4096 ||
		draftLayers < 0 || draftLayers > 1 || cfg.NLayers <= draftLayers {
		err = fmt.Errorf("invalid Qwen4 model dimensions")
		return
	}
	recurrent, e := qwen4RecurrentLayers(g, cfg.NLayers)
	if e != nil {
		err = e
		return
	}
	ratios, ok := g.GetU32Array(qwen4Arch + ".attention.compress_ratios")
	if !ok || len(ratios) != cfg.NLayers {
		err = fmt.Errorf("attention.compress_ratios must have %d entries", cfg.NLayers)
		return
	}
	pool := 0
	for i, n := range ratios {
		if recurrent[i] && n != 0 || !recurrent[i] && (n < 2 || n > 64 || pool != 0 && uint32(pool) != n) {
			err = fmt.Errorf("inconsistent attention compression ratio %d at block %d", n, i)
			return
		}
		if n != 0 {
			pool = int(n)
		}
	}
	w.qsa = qwen4QSAConfig{
		Heads: cfg.NHeads, KVHeads: cfg.NKVHeads, HeadDim: cfg.HeadDim,
		IndexHeads: meta("attention.indexer.head_count"), IndexDim: meta("attention.indexer.key_length"),
		IndexTopK: meta("attention.indexer.top_k"), IndexPool: pool,
		RopeDim: cfg.RopeDimensionCount, RopeTheta: cfg.RopeTheta, RMSEps: cfg.RMSNormEps,
		AttentionScale: cfg.AttentionScale, CacheF16: kvF16Setting() == "1",
	}
	if pool < 2 || w.qsa.IndexHeads <= 0 || w.qsa.IndexHeads > 32 || w.qsa.IndexDim < cfg.RopeDimensionCount ||
		w.qsa.IndexDim > 512 || w.qsa.IndexTopK <= 0 || w.qsa.IndexTopK%pool != 0 {
		err = fmt.Errorf("invalid Qwen4 sparse attention dimensions")
		return
	}
	if err = w.qsa.validate(); err != nil {
		return
	}
	cfg.NLayers -= draftLayers
	l := qwen4Loader{
		data: data, offset: g.DataOffset, tensors: indexTensors(g), sizes: inferTensorSizes(data, g),
		borrow: borrow, metalExperts: metal && borrow && os.Getenv("GOPHERLLM_QWEN4_METAL_EXPERTS") == "1",
	}
	if len(l.tensors) != len(g.Tensors) {
		err = fmt.Errorf("Qwen4 checkpoint has duplicate tensors")
		return
	}
	// The output can have its own accelerator buffer. Row lookup for the input
	// uses mapped packed bytes directly, so it needs no Metal handle.
	w.embedding = l.matrix("token_embd.weight", cfg.Dim, cfg.VocabSize)
	l.metal = metal
	if l.has("output.weight") {
		w.output = l.matrix("output.weight", cfg.Dim, cfg.VocabSize)
	} else {
		w.output = l.matrix("token_embd.weight", cfg.Dim, cfg.VocabSize)
	}
	// A command-buffer round trip on every mixer projection is slower than
	// CPU decode on 32 GiB Apple Silicon. Offload the vocabulary projection
	// and reserve routed Metal blocks for the explicit expert option.
	l.metal = false
	w.head = l.hc("output_hc_", cfg.Dim, w.streams, w.lowRank, false)
	w.layers = make([]qwen4Layer, cfg.NLayers)
	for i := range w.layers {
		slot := w.qsaSlots
		if recurrent[i] {
			slot = w.deltaSlots
			w.deltaSlots++
		} else {
			w.qsaSlots++
		}
		w.layers[i] = l.layer(fmt.Sprintf("blk.%d.", i), cfg, &w, recurrent[i], slot)
		w.batchedExperts = w.batchedExperts || w.layers[i].metalExperts != nil
		if l.err != nil {
			err = l.err
			return
		}
	}
	if draftLayers == 1 {
		if recurrent[cfg.NLayers] {
			err = fmt.Errorf("Qwen4 NextN block must use sparse attention")
			return
		}
		prefix := fmt.Sprintf("blk.%d.", cfg.NLayers)
		// The draft is opt-in. Keep its packed weights mapped without opening
		// accelerator handles when a runner is loaded for ordinary decoding.
		l.metalExperts = false
		w.draft = &qwen4DraftWeights{
			layer: l.layer(prefix, cfg, &w, false, 0),
			head:  l.hc(prefix+"nextn.hc_head_", cfg.Dim, w.streams, w.lowRank, false),
			eh:    l.matrix(prefix+"nextn.eh_proj.weight", 2*cfg.Dim, cfg.Dim),
			enorm: l.vector(prefix+"nextn.enorm.weight", cfg.Dim),
			hnorm: l.streamNorm(prefix+"nextn.hnorm.weight", cfg.Dim, w.streams),
		}
		if l.err != nil {
			err = l.err
			return
		}
	}
	w.ple, err = loadQwen4PLE(g, &l, cfg.Dim, w.streams, cfg.NLayers)
	if err != nil {
		return
	}
	if w.ple.enabled() && !recurrent[w.ple.layer] {
		err = fmt.Errorf("Qwen4 Engram must be attached to a recurrent layer")
		return
	}
	budget, err := qwen4MemoryOption("GOPHERLLM_QWEN4_CACHE_MIB", qwen4DefaultCacheMiB(qwen4HostMemory()), 16, 16384)
	if err != nil {
		return
	}
	w.cacheBudget = budget
	pleBudget, err := qwen4MemoryOption("GOPHERLLM_QWEN4_PLE_CACHE_MIB", 0, 0, 128)
	if err != nil {
		return
	}
	w.pleCacheBytes = int(pleBudget)
	expertBudget, err := qwen4MemoryOption("GOPHERLLM_QWEN4_EXPERT_CACHE_MIB", 0, 0, 256)
	if err != nil {
		return
	}
	if borrow {
		w.expertCache = newQwen4ExpertCache(w.layers, expertBudget)
	}
	cfg.MaxSeqLen = qwen4MaxContext(cfg, w, budget)
	if cfg.MaxSeqLen < 2 {
		err = fmt.Errorf("Qwen4 cache budget does not fit the recurrent and attention states")
		return
	}
	if metal && !qwen4PreferSelectiveMetal(os.Getenv("GOPHERLLM_QWEN4_RESIDENT"), int64(len(data)), hostModelMemory()) {
		w.resident = prepareQwen4Resident(cfg, &w, borrow, metal)
	}
	return
}

func (w *qwen4Weights) release() {
	w.resident.close()
	w.ple.close()
	var release weightResourceReleaser
	hc := func(m *qwen4HC) {
		release.release(&m.down)
		release.release(&m.up)
		release.release(&m.inject)
		release.release(&m.cat)
	}
	release.release(&w.embedding)
	release.release(&w.output)
	hc(&w.head)
	releaseLayer := func(l *qwen4Layer) {
		releaseInklingMetalExperts(l.metalExperts)
		hc(&l.attn)
		hc(&l.ffn)
		for _, m := range []*Weight{&l.qkvGate, &l.betaAlpha, &l.delta.QKVConv,
			&l.delta.ConvKernel, &l.delta.Gate, &l.delta.AlphaProj, &l.delta.BetaProj,
			&l.delta.Out, &l.qsa.Q, &l.qsa.K, &l.qsa.V, &l.qsa.O,
			&l.qsa.IndexQ, &l.qsa.IndexK} {
			release.release(m)
		}
		if m := l.moe; m != nil {
			for _, t := range []*Weight{&m.Router, &m.Gate.Weight, &m.Up.Weight, &m.Down.Weight,
				m.SharedGateIn, m.SharedGate, m.SharedUp, m.SharedDown} {
				release.release(t)
			}
		}
	}
	for i := range w.layers {
		releaseLayer(&w.layers[i])
	}
	if d := w.draft; d != nil {
		releaseLayer(&d.layer)
		hc(&d.head)
		release.release(&d.eh)
	}
}

func (m *qwen4HC) normalize(c Config, streams int, residual, normed []float32) {
	for i := range streams {
		lo, hi := i*c.Dim, (i+1)*c.Dim
		normalized := normed[lo:hi:hi]
		rmsNormInto(residual[lo:hi], m.norm[lo:hi], c.RMSNormEps, &normalized)
	}
}

func qwen4HCMix(m *qwen4HC, c Config, streams, lowRank int, s *qwen4Scratch) {
	ensureLenNoClear(&s.normed, len(s.residual))
	m.normalize(c, streams, s.residual, s.normed)
	invStreams := 1 / float32(streams)
	var low []float32
	if m.cat.Cols != 0 {
		m.cat.MatvecInto(s.normed, &s.low)
		ScaleF32(s.low, invStreams)
		low = s.low[:lowRank]
		s.inject = append(s.inject[:0], s.low[lowRank:]...)
	} else {
		m.down.MatvecInto(s.normed, &s.low)
		ScaleF32(s.low, invStreams)
		low = s.low
		if m.inject.Cols != 0 {
			m.inject.MatvecInto(s.normed, &s.inject)
			ScaleF32(s.inject, invStreams)
		} else {
			s.inject = s.inject[:0]
		}
	}
	for i, v := range low {
		low[i] = siluExact(v)
	}
	m.up.MatvecInto(low, &s.gate)
	ensureLenNoClear(&s.mixed, c.Dim)
	qwen4HCWeightedMix(s.mixed, s.normed, s.gate, streams, invStreams)
}

func qwen4HCWeightedMix(out, normed, gates []float32, streams int, invStreams float32) {
	dim := len(out)
	clear(out)
	for stream := range streams {
		start := stream * dim
		for i, v := range normed[start : start+dim] {
			out[i] += v * sigmoid(gates[start+i])
		}
	}
	ScaleF32(out, invStreams)
}

func qwen4HCScatter(residual, value, inject []float32) {
	for stream, a := range inject {
		AxpyF32(residual[stream*len(value):(stream+1)*len(value)], 2*sigmoid(a), value)
	}
}

func (r *Runner) prefetchQwen4Prompt(cache *KVCache, tokens []uint32, pos int) {
	if r.kind != loadedQwen4 || pos%qwen4PLEPrefetchSpan != 0 {
		return
	}
	var state *qwen4PLECache
	if pos != 0 && cache.qwen4 != nil {
		state = &cache.qwen4.ple
	}
	r.qwen4.ple.prefetch(tokens[pos:], state)
}

func (r *Runner) forwardQwen4Body(cache *KVCache, b *DecodeBuffer, token uint32, pos int) {
	if pos != 0 {
		r.restoreQwen4CPU(cache, b)
	}
	st, s := r.qwen4Workspace(cache, b, pos)
	r.forwardQwen4Token(st, s, b, token, pos)
	r.finishQwen4Body(s, b)
}

func (r *Runner) qwen4Workspace(cache *KVCache, b *DecodeBuffer, pos int) (*qwen4State, *qwen4Scratch) {
	return r.qwen4WorkspaceAt(cache, b, pos, false)
}

func (r *Runner) qwen4WorkspaceAt(cache *KVCache, b *DecodeBuffer, pos int, residentPrefill bool) (*qwen4State, *qwen4Scratch) {
	c, w := r.config, &r.qwen4
	if cache.qwen4 == nil {
		cache.qwen4 = &qwen4State{
			qsa: make([]qwen4QSACache, w.qsaSlots),
			ple: w.ple.newCache(w.pleCacheBytes),
		}
	}
	st := cache.qwen4
	if pos == 0 && (st.next != 0 || st.device.prefilled() != 0) {
		if cache.qwen4DeviceDisabled || !w.residentContextFits(cache.MaxLen) {
			st.device.reset()
		} else {
			st.device.rewind(residentPrefill)
		}
	}
	if pos == 0 && st.next != 0 {
		st.delta.reset()
		for i := range st.qsa {
			st.qsa[i].reset()
		}
		st.ple.reset()
		st.next = 0
	}
	if pos != st.next {
		panic("Qwen4 recurrent state must be advanced in sequence")
	}
	if !residentPrefill && st.delta == nil {
		st.delta = newQwen35Cache(c, w.deltaSlots)
	}
	if b.qwen4 == nil {
		b.qwen4 = new(qwen4Scratch)
	}
	return st, b.qwen4
}

func (r *Runner) qwen4Embedding(token uint32, residual []float32) {
	c, w := r.config, &r.qwen4
	first := residual[:c.Dim:c.Dim]
	w.embedding.RowInto(int(token), c.Dim, &first)
	for stream := 1; stream < w.streams; stream++ {
		copy(residual[stream*c.Dim:], first)
	}
}

func (r *Runner) forwardQwen4Token(st *qwen4State, s *qwen4Scratch, b *DecodeBuffer, token uint32, pos int) {
	c, w := r.config, &r.qwen4
	ensureLenNoClear(&s.residual, c.Dim*w.streams)
	r.qwen4Embedding(token, s.residual)
	for i := range w.layers {
		l := &w.layers[i]
		if w.ple.enabled() && i == w.ple.layer {
			w.ple.step(s.residual, token, &st.ple, &s.ple, c.RMSNormEps)
		}
		if l.recurrent {
			l.forward(c, w, st.delta, nil, s, b, pos)
		} else {
			l.forward(c, w, nil, &st.qsa[l.slot], s, b, pos)
		}
	}
	st.next++
}

func (r *Runner) finishQwen4Body(s *qwen4Scratch, b *DecodeBuffer) {
	c, w := r.config, &r.qwen4
	qwen4HCMix(&w.head, c, w.streams, w.lowRank, s)
	ensureLenNoClear(&b.XN, c.Dim)
	copy(b.XN, s.mixed)
}

func (l *qwen4Layer) forward(c Config, w *qwen4Weights, delta *Qwen35Cache, qsa *qwen4QSACache, s *qwen4Scratch, b *DecodeBuffer, pos int) {
	l.forwardAttention(c, w, delta, qsa, s, b, pos)
	qwen4HCMix(&l.ffn, c, w.streams, w.lowRank, s)
	l.forwardMoE(s.mixed, b)
	qwen4HCScatter(s.residual, b.Proj, s.inject)
}

func (l *qwen4Layer) forwardAttention(c Config, w *qwen4Weights, delta *Qwen35Cache, qsa *qwen4QSACache, s *qwen4Scratch, b *DecodeBuffer, pos int) {
	qwen4HCMix(&l.attn, c, w.streams, w.lowRank, s)
	if l.recurrent {
		l.forwardDelta(c, delta, s, b)
	} else {
		ensureLenNoClear(&b.Proj, c.Dim)
		if err := qwen4QSAStep(w.qsa, &l.qsa, qsa, &s.qsa, s.mixed, b.Proj, pos); err != nil {
			panic(err)
		}
	}
	qwen4HCScatter(s.residual, b.Proj, s.inject)
}

func (l *qwen4Layer) forwardMoE(input []float32, b *DecodeBuffer) {
	if inklingMetalExperts(l.metalExperts, l.moe, input, b) {
		return
	}
	if l.expertCache == nil {
		sparseMoEForward(l.moe, input, b)
		return
	}
	selected, routing := sparseMoERoute(l.moe, input, b)
	l.expertCache.prepare(l.moe, selected)
	sparseMoEForwardSelected(l.moe, input, b, selected, routing)
}

func (l *qwen4Layer) forwardDelta(c Config, state *Qwen35Cache, s *qwen4Scratch, b *DecodeBuffer) {
	var qkv, gate, betaAlpha []float32
	if l.qkvGate.Cols != 0 {
		if matvecPackedFP32Q4KQ6K(l.betaAlpha, l.qkvGate, s.mixed, &b.Q4KXSums, &s.betaAlpha, &s.qkvGate) {
			betaAlpha = s.betaAlpha
		} else {
			l.qkvGate.MatvecInto(s.mixed, &s.qkvGate)
		}
		cut := len(s.qkvGate) - c.SSMInner
		qkv, gate = s.qkvGate[:cut], s.qkvGate[cut:]
	} else {
		l.delta.QKVConv.MatvecInto(s.mixed, &b.MambaIn)
		l.delta.Gate.MatvecInto(s.mixed, &b.MambaZ)
		qkv, gate = b.MambaIn, b.MambaZ
	}
	l.stepDeltaProjected(c, state, s.mixed, qkv, gate, betaAlpha, s, b)
	l.delta.Out.MatvecInto(b.MambaY, &b.Proj)
}

func (l *qwen4Layer) stepDeltaProjected(c Config, state *Qwen35Cache, input, qkv, gate, betaAlpha []float32, s *qwen4Scratch, b *DecodeBuffer) {
	var alpha, beta []float32
	if l.betaAlpha.Cols != 0 {
		if betaAlpha == nil {
			l.betaAlpha.MatvecInto(input, &s.betaAlpha)
			betaAlpha = s.betaAlpha
		}
		beta, alpha = betaAlpha[:c.SSMHeads], betaAlpha[c.SSMHeads:]
	} else {
		l.delta.AlphaProj.MatvecInto(input, &b.MambaDT)
		l.delta.BetaProj.MatvecInto(input, &b.MambaBeta)
		alpha, beta = b.MambaDT, b.MambaBeta
	}
	qwen35DeltaNetStep(c, l.delta, state, qkv, gate, alpha, beta, l.slot, b)
}

func qwen4MemoryOption(key string, fallback, lower, upper int) (int64, error) {
	value := os.Getenv(key)
	if value == "" {
		return int64(fallback) << 20, nil
	}
	n, err := strconv.Atoi(value)
	if err != nil || n < lower || n > upper {
		return 0, fmt.Errorf("%s must be an integer in %d..%d MiB", key, lower, upper)
	}
	return int64(n) << 20, nil
}

func qwen4DefaultCacheMiB(physicalBytes uint64) int {
	if physicalBytes == 0 {
		return 512
	}
	// Reserve 1/64 of unified memory for recurrent state and paged K/V.
	// Keep RAM available for the active mapped matrices and the OS.
	return int(min(2048, max(128, physicalBytes>>26)))
}

func qwen4MaxContext(c Config, w qwen4Weights, budget int64) int {
	delta := int64(w.deltaSlots) * 4 * (int64(c.SSMHeads)*int64(c.SSMState)*int64(c.SSMState) +
		int64((c.SSMConv-1)*(c.SSMInner+2*c.SSMGroups*c.SSMState)))
	// The last, partially filled attention and index pages are still allocated.
	// Use a complete token block and reserve room for the residual scratch, PLE
	// state and a decoded-row cache if requested.
	prefillQKV := int64(qwen4PrefillQKVRows(w.layers)) * qwen4PLEPrefetchSpan * 4
	budget -= delta + int64(w.pleCacheBytes) + (2 << 20) + prefillQKV
	if hasFastDotF32x4 {
		wide := int64(c.Dim) * int64(w.streams)
		// The batched mixer retains normalized rows, gates, and down/inject rows.
		budget -= (2*wide + int64(w.lowRank+w.streams)) * qwen4PLEPrefetchSpan * 4
	}
	if w.expertCache != nil {
		budget -= w.expertCache.reservedBytes
	}
	block := int64(qwen4QSAPage * w.qsa.IndexPool)
	// Reserve the draft's one extra sparse-attention cache so that opting
	// into NextN at generation time stays within the same limit.
	slots := w.qsaSlots
	if w.draft != nil {
		slots++
	}
	kvBytes := int64(4)
	if w.qsa.CacheF16 {
		kvBytes = 2
	}
	bytesPerBlock := int64(slots) * (2*kvBytes*int64(c.KVDim)*block + 4*int64(w.qsa.IndexDim*qwen4QSAPage))
	if bytesPerBlock <= 0 {
		return 0
	}
	return min(c.MaxSeqLen, int(min(int64(math.MaxInt32), max(0, budget)/bytesPerBlock*block)))
}
