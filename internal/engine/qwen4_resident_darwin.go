//go:build darwin && cgo && metal

package engine

import (
	"context"
	"math"
	"os"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

type qwen4ResidentGraph struct {
	graph   *metalbackend.Qwen4Graph
	weights []*metalbackend.Weight
	experts []*inklingMetalExpertWeight
	engram  *metalbackend.Qwen4PLE
	auto    bool
}

func qwen4ResidentAutoAvailable() bool {
	return qwen4HostMemory() >= 32<<30 && metalbackend.Qwen4ResidencyAvailable()
}

func (g *qwen4ResidentGraph) admitsRequest() bool {
	return g != nil && (!g.auto || qwen4MemoryPressureNormal())
}

func (g *qwen4ResidentGraph) close() {
	if g == nil {
		return
	}
	if g.graph != nil {
		g.graph.Close()
	}
	if g.engram != nil {
		g.engram.Close()
	}
	for _, weight := range g.weights {
		metalbackend.Release(weight)
	}
	for _, experts := range g.experts {
		releaseInklingMetalExperts(experts)
	}
}

func (g *qwen4ResidentGraph) matrix(w Weight) metalbackend.Qwen4GraphWeight {
	if w.Rows <= 0 || w.Cols <= 0 {
		return metalbackend.Qwen4GraphWeight{}
	}
	if existing := inklingResidentHead(w); existing != nil {
		return metalbackend.Qwen4GraphWeight{Weight: existing, Type: uint32(w.Type)}
	}
	var weight *metalbackend.Weight
	kind := w.Type
	switch kind {
	case GGMLTypeQ4_K:
		weight = metalbackend.PrepareQ4K(w.Raw, w.Rows, w.Cols, true)
	case GGMLTypeQ5_K:
		weight = metalbackend.PrepareQ5K(w.Raw, w.Rows, w.Cols, true)
	case GGMLTypeQ6_K:
		weight = metalbackend.PrepareQ6K(w.Raw, w.Rows, w.Cols, true)
	case GGMLTypeQ8_0:
		weight = metalbackend.PrepareQ8_0(w.Raw, w.Rows, w.Cols, true)
	case GGMLTypeBF16:
		weight = metalbackend.PrepareBorrowedBF16Head(w.Raw, w.Rows, w.Cols)
	case GGMLTypeF32, GGMLTypeF16:
		v := inklingResidentScalar(w, w.Rows, w.Cols)
		if len(v) == w.Rows*w.Cols {
			weight = metalbackend.PrepareInklingF32(v, w.Rows, w.Cols, kind == GGMLTypeF32 && len(w.Raw) != 0 && w.F32 == nil)
		}
		kind = GGMLTypeF32
	}
	if weight != nil {
		g.weights = append(g.weights, weight)
	}
	return metalbackend.Qwen4GraphWeight{Weight: weight, Type: uint32(kind)}
}

func prepareQwen4Resident(c Config, w *qwen4Weights, borrow, metal bool) *qwen4ResidentGraph {
	if !borrow || !metal || w.qsa.CacheF16 ||
		w.qsa.IndexTopK <= 0 || c.SSMState != 128 || c.SSMConv != 4 || c.SSMInner != c.SSMHeads*128 {
		return nil
	}
	setting := os.Getenv("GOPHERLLM_QWEN4_RESIDENT")
	if ok, _ := qwen4ResidentPolicy(setting, false, false); !ok {
		return nil
	}
	g := &qwen4ResidentGraph{auto: setting != "1"}
	p := &w.ple
	pleLayer := -1
	if p.enabled() {
		key, value := g.matrix(p.key), g.matrix(p.value)
		g.engram = metalbackend.NewQwen4PLE(c.Dim, w.streams, p.kernel, len(p.multipliers),
			c.RMSNormEps, p.normKey, p.normQuery, p.normConv, p.conv, key, value)
		if g.engram == nil {
			g.close()
			return nil
		}
		pleLayer = p.layer
	}
	scale := w.qsa.AttentionScale
	if scale == 0 {
		scale = 1 / float32(math.Sqrt(float64(c.HeadDim)))
	}
	g.graph = metalbackend.NewQwen4Graph(metalbackend.Qwen4GraphConfig{
		Dim: c.Dim, Streams: w.streams, Rank: w.lowRank, Layers: len(w.layers),
		RecurrentSlots: w.deltaSlots, AttentionSlots: w.qsaSlots,
		Heads: c.NHeads, KVHeads: c.NKVHeads, HeadDim: c.HeadDim, RopePairs: w.qsa.RopeDim / 2,
		DeltaHeads: c.SSMHeads, DeltaGroups: c.SSMGroups, Epsilon: c.RMSNormEps, QSAScale: scale, PLELayer: pleLayer,
	}, g.matrix(w.head.down), g.matrix(w.head.up), w.head.norm, g.matrix(w.output), g.engram)
	if g.graph != nil {
		for i := range w.layers {
			if !g.setLayer(i, c.Dim, &w.layers[i]) {
				g.close()
				return nil
			}
		}
		return g
	}
	g.close()
	return nil
}

func (g *qwen4ResidentGraph) setLayer(i, dim int, l *qwen4Layer) bool {
	m := l.moe
	if m == nil || m.SharedGateIn == nil || m.SharedGate == nil || m.SharedUp == nil || m.SharedDown == nil || m.SharedAlways {
		return false
	}
	// The resident router applies selected softmax to the raw logits.
	if !m.NormalizeTopK || m.RoutingSigmoid || m.GroupCount > 1 || m.GroupUsed > 1 ||
		len(m.RouterBias) != 0 || len(m.RouterCorrectionBias) != 0 {
		return false
	}
	// The resident experts use plain SwiGLU with the weights' packed scales.
	if m.ergo != nil || m.OAIActivation || m.SituGateCap != 0 || m.SituUpCap != 0 ||
		len(m.GateBias.Values) != 0 || len(m.UpBias.Values) != 0 || len(m.DownBias.Values) != 0 ||
		len(m.GateUpScale) != 0 || len(m.DownScale) != 0 {
		return false
	}
	experts := l.metalExperts
	if experts == nil {
		experts = prepareQwen4MetalExperts(m, true)
		if experts == nil {
			return false
		}
		g.experts = append(g.experts, experts)
	}
	w := [12]Weight{l.attn.cat, l.attn.up, l.ffn.cat, l.ffn.up, l.qsa.Q, l.qsa.K, l.qsa.V, l.qsa.O,
		*m.SharedGateIn, *m.SharedGate, *m.SharedUp, *m.SharedDown}
	constants := make([]float32, 0, len(l.qsa.QNorm)+len(l.qsa.KNorm))
	if l.recurrent {
		w[4], w[5], w[6] = l.qkvGate, l.betaAlpha, l.delta.Out
		constants = append(constants, l.delta.ConvKernel.F32...)
		constants = append(constants, l.delta.A...)
		constants = append(constants, l.delta.DTBias...)
		constants = append(constants, l.delta.Norm...)
	} else {
		constants = append(constants, l.qsa.QNorm...)
		constants = append(constants, l.qsa.KNorm...)
	}
	var matrices [12]metalbackend.Qwen4GraphWeight
	for j, weight := range w {
		if l.recurrent && j == 7 {
			continue
		}
		matrices[j] = g.matrix(weight)
		if matrices[j].Weight == nil {
			return false
		}
	}
	router := inklingResidentScalar(m.Router, m.Gate.Experts, dim)
	if len(router) != m.Gate.Experts*dim {
		return false
	}
	norm := make([]float32, 0, len(l.attn.norm)+len(l.ffn.norm))
	norm = append(norm, l.attn.norm...)
	norm = append(norm, l.ffn.norm...)
	return g.graph.SetLayer(i, l.recurrent, l.slot, matrices, norm, constants, experts.bank, router,
		m.Router.Type == GGMLTypeF32 && len(m.Router.Raw) != 0 && m.Router.F32 == nil, m.ExpertUsed, m.Scale)
}

type qwen4ResidentDecode struct {
	state           *metalbackend.Qwen4GraphState
	capacity        int
	prompt          int
	tokens          []uint32
	ple             qwen4PLECache
	started, failed bool
}

func (d *qwen4ResidentDecode) count() int     { return len(d.tokens) - d.prompt }
func (d *qwen4ResidentDecode) prefilled() int { return d.prompt }

func (d *qwen4ResidentDecode) benchmarkStats(record map[string]any) {
	if d.state == nil {
		return
	}
	s := d.state.Stats()
	if s.Steps == 0 {
		return
	}
	record["qwen4_metal_encode_ms"], record["qwen4_metal_wait_ms"], record["qwen4_metal_gpu_ms"] = s.EncodeMS, s.WaitMS, s.GPUMS
	record["qwen4_metal_residency_setup_ms"], record["qwen4_metal_residency_bytes"] = s.ResidencySetupMS, s.ResidencyBytes
}

func (d *qwen4ResidentDecode) reset() {
	if d.state != nil {
		d.state.Close()
	}
	*d = qwen4ResidentDecode{}
}

func (d *qwen4ResidentDecode) rewind(keepResidency bool) {
	if d.state == nil || d.failed || !d.state.Rewind(keepResidency) {
		d.reset()
		return
	}
	*d = qwen4ResidentDecode{state: d.state, capacity: d.capacity, tokens: d.tokens[:0]}
}

func (r *Runner) restoreQwen4CPU(cache *KVCache, b *DecodeBuffer) {
	q := cache.qwen4
	if q == nil || !q.device.started {
		return
	}
	tokens := q.device.tokens
	q.device.reset()
	q, scratch := r.qwen4Workspace(cache, b, q.next)
	q.device.failed = true
	for _, token := range tokens {
		r.forwardQwen4Token(q, scratch, b, token, q.next)
	}
}

func (r *Runner) qwen4GPUStart(cache *KVCache) bool {
	q, w := cache.qwen4, &r.qwen4
	d := &q.device
	// Prefill may have changed pressure since the request entered the runner.
	if !w.resident.admitsRequest() {
		d.reset()
		return false
	}
	if d.state == nil || d.capacity < cache.MaxLen {
		d.reset()
		d.state = w.resident.graph.NewState(cache.MaxLen)
		if d.state == nil {
			return false
		}
		d.capacity = cache.MaxLen
	}
	s := d.state
	ok := false
	defer func() {
		if !ok {
			q.device.reset()
		}
	}()
	if q.next != 0 {
		if !s.UploadDelta(q.delta.Conv, q.delta.State) {
			return false
		}
		row := 2 * w.qsa.KVHeads * w.qsa.HeadDim
		for slot := range q.qsa {
			for pos := 0; pos < q.next; pos += qwen4QSAPage {
				n := min(qwen4QSAPage, q.next-pos)
				if !s.UploadAttention(slot, pos, q.qsa[slot].pages[pos/qwen4QSAPage][:n*row]) {
					return false
				}
			}
		}
		if w.ple.enabled() && !s.UploadPLE(q.ple.conv) {
			return false
		}
	}
	if !w.resident.admitsRequest() || !s.SetPosition(q.next) || !s.RefreshResidency() {
		return false
	}
	d.ple = qwen4PLECache{tokens: q.ple.tokens, tokenCount: q.ple.tokenCount,
		rows: q.ple.rows, rowIDs: q.ple.rowIDs, encodedRow: q.ple.encodedRow}
	d.started = true
	ok = true
	return true
}

func (r *Runner) prepareQwen4GPUDecode(cache *KVCache) {
	q, w := cache.qwen4, &r.qwen4
	if q == nil || w.resident == nil || cache.qwen4DeviceDisabled || q.device.failed || q.device.started ||
		q.next <= 0 || q.next >= cache.MaxLen || !w.residentContextFits(cache.MaxLen) {
		return
	}
	if !r.qwen4GPUStart(cache) {
		q.device.failed = true
	}
}

func (r *Runner) tryQwen4Resident(cache *KVCache, b *DecodeBuffer, token uint32, pos int, recent []uint32, repeatPenalty float32, logits *[]float32) (uint32, bool) {
	q, w := cache.qwen4, &r.qwen4
	if q == nil || w.resident == nil || cache.qwen4DeviceDisabled || q.device.failed || pos == 0 ||
		!w.residentContextFits(cache.MaxLen) {
		return 0, false
	}
	d := &q.device
	if !d.started && (q.next != pos || !r.qwen4GPUStart(cache)) {
		d.failed = true
		return 0, false
	}
	id, ok := r.qwen4MetalStep(q, b, token, pos, recent, repeatPenalty, true, logits)
	if !ok {
		r.restoreQwen4CPU(cache, b)
	}
	return id, ok
}

func (r *Runner) tryQwen4ResidentPrefill(ctx context.Context, cache *KVCache, b *DecodeBuffer,
	tokens, recent []uint32, repeatPenalty float32, logits *[]float32) (uint32, bool, error) {
	w := &r.qwen4
	if !w.resident.admitsRequest() || cache.qwen4DeviceDisabled || len(tokens) == 0 || len(tokens) >= cache.MaxLen ||
		!w.residentContextFits(cache.MaxLen) ||
		os.Getenv("GOPHERLLM_QWEN4_GPU_PREFILL") != "1" {
		return 0, false, nil
	}
	q, _ := r.qwen4WorkspaceAt(cache, b, 0, true)
	if !r.qwen4GPUStart(cache) {
		q.device.failed = true
		return 0, false, nil
	}
	var id uint32
	for pos, token := range tokens {
		if err := ctx.Err(); err != nil {
			q.device.reset()
			return 0, false, err
		}
		if pos%qwen4PLEPrefetchSpan == 0 {
			w.ple.prefetch(tokens[pos:], &q.device.ple)
		}
		last := pos == len(tokens)-1
		var ok bool
		id, ok = r.qwen4MetalStep(q, b, token, pos, recent, repeatPenalty, last, logits)
		if !ok {
			q.device.reset()
			q.device.failed = true
			return 0, false, nil
		}
	}
	// Keep every consumed token from the CPU boundary onward so that a
	// subsequent device failure can rebuild both the prompt and decode state.
	q.device.prompt = len(tokens)
	return id, true, nil
}

func (r *Runner) qwen4MetalStep(q *qwen4State, b *DecodeBuffer, token uint32, pos int, recent []uint32,
	repeatPenalty float32, project bool, logits *[]float32) (uint32, bool) {
	d, w := &q.device, &r.qwen4
	ensureLenNoClear(&b.X, r.config.Dim)
	w.embedding.RowInto(int(token), r.config.Dim, &b.X)
	var pleEmbedding, angles, out []float32
	if w.ple.enabled() {
		w.ple.embedToken(token, &d.ple, &b.qwen4.ple.embedding)
		pleEmbedding = b.qwen4.ple.embedding
	}
	if rope := b.qwen4.qsa.prepareRope(w.qsa, pos, false); rope != nil {
		ensureLenNoClear(&b.qwen4.deviceAngles, 2*len(rope.sin))
		angles = b.qwen4.deviceAngles
		for i := range rope.sin {
			angles[2*i], angles[2*i+1] = rope.cos[i], rope.sin[i]
		}
	}
	if project && logits != nil {
		ensureLenNoClear(logits, r.config.VocabSize)
		out = *logits
	}
	var id uint32
	var ok bool
	if project {
		id, ok = d.state.Step(pos, b.X, pleEmbedding, angles, recent, repeatPenalty, out)
	} else {
		ok = d.state.PrefillStep(pos, b.X, pleEmbedding, angles)
	}
	if !ok {
		return 0, false
	}
	d.tokens = append(d.tokens, token)
	q.ple.hits += d.ple.hits
	q.ple.misses += d.ple.misses
	d.ple.hits, d.ple.misses = 0, 0
	return id, true
}
