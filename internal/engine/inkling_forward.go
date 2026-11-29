package engine

import (
	"context"
	"math"
	"os"
)

const inklingResidualEpsilon = 1e-6

// One state per visit through the graph. Only the weights are shared across
// loop passes. Local attention uses a bounded ring, and global attention
// grows with the actual number of tokens instead of the advertised context.
type inklingVisitCache struct {
	key, value []float32
	conv       []float32
}

type inklingCache struct {
	visits []inklingVisitCache
	decode inklingDecode
}

func (r *Runner) inklingWorkspace(cacheLen int) (*KVCache, *DecodeBuffer) {
	releaseInklingDecode(r.workspaceCache)
	if r.workspaceBuf == nil {
		cfg := r.config
		r.workspaceBuf = NewDecodeBuffer(cfg, cfg.HeadDim, cfg.NKVHeads, cfg.ValueDim)
	}
	if kvCacheStorageBytes(r.workspaceCache) > maxReusableKVCacheBytes {
		r.workspaceCache = nil
	}
	w, cfg := &r.inkling, r.config
	kvRows := int64(0)
	for layer := range w.Layers {
		rows, passes := cacheLen, 1
		if w.Layers[layer].SWA {
			rows = min(rows, w.SlidingWindow)
		}
		if layer >= w.LoopStart && layer < w.LoopEnd {
			passes = w.LoopCount
		}
		kvRows += int64(rows) * int64(passes)
	}
	kvWidth := int64(cfg.KVDim)
	retain := kvWidth <= maxReusableKVCacheBytes/8 && kvRows <= maxReusableKVCacheBytes/(8*kvWidth)
	cache := r.workspaceCache
	if cache == nil || !retain {
		visits := len(w.Layers) + (w.LoopCount-1)*(w.LoopEnd-w.LoopStart)
		cache = &KVCache{inkling: &inklingCache{visits: make([]inklingVisitCache, visits)}}
		if retain {
			r.workspaceCache = cache
		}
	}
	// Each request starts at position zero. KV and convolution rows are
	// overwritten before any position can read them in the new request.
	cache.MaxLen = cacheLen
	return cache, r.workspaceBuf
}

func (s *inklingVisitCache) storeKV(key, value []float32, pos, limit int) {
	width := len(key)
	rows := len(s.key) / width
	needed := min(pos+1, limit)
	if rows < needed {
		rows = min(limit, max(needed, 16, 2*rows))
		keys, values := make([]float32, rows*width), make([]float32, rows*width)
		copy(keys, s.key)
		copy(values, s.value)
		s.key, s.value = keys, values
	}
	offset := (pos % rows) * width
	copy(s.key[offset:offset+width], key)
	copy(s.value[offset:offset+width], value)
}

// The static kernel is stored oldest first. Projected dynamic taps (one
// kernel per KV head) are indexed by lag and therefore current first.
func inklingConvolve(x, weights, dynamic, history []float32, taps, headWidth, pos int) {
	width := len(x)
	divisor := taps + 1
	if dynamic != nil {
		divisor += taps
	}
	scale := float32(1 / math.Sqrt(float64(divisor)))
	prev := min(pos, taps-1)
	target := pos % (taps - 1) * width
	for ch, input := range x {
		kernel := weights[ch*taps : (ch+1)*taps]
		sum := input * kernel[taps-1]
		var dyn []float32
		if dynamic != nil {
			start := ch / headWidth * taps
			dyn = dynamic[start : start+taps]
			sum += input * dyn[0]
		}
		for lag := 1; lag <= prev; lag++ {
			value := history[(pos-lag)%(taps-1)*width+ch]
			sum += value * kernel[taps-1-lag]
			if dyn != nil {
				sum += value * dyn[lag]
			}
		}
		history[target+ch] = input
		x[ch] = (input + sum) * scale
	}
}

func inklingClipHeads(values, weights []float32, width int, threshold, scale float32) {
	for start := 0; start < len(values); start += width {
		head := values[start : start+width]
		if weights != nil {
			mulScaleF32(head, weights[start:start+width], 1, head)
		}
		length := float32(math.Sqrt(float64(DotF32(head, head))))
		ScaleF32(head, scale*threshold/max(length, threshold))
	}
}

type inklingAttentionTask struct {
	state                        *inklingVisitCache
	query, relative, bias, sinks []float32
	out                          []float32
	start, pos, dim, relDim      int
	width, groups                int
	scale                        float32
}

func (t *inklingAttentionTask) runRows(first, last int) {
	rows := len(t.state.key) / t.width
	extent := len(t.bias) / t.relDim
	for head := first; head < last; head++ {
		q := t.query[head*t.dim : (head+1)*t.dim]
		rel := t.relative[head*t.relDim : (head+1)*t.relDim]
		out := t.out[head*t.dim : (head+1)*t.dim]
		clear(out)
		kvOffset := (head / t.groups) * t.dim
		// The query-conditioned sink contributes probability mass but no value.
		peak, total := t.sinks[head], float32(1)
		for step := t.start; step <= t.pos; step++ {
			offset := (step%rows)*t.width + kvOffset
			score := DotF32(q, t.state.key[offset:offset+t.dim]) * t.scale
			distance := t.pos - step
			if distance < extent {
				score += DotF32(rel, t.bias[distance*t.relDim:(distance+1)*t.relDim])
			}
			if score > peak {
				factor := float32(math.Exp(float64(peak - score)))
				ScaleF32(out, factor)
				total *= factor
				peak = score
			}
			weight := float32(math.Exp(float64(score - peak)))
			total += weight
			AxpyF32(out, weight, t.state.value[offset:offset+t.dim])
		}
		ScaleF32(out, 1/total)
	}
}

// The block-attention mixers use RMS-normalized states as both keys and
// values. Completed blocks are normalized once per token, as in the graph.
func inklingMix(blocks [][]float32, current, query, out, scores []float32) {
	scale := float32(1 / math.Sqrt(float64(len(query))))
	peak := DotF32(query, current) * scale
	scores[len(blocks)] = peak
	for i := range blocks {
		scores[i] = DotF32(query, blocks[len(blocks)-1-i]) * scale
		peak = max(peak, scores[i])
	}
	softmaxF64InPlace(scores[:len(blocks)+1], peak)
	clear(out)
	for i := range blocks {
		AxpyF32(out, scores[i], blocks[len(blocks)-1-i])
	}
	AxpyF32(out, scores[len(blocks)], current)
}

type inklingResidualScratch struct {
	blocks         [2][][]float32
	blockData      [2][]float32
	prelude, prior []float32
}

func (s *inklingResidualScratch) prepare(dim, blockCount int) {
	for i := range s.blocks {
		s.blocks[i] = reuseBatchViews(&s.blockData[i], &s.blocks[i], blockCount, dim)
	}
	ensureLenNoClear(&s.prelude, dim)
}

func (s *inklingResidualScratch) resetLoopPass(x []float32, bank, preludeCount int) {
	rmsNormInto(x, nil, inklingResidualEpsilon, &s.prior)
	for i := range preludeCount {
		copy(s.blocks[bank][i], s.blocks[1-bank][i])
	}
	copy(x, s.prelude)
}

type inklingScratch struct {
	inklingResidualScratch
	prompt                   []inklingPromptToken
	promptInputs, promptFFN  [][]float32
	inputData, ffnData       []float32
	stateNorm                []float32
	inputs                   [3][]float32
	messages                 [4][]float32
	controlInput, down, gain []float32
	forget, mixScores        []float32
	rel, sinks, tapsK, tapsV []float32
	attention                inklingAttentionTask
	logitSoftcap             inklingLogitSoftcapTask
}

func (s *inklingScratch) prepare(dim, blockCount int) {
	for i := range s.inputs {
		ensureLenNoClear(&s.inputs[i], dim)
	}
	for i := range s.messages {
		ensureLenNoClear(&s.messages[i], dim)
	}
	ensureLenNoClear(&s.controlInput, 2*dim)
	ensureLenNoClear(&s.mixScores, blockCount+1)
}

func (s *inklingScratch) loopMessages(queries []float32, blocks [][]float32, prior []float32) {
	dim := len(prior)
	for j := range s.messages {
		inklingMix(blocks, prior, queries[j*dim:(j+1)*dim], s.messages[j], s.mixScores)
	}
}

func (s *inklingScratch) control(x, message []float32, w inklingControl) {
	n := len(x)
	left, right := s.controlInput[:n:n], s.controlInput[n:]
	rmsNormInto(x, nil, inklingResidualEpsilon, &left)
	rmsNormInto(message, nil, inklingResidualEpsilon, &right)
	w.Down.MatvecInto(s.controlInput, &s.down)
	w.Gain.MatvecInto(s.down, &s.gain)
	w.Forget.MatvecInto(s.down, &s.forget)
	for i := range x {
		x[i] = x[i] - float32(math.Tanh(float64(s.forget[i])))*x[i] +
			float32(math.Tanh(float64(s.gain[i])))*message[i]
	}
}

func projectInklingAttention(layer *inklingLayer, sharedInput bool, buf *DecodeBuffer) {
	if inklingMetalAttention(layer.MetalAttention, sharedInput, buf) {
		return
	}
	projectInklingAttentionCPU(layer, sharedInput, buf)
}

func projectInklingAttentionCPU(layer *inklingLayer, sharedInput bool, buf *DecodeBuffer) {
	s := &buf.inkling
	query, key, value := s.inputs[0], s.inputs[1], s.inputs[2]
	q8 := useQ8Activations.Load()
	if sharedInput {
		if q8 && matvecQ8_0GroupInto(
			[]Weight{layer.WQ, layer.WK, layer.WV, layer.Rel, layer.SinkProj, layer.Gate}, query,
			[]*[]float32{&buf.Q, &buf.K, &buf.V, &s.rel, &s.sinks, &buf.AttnGate},
		) {
			return
		}
		key, value = query, query
	}
	layer.WK.MatvecInto(key, &buf.K)
	layer.WV.MatvecInto(value, &buf.V)
	if !sharedInput && q8 && matvecQ8_0GroupInto(
		[]Weight{layer.WQ, layer.Rel, layer.SinkProj, layer.Gate}, query,
		[]*[]float32{&buf.Q, &s.rel, &s.sinks, &buf.AttnGate},
	) {
		return
	}
	layer.WQ.MatvecInto(query, &buf.Q)
	layer.Rel.MatvecInto(query, &s.rel)
	layer.SinkProj.MatvecInto(query, &s.sinks)
	layer.Gate.MatvecInto(query, &buf.AttnGate)
}

func inklingLayerForward(cfg Config, w *inklingWeights, layer *inklingLayer, physical, pos, maxLen int, visit *inklingVisitCache,
	cur []float32, blocks [][]float32, blockCount int, withMessages bool, logScale float32, buf *DecodeBuffer) int {
	count := inklingLayerPrepareFFN(cfg, w, layer, physical, pos, maxLen, visit, cur, blocks, blockCount, withMessages, logScale, buf)
	ffn := buf.inkling.inputs[0]
	if w.resident != nil || !w.metalDecodeExperts || !inklingMetalExperts(layer.MetalExperts, layer.MoE, ffn, buf) {
		sparseMoEForward(layer.MoE, ffn, buf)
	}
	inklingLayerFinishFFN(w, layer, visit, cfg.NKVHeads*cfg.HeadDim, pos, cur, buf.Proj)
	return count
}

func inklingLayerPrepareFFN(cfg Config, w *inklingWeights, layer *inklingLayer, physical, pos, maxLen int, visit *inklingVisitCache,
	cur []float32, blocks [][]float32, blockCount int, withMessages bool, logScale float32, buf *DecodeBuffer) int {
	s := &buf.inkling
	dim, headDim, kvWidth := cfg.Dim, cfg.HeadDim, cfg.NKVHeads*cfg.HeadDim
	if len(layer.AttnResQuery) == 0 {
		for i := range s.inputs {
			copy(s.inputs[i], cur)
		}
	} else {
		rmsNormInto(cur, nil, inklingResidualEpsilon, &s.stateNorm)
		for i := range s.inputs {
			if i > 0 && layer.SWA {
				copy(s.inputs[i], s.inputs[0])
				continue
			}
			inklingMix(blocks[:blockCount], s.stateNorm, layer.AttnResQuery[i*dim:(i+1)*dim], s.inputs[i], s.mixScores)
		}
	}
	norms := [3][]float32{layer.QNorm, layer.KNorm, layer.VNorm}
	if layer.SWA {
		norms = [3][]float32{layer.AttnNorm, layer.AttnNorm, layer.AttnNorm}
	}
	for i := range s.inputs {
		if withMessages {
			s.control(s.inputs[i], s.messages[i], layer.Controls[i])
		}
		if layer.SWA && !withMessages && i > 0 {
			copy(s.inputs[i], s.inputs[0])
		} else {
			rmsNormInto(s.inputs[i], norms[i], cfg.RMSNormEps, &s.inputs[i])
		}
	}
	if w.resident != nil {
		projectInklingAttentionCPU(layer, layer.SWA && !withMessages, buf)
	} else {
		projectInklingAttention(layer, layer.SWA && !withMessages, buf)
	}

	window, tau := maxLen, logScale
	var tapsK, tapsV []float32
	if layer.SWA {
		window, tau = min(w.SlidingWindow, maxLen), 1
	} else {
		layer.KConvProj.MatvecInto(s.inputs[1], &s.tapsK)
		layer.VConvProj.MatvecInto(s.inputs[2], &s.tapsV)
		tapsK, tapsV = s.tapsK, s.tapsV
	}
	taps := w.ConvWidth
	kvHistory, modelHistory := kvWidth*(taps-1), dim*(taps-1)
	ensureLenNoClear(&visit.conv, 2*(kvHistory+modelHistory))
	inklingConvolve(buf.K, layer.KConv, tapsK, visit.conv[:kvHistory], taps, headDim, pos)
	inklingConvolve(buf.V, layer.VConv, tapsV, visit.conv[kvHistory:2*kvHistory], taps, headDim, pos)
	inklingClipHeads(buf.Q, layer.QClip, headDim, w.QKClip, tau)
	inklingClipHeads(buf.K, nil, headDim, w.QKClip, 1)
	inklingClipHeads(s.rel, layer.RelClip, w.RelativeWidth, w.RelativeClip, tau)
	perHeadRMSNormUnitInPlace(buf.V, headDim, cfg.NKVHeads, cfg.RMSNormEps)
	visit.storeKV(buf.K, buf.V, pos, window)

	ensureLenNoClear(&buf.AttnOut, cfg.NHeads*headDim)
	s.attention = inklingAttentionTask{
		state: visit, query: buf.Q, relative: s.rel, bias: layer.RelBias, sinks: s.sinks, out: buf.AttnOut,
		start: max(0, pos-window+1), pos: pos, dim: headDim, relDim: w.RelativeWidth, width: kvWidth,
		groups: cfg.NHeads / cfg.NKVHeads, scale: float32(1 / math.Sqrt(float64(headDim))),
	}
	if pos-s.attention.start+1 < 64 {
		s.attention.runRows(0, cfg.NHeads)
	} else {
		parallelChunksTask(cfg.NHeads, &s.attention)
	}
	s.attention = inklingAttentionTask{}
	for i, gate := range buf.AttnGate {
		buf.AttnOut[i] *= nemotronSigmoid(gate)
	}
	layer.WO.MatvecInto(buf.AttnOut, &buf.AttnProj)
	attnHistoryEnd := 2*kvHistory + modelHistory
	inklingConvolve(buf.AttnProj, layer.PostConv, nil, visit.conv[2*kvHistory:attnHistoryEnd], taps, dim, pos)
	if physical%w.BlockSize == 0 {
		rmsNormInto(cur, nil, inklingResidualEpsilon, &blocks[blockCount])
		blockCount++
		copy(cur, buf.AttnProj)
	} else {
		addInPlace(cur, buf.AttnProj)
	}

	rmsNormInto(cur, nil, inklingResidualEpsilon, &s.stateNorm)
	ffn := s.inputs[0]
	inklingMix(blocks[:blockCount], s.stateNorm, layer.FFNResQuery, ffn, s.mixScores)
	if withMessages {
		s.control(ffn, s.messages[3], layer.Controls[3])
	}
	rmsNormInto(ffn, layer.FFNNorm, cfg.RMSNormEps, &ffn)
	return blockCount
}

func inklingLayerFinishFFN(w *inklingWeights, layer *inklingLayer, visit *inklingVisitCache, kvWidth, pos int, cur, ffn []float32) {
	taps := w.ConvWidth
	attnHistoryEnd := (2*kvWidth + len(cur)) * (taps - 1)
	inklingConvolve(ffn, layer.FFNConv, nil, visit.conv[attnHistoryEnd:], taps, len(cur), pos)
	addInPlace(cur, ffn)
}

func (r *Runner) forwardInklingBody(cache *KVCache, buf *DecodeBuffer, token uint32, pos int) {
	cfg, w := r.config, &r.inkling
	s := &buf.inkling
	blocks := (len(w.Layers) + w.BlockSize - 1) / w.BlockSize
	s.prepare(cfg.Dim, blocks)
	s.inklingResidualScratch.prepare(cfg.Dim, blocks)
	r.inklingEmbedding(token, &buf.X)
	tau := w.positionScale(pos)
	visit, bank, count := 0, 0, 0
	step := func(physical int, withMessages bool) {
		count = inklingLayerForward(cfg, w, &w.Layers[physical], physical, pos, cache.MaxLen,
			&cache.inkling.visits[visit], buf.X, s.blocks[bank], count, withMessages, tau, buf)
		visit++
	}
	for i := 0; i < w.LoopStart; i++ {
		step(i, false)
	}
	copy(s.prelude, buf.X)
	preludeCount := count
	for pass := 0; pass < w.LoopCount; pass++ {
		var priorBlocks [][]float32
		if pass > 0 {
			// The first block begins at the common prelude and adds no
			// information to the prior-pass bank; include the prior output.
			priorBlocks = s.blocks[bank][preludeCount+1 : count]
			bank = 1 - bank
			s.resetLoopPass(buf.X, bank, preludeCount)
			count = preludeCount
		}
		for i := w.LoopStart; i < w.LoopEnd; i++ {
			if pass > 0 {
				s.loopMessages(w.Layers[i].LoopQueries, priorBlocks, s.prior)
			}
			step(i, pass > 0)
		}
	}
	for i := w.LoopEnd; i < len(w.Layers); i++ {
		step(i, false)
	}
	r.finishInklingBody(buf, buf.X, s.blocks[bank][:count])
}

func (r *Runner) forwardInklingToken(cache *KVCache, buf *DecodeBuffer, token uint32, pos int, logits *[]float32) bool {
	resident, _ := r.forwardInklingTokenContext(context.Background(), cache, buf, token, pos, logits)
	return resident
}

func (r *Runner) forwardInklingTokenContext(ctx context.Context, cache *KVCache, buf *DecodeBuffer, token uint32, pos int, logits *[]float32) (bool, error) {
	resident, err := r.forwardInklingRawLogits(ctx, cache, buf, token, pos, logits)
	if err == nil && r.inkling.LogitSoftcap > 0 {
		buf.inkling.softcapLogits(*logits, r.inkling.LogitSoftcap)
	}
	return resident, err
}

func (r *Runner) forwardInklingRawLogits(ctx context.Context, cache *KVCache, buf *DecodeBuffer, token uint32, pos int, logits *[]float32) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if resident, err := r.tryInklingResidentRaw(ctx, cache, buf, token, pos, logits); resident || err != nil {
		return resident, err
	}
	r.forwardInklingBody(cache, buf, token, pos)
	r.projectInklingRawLogits(buf, logits)
	return false, nil
}

// A selected token consumes the step's output. Otherwise logits contains the
// materialized scores expected by the existing sampler.
func (r *Runner) forwardInklingGreedyContext(ctx context.Context, cache *KVCache, buf *DecodeBuffer, token uint32, pos int, recent []uint32, penalty float32, logits *[]float32) (next uint32, selected, resident bool, err error) {
	cap := r.inkling.LogitSoftcap
	if len(recent) == 0 {
		penalty = 1
	}
	if cap <= 0 || !finite32(cap) || penalty < 1 || !finite32(penalty) || os.Getenv("GOPHERLLM_NO_INKLING_GREEDY_SOFTCAP") == "1" {
		resident, err = r.forwardInklingTokenContext(ctx, cache, buf, token, pos, logits)
		return 0, false, resident, err
	}
	resident, err = r.forwardInklingRawLogits(ctx, cache, buf, token, pos, logits)
	if err != nil {
		return 0, false, resident, err
	}
	next, selected = argmaxInklingSoftcap(*logits, cap, recent, penalty)
	if !selected {
		buf.inkling.softcapLogits(*logits, cap)
	}
	return next, selected, resident, nil
}

func (w *inklingWeights) positionScale(pos int) float32 {
	return 1 + w.LogScaleAlpha*float32(math.Log(max(1, float64(pos+1)/float64(w.LogScaleFloor))))
}

func (r *Runner) inklingEmbedding(token uint32, out *[]float32) {
	r.inkling.TokenEmbd.RowInto(int(token), r.config.Dim, out)
	rmsNormInto(*out, r.inkling.TokNorm, r.config.RMSNormEps, out)
}

func (r *Runner) finishInklingBody(buf *DecodeBuffer, x []float32, blocks [][]float32) {
	s, w, cfg := &buf.inkling, &r.inkling, r.config
	rmsNormInto(x, nil, inklingResidualEpsilon, &s.stateNorm)
	inklingMix(blocks, s.stateNorm, w.OutputResQuery, s.inputs[0], s.mixScores)
	rmsNormInto(s.inputs[0], w.OutputNorm, cfg.RMSNormEps, &buf.XN)
}

func (r *Runner) projectInklingLogits(buf *DecodeBuffer, logits *[]float32) {
	r.projectInklingRawLogits(buf, logits)
	if r.inkling.LogitSoftcap > 0 {
		buf.inkling.softcapLogits(*logits, r.inkling.LogitSoftcap)
	}
}

func (r *Runner) projectInklingRawLogits(buf *DecodeBuffer, logits *[]float32) {
	r.inkling.Output.MatvecInto(buf.XN, logits)
	*logits = (*logits)[:r.config.VocabSize]
}

// cap is positive and finite and penalty is finite and at least one.
func argmaxInklingSoftcap(logits []float32, cap float32, recent []uint32, penalty float32) (uint32, bool) {
	inv := 1 / cap
	best, score := 0, negInf32
	cutoff := float32(math.NaN()) // No raw input can be excluded before a positive winner.
	for i, raw := range logits {
		if raw <= cutoff {
			continue
		}
		v := cap * fastTanhF32(raw*inv)
		if !finite32(v) || v <= score {
			continue
		}
		if penalty > 1 {
			for _, token := range recent {
				if token == uint32(i) {
					v = penalizeRepeatedLogit(v, penalty)
				}
			}
		}
		if v > score {
			best, score = i, v
			if score > 0 {
				cutoff = inklingSoftcapCutoff(cap, inv, score)
			}
		}
	}
	return uint32(best), finite32(score)
}

// On the small positive branch, TanhF32 multiplies x by a polynomial in
// [0, 1]. The rounded cap*x is therefore an upper bound. Search the positive
// float32 bit patterns for the end of the interval excluded by that bound.
// Nonpositive inputs cannot beat it either, and repeat penalties only lower
// scores. Inputs are visited in index order so equality can be pruned.
func inklingSoftcapCutoff(cap, inv, score float32) float32 {
	lo, hi := uint32(0), math.Float32bits(math.MaxFloat32)
	for lo < hi {
		mid := lo + (hi-lo+1)/2
		x := math.Float32frombits(mid) * inv
		if x < .25 && cap*x <= score {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return math.Float32frombits(lo)
}

type inklingLogitSoftcapTask struct {
	logits []float32
	cap    float32
}

func (t *inklingLogitSoftcapTask) runRows(start, end int) {
	softcapF32(t.logits[start:end], t.cap)
}

func (s *inklingScratch) softcapLogits(logits []float32, cap float32) {
	if len(logits) < 32*1024 {
		softcapF32(logits, cap)
		return
	}
	// The published Inkling vocabulary has about 200k output rows. Each
	// worker transforms a contiguous disjoint slice with the scalar kernel.
	s.logitSoftcap = inklingLogitSoftcapTask{logits: logits, cap: cap}
	parallelRowsBatchedTask(len(logits), &s.logitSoftcap)
	s.logitSoftcap = inklingLogitSoftcapTask{}
}
