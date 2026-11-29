package engine

import "math"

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
}

func (r *Runner) inklingWorkspace(cacheLen int) (*KVCache, *DecodeBuffer) {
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

type inklingScratch struct {
	blocks                    [2][][]float32
	blockData                 [2][]float32
	prelude, prior, stateNorm []float32
	inputs                    [3][]float32
	messages                  [4][]float32
	controlInput, down, gain  []float32
	forget, mixScores         []float32
	rel, sinks, tapsK, tapsV  []float32
	attention                 inklingAttentionTask
}

func (s *inklingScratch) prepare(dim, blockCount int) {
	for i := range s.blocks {
		s.blocks[i] = reuseBatchViews(&s.blockData[i], &s.blocks[i], blockCount, dim)
	}
	for i := range s.inputs {
		ensureLenNoClear(&s.inputs[i], dim)
	}
	for i := range s.messages {
		ensureLenNoClear(&s.messages[i], dim)
	}
	ensureLenNoClear(&s.prelude, dim)
	ensureLenNoClear(&s.controlInput, 2*dim)
	ensureLenNoClear(&s.mixScores, blockCount+1)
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

func inklingLayerForward(cfg Config, w *inklingWeights, layer *inklingLayer, physical, pos, maxLen int, visit *inklingVisitCache,
	blocks [][]float32, blockCount int, withMessages bool, logScale float32, buf *DecodeBuffer) int {
	s := &buf.inkling
	dim, headDim, kvWidth := cfg.Dim, cfg.HeadDim, cfg.NKVHeads*cfg.HeadDim
	cur := buf.X[:dim]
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
	query, key, value := s.inputs[0], s.inputs[1], s.inputs[2]
	layer.WQ.MatvecInto(query, &buf.Q)
	layer.WK.MatvecInto(key, &buf.K)
	layer.WV.MatvecInto(value, &buf.V)
	layer.Rel.MatvecInto(query, &s.rel)
	layer.SinkProj.MatvecInto(query, &s.sinks)

	window, tau := maxLen, logScale
	var tapsK, tapsV []float32
	if layer.SWA {
		window, tau = min(w.SlidingWindow, maxLen), 1
	} else {
		layer.KConvProj.MatvecInto(key, &s.tapsK)
		layer.VConvProj.MatvecInto(value, &s.tapsV)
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
	if pos < 16 {
		s.attention.runRows(0, cfg.NHeads)
	} else {
		parallelChunksTask(cfg.NHeads, &s.attention)
	}
	s.attention = inklingAttentionTask{}
	layer.Gate.MatvecInto(query, &buf.AttnGate)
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
	sparseMoEForward(layer.MoE, ffn, buf)
	inklingConvolve(buf.Proj, layer.FFNConv, nil, visit.conv[attnHistoryEnd:], taps, dim, pos)
	addInPlace(cur, buf.Proj)
	return blockCount
}

func (r *Runner) forwardInklingBody(cache *KVCache, buf *DecodeBuffer, token uint32, pos int) {
	cfg, w := r.config, &r.inkling
	s := &buf.inkling
	s.prepare(cfg.Dim, (len(w.Layers)+w.BlockSize-1)/w.BlockSize)
	w.TokenEmbd.RowInto(int(token), cfg.Dim, &buf.X)
	rmsNormInto(buf.X, w.TokNorm, cfg.RMSNormEps, &buf.X)
	tau := 1 + w.LogScaleAlpha*float32(math.Log(max(1, float64(pos+1)/float64(w.LogScaleFloor))))
	visit, bank, count := 0, 0, 0
	step := func(physical int, withMessages bool) {
		count = inklingLayerForward(cfg, w, &w.Layers[physical], physical, pos, cache.MaxLen,
			&cache.inkling.visits[visit], s.blocks[bank], count, withMessages, tau, buf)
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
			rmsNormInto(buf.X, nil, inklingResidualEpsilon, &s.prior)
			bank = 1 - bank
			for i := range preludeCount {
				copy(s.blocks[bank][i], s.blocks[1-bank][i])
			}
			count = preludeCount
			copy(buf.X, s.prelude)
		}
		for i := w.LoopStart; i < w.LoopEnd; i++ {
			if pass > 0 {
				for j := range s.messages {
					q := w.Layers[i].LoopQueries[j*cfg.Dim : (j+1)*cfg.Dim]
					inklingMix(priorBlocks, s.prior, q, s.messages[j], s.mixScores)
				}
			}
			step(i, pass > 0)
		}
	}
	for i := w.LoopEnd; i < len(w.Layers); i++ {
		step(i, false)
	}
	rmsNormInto(buf.X, nil, inklingResidualEpsilon, &s.stateNorm)
	inklingMix(s.blocks[bank][:count], s.stateNorm, w.OutputResQuery, s.inputs[0], s.mixScores)
	rmsNormInto(s.inputs[0], w.OutputNorm, cfg.RMSNormEps, &buf.XN)
}

func (r *Runner) projectInklingLogits(buf *DecodeBuffer, logits *[]float32) {
	r.inkling.Output.MatvecInto(buf.XN, logits)
	*logits = (*logits)[:r.config.VocabSize]
	if r.inkling.LogitSoftcap > 0 {
		softcapF32(*logits, r.inkling.LogitSoftcap)
	}
}
