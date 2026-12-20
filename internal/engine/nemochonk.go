package engine

import (
	"math"
	"sync"
)

// A device evaluates only the selected expert planes. The host owns the
// router, hyper-connections and recurrent state, also on the fallback path.
type nemoExpertDevice interface {
	routed(m *nemoExperts, selected []ExpertScore, weights []float32, eps float32, x []float32, out *[]float32) bool
	feedForward(l *nemoLayer, b *DecodeBuffer) bool
	project(m *nemoExperts, selected []ExpertScore, latent, out []float32) bool
	close()
}

type nemoState struct {
	history, recurrent           []float32
	keys                         [][]float32
	streams                      [3][]float32
	shortcut, gate, alpha, beta  []float32
	planes                       moeDownBatchScratch
	indexQ, indexK, indexWeights []float32
	scores                       []float32
	selected                     attentionTopK
	gather                       *KVCache
}

// Reserve room for the recurrent state and index keys when deciding
// whether a workspace may survive the request. Keys grow on demand.
func (w *nemoWeights) stateBytes(length int, format kvFormat) int64 {
	n := len(w.layers) - w.attentionLayers
	bytes := int64(n*(3*nemoChannels+nemoHeads*nemoKey*nemoValue)) * 4
	if length > w.topK {
		bytes += int64(length) * int64(w.attentionLayers*nemoIndexDim) * 4
		bytes += kvCacheBytes(1, 256, 256, w.topK, format)
	}
	return bytes
}

func (w *nemoWeights) newState() *nemoState {
	n := len(w.layers) - w.attentionLayers
	return &nemoState{
		history:   make([]float32, n*3*nemoChannels),
		recurrent: make([]float32, n*nemoHeads*nemoKey*nemoValue),
		keys:      make([][]float32, w.attentionLayers),
	}
}

func (s *nemoState) reset() {
	clear(s.history)
	clear(s.recurrent)
	for i := range s.keys {
		s.keys[i] = s.keys[i][:0]
	}
}

func (s *nemoState) read(read, norm []float32, eps float32, dst *[]float32) {
	a, b, c := s.streams[0], s.streams[1], s.streams[2]
	ensureLenNoClear(dst, len(a))
	for i, x := range a {
		(*dst)[i] = read[0]*x + read[1]*b[i] + read[2]*c[i]
	}
	rmsNormInto(*dst, norm, eps, dst)
}

func (s *nemoState) write(l nemoLink, update []float32) {
	a, b, c := s.streams[0], s.streams[1], s.streams[2]
	m, v := l.mix, l.write
	for i, u := range update {
		x, y, z := a[i], b[i], c[i]
		a[i] = m[0]*x + m[1]*y + m[2]*z + v[0]*u
		b[i] = m[3]*x + m[4]*y + m[5]*z + v[1]*u
		c[i] = m[6]*x + m[7]*y + m[8]*z + v[2]*u
	}
}

func (r *Runner) forwardNemoChonk(cache *KVCache, b *DecodeBuffer, token uint32, pos int) {
	c, w, s := r.config, r.nemo, cache.nemo
	r.standard.TokenEmbd.RowInto(int(token), c.Dim, &s.streams[0])
	for j := 1; j < 3; j++ {
		ensureLenNoClear(&s.streams[j], c.Dim)
		copy(s.streams[j], s.streams[0])
	}
	// The expert shortcut reads the residual streams before attention.
	// Let Metal stage and evaluate those experts while the main path
	// computes attention and the shared FFN. Join even on early unwinding
	// so no worker can outlive the mapped model or scratch buffers.
	var routed sync.WaitGroup
	defer routed.Wait()
	for i := range w.layers {
		l := &w.layers[i]
		s.read(l.attn.read, l.attn.norm, c.RMSNormEps, &b.XN)
		if l.moe != nil {
			s.read(l.moe.read, l.moe.preNorm, c.RMSNormEps, &s.shortcut)
			if w.device != nil {
				routed.Go(func() { w.route(c, l.moe, s, b) })
			}
		}
		if d := l.gdp; d == nil || d.group == nil || !d.group.project(b.XN, nil, nil, [6]*[]float32{&b.Q, &b.K, &b.V, &s.gate, &s.alpha, &s.beta}) {
			l.q.MatvecInto(b.XN, &b.Q)
			l.k.MatvecInto(b.XN, &b.K)
			l.v.MatvecInto(b.XN, &b.V)
			if d != nil {
				d.gate.MatvecInto(b.XN, &s.gate)
				d.alpha.MatvecInto(b.XN, &s.alpha)
				d.beta.MatvecInto(b.XN, &s.beta)
			}
		}
		if l.gdp != nil {
			s.delta(l, b, c.RMSNormEps, w.minDecay)
		} else {
			w.attention(c, l, cache, b, pos)
		}
		l.o.MatvecInto(b.AttnOut, &b.Proj)
		s.write(l.attn, b.Proj)
		if l.ffn.norm == nil {
			continue
		}
		s.read(l.ffn.read, l.ffn.norm, c.RMSNormEps, &b.XN)
		if w.device == nil || !w.device.feedForward(l, b) {
			// The expert fallback has its own b.ExpertHidden scratch.
			l.up.MatvecInto(b.XN, &b.Hidden)
			nemoActivation(b.Hidden)
			l.down.MatvecInto(b.Hidden, &b.Proj)
		}
		if l.moe != nil {
			if w.device != nil {
				routed.Wait()
			} else {
				w.route(c, l.moe, s, b)
			}
			addInPlace(b.Proj, b.XN2)
		}
		s.write(l.ffn, b.Proj)
	}
	s.read(w.head, r.standard.OutputNorm, c.RMSNormEps, &b.XN)
}

// The soft cap precedes the square. A hard clamp changes router inputs
// in later blocks, even when every activation is below 16.
func nemoActivation(x []float32) {
	for i, v := range x {
		if v <= 0 {
			x[i] = 0
			continue
		}
		v = 16 * float32(math.Tanh(float64(v)/16))
		x[i] = v * v
	}
}

func (w *nemoWeights) route(c Config, m *nemoExperts, s *nemoState, b *DecodeBuffer) {
	m.router.MatvecInto(s.shortcut, &b.RouterLogits)
	// The correction bias changes selection only, not the mixture weights.
	ensureLenNoClear(&b.RouterSelection, c.ExpertCount)
	for i, logit := range b.RouterLogits {
		p := nemotronSigmoid(logit)
		b.RouterLogits[i] = p
		b.RouterSelection[i] = p + m.bias[i]
	}
	selected := selectTopExperts(b.RouterSelection, c.ExpertUsedCount, &b.TopExperts)
	weights := sparseMoESigmoidRoutingWeights(b.RouterLogits, selected, true, &b.ExpertProbs)
	ScaleF32(weights, c.ExpertWeightsScale)
	if w.device != nil && w.device.routed(m, selected, weights, c.RMSNormEps, s.shortcut, &b.XN2) {
		return
	}
	m.compress.MatvecInto(s.shortcut, &b.MoELatent)
	ensureLenNoClear(&s.planes.down, len(selected)*nemoLatent)
	if w.device == nil || !w.device.project(m, selected, b.MoELatent, s.planes.down) {
		s.projectExperts(m, selected, b)
	}
	ensureLenNoClear(&b.MOE, nemoLatent)
	clear(b.MOE)
	for i, weight := range weights {
		AxpyF32(b.MOE, weight, s.planes.down[i*nemoLatent:(i+1)*nemoLatent])
	}
	rmsNormInto(b.MOE, m.routedNorm, c.RMSNormEps, &b.MOE)
	m.expand.MatvecInto(b.MOE, &b.XN2)
}

// Both projections share the same batch of experts. Reuse the down
// projection worker pool with a repeated latent input for the up pass.
func (s *nemoState) projectExperts(m *nemoExperts, selected []ExpertScore, b *DecodeBuffer) {
	width := m.up.Output
	if expertDownBatchReady(m.up, selected) && expertDownBatchReady(m.down, selected) {
		ensureLenNoClear(&s.planes.hidden, len(selected)*width)
		up := moeDownBatchScratch{hidden: s.planes.down, down: s.planes.hidden, sums: s.planes.sums}
		for i := range selected {
			copy(up.hidden[i*nemoLatent:], b.MoELatent)
		}
		expertDownBatchInto(m.up, selected, &up)
		nemoActivation(up.down)
		s.planes.sums = up.sums
		expertDownBatchInto(m.down, selected, &s.planes)
		return
	}
	for i, e := range selected {
		expertMatvecInto(m.up, e.Index, b.MoELatent, &b.ExpertHidden, &b.ExpertRow)
		nemoActivation(b.ExpertHidden)
		out := s.planes.down[i*nemoLatent : (i+1)*nemoLatent]
		expertMatvecInto(m.down, e.Index, b.ExpertHidden, &out, &b.ExpertRow)
	}
}

func (s *nemoState) delta(l *nemoLayer, b *DecodeBuffer, eps, minDecay float32) {
	d := l.gdp
	ensureLenNoClear(&b.AttnOut, nemoHeads*nemoValue)
	hist := s.history[l.slot*3*nemoChannels:]
	// Each worker owns disjoint channels. Consume the projection buffers
	// in place, keeping the convolution taps in GGUF order [Q, all K, all V].
	keyBase, valueBase := len(b.Q), len(b.Q)+len(b.K)
	parallelChunks(nemoHeads, func(lo, hi int) {
		for head := lo; head < hi; head++ {
			q := b.Q[head*nemoKey : (head+1)*nemoKey]
			nemoDeltaConv(q, hist, d.conv, head*nemoKey)
			qwen35L2NormalizeInPlace(q, 1e-6, 1)
			logDecay := d.a[head] * nemotronSoftplus(s.alpha[head]+d.dt[head])
			if minDecay < 0 {
				logDecay = min(max(logDecay, minDecay), 0)
			}
			offset := (l.slot*nemoHeads + head) * nemoValue * nemoKey
			state := s.recurrent[offset : offset+nemoValue*nemoKey]
			ScaleF32(state, float32(math.Exp(float64(logDecay))))
			for step := range nemoSteps {
				index := step*nemoHeads + head
				k := b.K[index*nemoKey : (index+1)*nemoKey]
				nemoDeltaConv(k, hist, d.conv, keyBase+index*nemoKey)
				qwen35L2NormalizeInPlace(k, 1e-6, 1)
				v := b.V[index*nemoValue : (index+1)*nemoValue]
				nemoDeltaConv(v, hist, d.conv, valueBase+index*nemoValue)
				nemoDeltaUpdate(state, k, v, nemotronSigmoid(s.beta[index]))
			}
			start := head * nemoValue
			out := b.AttnOut[start : start+nemoValue]
			for j := range out {
				row := state[j*nemoKey : (j+1)*nemoKey]
				out[j] = DotF32(row, q) * float32(1/math.Sqrt(nemoKey)) * siluExact(s.gate[start+j])
			}
			rmsNormInto(out, d.norm[start:start+nemoValue], eps, &out)
		}
	})
}

func nemoDeltaConv(channels, history, kernel []float32, first int) {
	history, kernel = history[3*first:], kernel[4*first:]
	for i, x := range channels {
		h, k := history[3*i:3*i+3], kernel[4*i:4*i+4]
		channels[i] = siluExact(h[0]*k[0] + h[1]*k[1] + h[2]*k[2] + x*k[3])
		h[0], h[1], h[2] = h[1], h[2], x
	}
}

// Store only the 64 value rows used by Nano. The three key/value updates
// are ordered, with one decay before the first and one read after the last.
func nemoDeltaUpdate(state, key, value []float32, beta float32) {
	for j, v := range value {
		row := state[j*len(key) : (j+1)*len(key)]
		AxpyF32(row, beta*(v-DotF32(row, key)), key)
	}
}
