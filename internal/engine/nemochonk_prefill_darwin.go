//go:build darwin && cgo && metal

package engine

import (
	"context"
	"sync"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

// At most 64 token rows share each projection and a staging area
// containing only the distinct experts selected in this layer.
const nemoPromptChunk = 64

type nemoPrompt struct {
	tokens                    []nemoState
	streams                   [3][]float32
	x, shortcut, proj, routed []float32
	q, k, v, attn             []float32
	router                    DecodeBuffer
	scores                    []float32
}

func (d *nemoMetal) prefill(ctx context.Context, r *Runner, cache *KVCache, b *DecodeBuffer, tokens []uint32) bool {
	if !metalFusedFFNEnabled {
		return false
	}
	chunk := min(nemoPromptChunk, len(tokens), prefillChunkSize(r.config))
	if chunk < 2 {
		return false
	}
	dim := r.config.Dim
	p := nemoPrompt{tokens: make([]nemoState, chunk)}
	for start := 0; start < len(tokens); start += chunk {
		if ctx.Err() != nil {
			return false
		}
		part := tokens[start:min(start+chunk, len(tokens))]
		if len(part) == 1 {
			r.forwardNemoChonk(cache, b, part[0], start)
			break
		}
		// Each stream has contiguous token rows for the shared FFN.
		for j := range p.streams {
			ensureLenNoClear(&p.streams[j], len(part)*dim)
			for i := range part {
				p.tokens[i].streams[j] = nemoRow(p.streams[j], i, dim)
			}
		}
		for i, tok := range part {
			s := &p.tokens[i]
			r.standard.TokenEmbd.RowInto(int(tok), dim, &s.streams[0])
			for j := 1; j < 3; j++ {
				copy(s.streams[j], s.streams[0])
			}
		}
		for _, dst := range []*[]float32{&p.x, &p.shortcut, &p.proj, &p.routed} {
			ensureLenNoClear(dst, len(part)*dim)
		}
		for i := range r.nemo.layers {
			if ctx.Err() != nil || !p.layer(d, r, cache, &r.nemo.layers[i], start, len(part)) {
				return false
			}
		}
		if start+len(part) == len(tokens) {
			p.tokens[len(part)-1].read(r.nemo.head, r.standard.OutputNorm, r.config.RMSNormEps, &b.XN)
		}
	}
	return true
}

func nemoRow(x []float32, i, width int) []float32 { return x[i*width : (i+1)*width : (i+1)*width] }

func (p *nemoPrompt) layer(d *nemoMetal, r *Runner, cache *KVCache, l *nemoLayer, start, count int) bool {
	c, w := r.config, r.nemo
	for i := range count {
		if m := l.moe; m != nil {
			shortcut := nemoRow(p.shortcut, i, c.Dim)
			p.tokens[i].read(m.read, m.preNorm, c.RMSNormEps, &shortcut)
		}
		x := nemoRow(p.x, i, c.Dim)
		p.tokens[i].read(l.attn.read, l.attn.norm, c.RMSNormEps, &x)
	}
	var join sync.WaitGroup
	routed := true
	if l.moe != nil {
		join.Go(func() { routed = p.route(d, c, l.moe, count) })
		defer join.Wait()
	}
	fused := l.gdp != nil && l.ffn.norm != nil && d.delta(l, cache.nemo, p.x, p.proj, c.RMSNormEps, w.minDecay, &p.streams)
	if !fused {
		if l.gdp != nil {
			if !d.delta(l, cache.nemo, p.x, p.proj, c.RMSNormEps, w.minDecay, nil) {
				return false
			}
		} else if !p.attention(d, r, cache, l, start, count) {
			return false
		}
		for i := range count {
			s := &p.tokens[i]
			s.write(l.attn, nemoRow(p.proj, i, c.Dim))
			if l.ffn.norm != nil {
				x := nemoRow(p.x, i, c.Dim)
				s.read(l.ffn.read, l.ffn.norm, c.RMSNormEps, &x)
			}
		}
		if l.ffn.norm == nil {
			return true
		}
		if !d.banks.FeedForward(nemoMatrix(l.up.Metal), nemoMatrix(l.down.Metal), p.x, p.proj) {
			return false
		}
	}
	if l.moe != nil {
		join.Wait()
		if !routed {
			return false
		}
		addInPlace(p.proj, p.routed)
	}
	for i := range count {
		p.tokens[i].write(l.ffn, nemoRow(p.proj, i, c.Dim))
	}
	return true
}

func (p *nemoPrompt) attention(d *nemoMetal, r *Runner, cache *KVCache, l *nemoLayer, start, count int) bool {
	if l.group == nil || l.group.count != 3 {
		return false
	}
	c := r.config
	qdim := c.NHeads * c.HeadDim
	ensureLenNoClear(&p.q, count*qdim)
	ensureLenNoClear(&p.k, count*c.HeadDim)
	ensureLenNoClear(&p.v, count*c.ValueDim)
	ensureLenNoClear(&p.attn, count*qdim)
	if !d.banks.Project(l.group.weights[:3], p.x, p.q, p.k, p.v) {
		return false
	}
	var b DecodeBuffer
	for i := range count {
		b.XN = nemoRow(p.x, i, c.Dim)
		b.Q = nemoRow(p.q, i, qdim)
		b.K = nemoRow(p.k, i, c.HeadDim)
		b.V = nemoRow(p.v, i, c.ValueDim)
		b.AttnOut = nemoRow(p.attn, i, qdim)
		r.nemo.attention(c, l, cache, &b, start+i)
	}
	return d.banks.Project([]*metalbackend.Weight{nemoMatrix(l.o.Metal)}, p.attn, p.proj)
}

func (p *nemoPrompt) route(d *nemoMetal, c Config, m *nemoExperts, count int) bool {
	if len(m.router.F32) != c.ExpertCount*c.Dim || c.ExpertUsedCount != nemoSelected {
		return false
	}
	// Keep each router row hot across the prompt, preserving the dot
	// product order used in decode. Ranking still runs per token.
	ensureLenNoClear(&p.scores, count*c.ExpertCount)
	parallelRows(c.ExpertCount, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			w := nemoRow(m.router.F32, row, c.Dim)
			for j := range count {
				p.scores[j*c.ExpertCount+row] = DotF32(w, nemoRow(p.shortcut, j, c.Dim))
			}
		}
	})
	var ids [nemoPromptChunk * nemoSelected]uint32
	var mix [nemoPromptChunk * nemoSelected]float32
	for j := range count {
		p.router.RouterLogits = nemoRow(p.scores, j, c.ExpertCount)
		sel, weights := nemoSelect(c, m, &p.router)
		nemoExpertIDs(ids[j*nemoSelected:], sel)
		copy(mix[j*nemoSelected:], weights)
	}
	n := count * nemoSelected
	return d.eval(m, ids[:n], p.shortcut, p.routed, mix[:n], c.RMSNormEps)
}
