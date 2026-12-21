//go:build darwin && cgo && metal

package engine

import metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"

type nemoMetal struct{ banks *metalbackend.NemoExperts }

func newNemoDevice() nemoDevice {
	banks := metalbackend.NewNemoExperts(&iq2XXSGrid, &iq2XSGrid, &iq1Grid, &iq2SGrid)
	if banks == nil {
		return nil
	}
	return &nemoMetal{banks: banks}
}

func (d *nemoMetal) close() { d.banks.Close() }

func nemoMatrix(w *MetalWeight) *metalbackend.Weight {
	if w != nil {
		switch w.typ {
		case GGMLTypeQ4_K:
			return w.q4
		case GGMLTypeQ5_K:
			return w.q5
		case GGMLTypeQ6_K:
			return w.q6
		case GGMLTypeIQ4_XS:
			return w.iq4xs
		}
	}
	return nil
}

func (d *nemoMetal) feedForward(l *nemoLayer, b *DecodeBuffer) bool {
	up, down := nemoMatrix(l.up.Metal), nemoMatrix(l.down.Metal)
	if !metalFusedFFNEnabled || up == nil || down == nil {
		return false
	}
	ensureLenNoClear(&b.Proj, l.down.Rows)
	return d.banks.FeedForward(up, down, b.XN, b.Proj)
}

func prepareNemoIQ4XS(w Weight, borrow bool) *MetalWeight {
	if !metalFusedFFNEnabled || w.Type != GGMLTypeIQ4_XS {
		return nil
	}
	p := metalbackend.PrepareIQ4XS(w.Raw, w.Rows, w.Cols, borrow)
	if p == nil {
		return nil
	}
	return &MetalWeight{typ: w.Type, rows: w.Rows, cols: w.Cols, iq4xs: p}
}

// Narrow Q8 projections normally run on the CPU. Here they share the
// submission with all ten experts, including the weighted reduction.
func prepareNemoLatent(w Weight) *MetalWeight {
	if !metalFusedFFNEnabled || w.Type != GGMLTypeQ8_0 {
		return nil
	}
	p := metalbackend.PrepareQ8_0(w.Raw, w.Rows, w.Cols, true)
	if p == nil {
		return nil
	}
	return &MetalWeight{typ: w.Type, rows: w.Rows, cols: w.Cols, q8: p}
}

func (d *nemoMetal) routed(m *nemoExperts, selected []ExpertScore, weights []float32, eps float32, x []float32, out *[]float32) bool {
	if len(selected) != nemoSelected || len(weights) != nemoSelected {
		return false
	}
	var ids [nemoSelected]uint32
	nemoExpertIDs(ids[:], selected)
	ensureLenNoClear(out, m.expand.Rows)
	return d.eval(m, ids[:], x, *out, weights, eps)
}

func (d *nemoMetal) project(m *nemoExperts, selected []ExpertScore, latent, out []float32) bool {
	if len(selected) != nemoSelected {
		return false
	}
	var ids [nemoSelected]uint32
	nemoExpertIDs(ids[:], selected)
	return d.eval(m, ids[:], latent, out, nil, 0)
}

func nemoExpertIDs(dst []uint32, selected []ExpertScore) {
	for i, choice := range selected {
		dst[i] = uint32(choice.Index)
	}
}

// Both prefill and decode use the same packed expert layout. Without
// routing weights the caller supplies the compressed input and reduces
// the individual expert outputs on the CPU.
func (d *nemoMetal) eval(m *nemoExperts, ids []uint32, x, out, weights []float32, eps float32) bool {
	if m.up.Input != nemoLatent || m.up.Output != 4096 || m.down.Input != 4096 || m.down.Output != nemoLatent {
		return false
	}
	var route *metalbackend.NemoRouting
	if weights != nil {
		if m.compress.Metal == nil || m.expand.Metal == nil {
			return false
		}
		route = &metalbackend.NemoRouting{
			Compress: m.compress.Metal.q8, Expand: m.expand.Metal.q8,
			Norm: m.routedNorm, Weights: weights, Epsilon: eps,
		}
	}
	return d.banks.Eval(m.up.Weight.Raw, m.down.Weight.Raw, uint32(m.up.Weight.Type), uint32(m.down.Weight.Type), ids, x, out, route)
}

func (d *nemoMetal) newDeltaState(layers int) nemoSharedState {
	if s := metalbackend.NewNemoState(layers); s != nil {
		return s
	}
	return nil
}

func (d *nemoMetal) delta(l *nemoLayer, s *nemoState, x, out []float32, eps, minDecay float32, streams *[3][]float32) bool {
	g := l.gdp
	if g == nil || l.group == nil || l.group.count != 6 {
		return false
	}
	var mats [7]*metalbackend.Weight
	copy(mats[:], l.group.weights[:])
	mats[6] = nemoMatrix(l.o.Metal)
	var ffn *metalbackend.NemoFFN
	if streams != nil {
		if !metalFusedFFNEnabled {
			return false
		}
		ffn = &metalbackend.NemoFFN{
			Up: nemoMatrix(l.up.Metal), Down: nemoMatrix(l.down.Metal), Streams: *streams,
			Mix: l.attn.mix, Write: l.attn.write, Read: l.ffn.read, Norm: l.ffn.norm,
		}
	}
	shared, _ := s.shared.(*metalbackend.NemoState)
	return d.banks.Delta(mats, x, out, shared, l.slot, g.conv, g.a, g.dt, g.norm, eps, minDecay, ffn)
}
