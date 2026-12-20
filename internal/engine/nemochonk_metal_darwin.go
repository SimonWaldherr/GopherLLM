//go:build darwin && cgo && metal

package engine

import metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"

type nemoMetal struct{ banks *metalbackend.NemoExperts }

func newNemoExpertDevice() nemoExpertDevice {
	banks := metalbackend.NewNemoExperts(&iq2XXSGrid, &iq2XSGrid, &iq1Grid, &iq2SGrid)
	if banks == nil {
		return nil
	}
	return &nemoMetal{banks: banks}
}

func (d *nemoMetal) close() { d.banks.Close() }

func (d *nemoMetal) feedForward(l *nemoLayer, b *DecodeBuffer) bool {
	up, down := l.up.Metal, l.down.Metal
	if !metalFusedFFNEnabled || up == nil || down == nil || up.typ != down.typ {
		return false
	}
	ensureLenNoClear(&b.Proj, down.rows)
	switch up.typ {
	case GGMLTypeQ4_K:
		return d.banks.FeedForward(up.q4, down.q4, b.XN, b.Proj)
	case GGMLTypeQ5_K:
		return d.banks.FeedForward(up.q5, down.q5, b.XN, b.Proj)
	}
	return false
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
	if m.compress.Metal == nil || m.expand.Metal == nil {
		return false
	}
	ensureLenNoClear(out, m.expand.Rows)
	route := metalbackend.NemoRouting{
		Compress: m.compress.Metal.q8, Expand: m.expand.Metal.q8,
		Norm: m.routedNorm, Weights: weights, Epsilon: eps,
	}
	return d.eval(m, selected, x, *out, &route)
}

func (d *nemoMetal) project(m *nemoExperts, selected []ExpertScore, latent, out []float32) bool {
	return d.eval(m, selected, latent, out, nil)
}

func (d *nemoMetal) eval(m *nemoExperts, selected []ExpertScore, x, out []float32, route *metalbackend.NemoRouting) bool {
	var ids [10]uint32
	if len(selected) != len(ids) || m.up.Input != nemoLatent || m.up.Output != 4096 || m.down.Input != 4096 || m.down.Output != nemoLatent {
		return false
	}
	for i, choice := range selected {
		ids[i] = uint32(choice.Index)
	}
	return d.banks.Eval(m.up.Weight.Raw, m.down.Weight.Raw, uint32(m.up.Weight.Type), uint32(m.down.Weight.Type), ids, x, out, route)
}
