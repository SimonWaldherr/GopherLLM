//go:build darwin && cgo && metal

package engine

import (
	"math"
	"unsafe"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

type inklingResidentGraph struct {
	graph   *metalbackend.InklingGraph
	owned   []*metalbackend.Weight
	experts []*metalbackend.InklingExperts
}

func (g *inklingResidentGraph) close() {
	if g == nil {
		return
	}
	if g.graph != nil {
		metalbackend.ReleaseInklingGraph(g.graph)
		g.graph = nil
	}
	for _, weight := range g.owned {
		metalbackend.Release(weight)
	}
	for _, bank := range g.experts {
		metalbackend.ReleaseInklingExperts(bank)
	}
	g.owned, g.experts = nil, nil
}

// A resident graph borrows the published model's large matrices. Allow small
// owned matrices for fixtures and scalar tensors that need conversion.
const inklingResidentMaxWeightCopy = 16 << 20

func prepareInklingResident(cfg Config, w *inklingWeights, canBorrow func([]byte) bool) *inklingResidentGraph {
	if w == nil || canBorrow == nil || cfg.NLayers != len(w.Layers) ||
		cfg.Dim <= 0 || cfg.VocabSize <= 0 || cfg.VocabSize > w.VocabPadded ||
		len(w.OutputNorm) != cfg.Dim || len(w.OutputResQuery) != cfg.Dim {
		return nil
	}
	g := &inklingResidentGraph{}
	head, typ := g.matrix(w.Output, inklingResidentHead(w.Output), w.VocabPadded, cfg.Dim, canBorrow, false)
	if head == nil {
		return nil
	}
	final := make([]float32, 0, 2*cfg.Dim)
	final = append(final, w.OutputNorm...)
	final = append(final, w.OutputResQuery...)
	g.graph = metalbackend.NewInklingGraph(metalbackend.InklingGraphConfig{
		Dim: cfg.Dim, Heads: cfg.NHeads, KVHeads: cfg.NKVHeads, HeadDim: cfg.HeadDim,
		RelDim: w.RelativeWidth, ConvWidth: w.ConvWidth, Window: w.SlidingWindow,
		Layers: cfg.NLayers, LoopStart: w.LoopStart, LoopEnd: w.LoopEnd, LoopCount: w.LoopCount,
		BlockSize: w.BlockSize, Hidden: cfg.ExpertFeedForwardDim, Experts: cfg.ExpertCount,
		TopK: cfg.ExpertUsedCount, Vocab: cfg.VocabSize, Epsilon: cfg.RMSNormEps,
		QKClip: w.QKClip, RelClip: w.RelativeClip,
	}, head, typ, final)
	if g.graph == nil {
		g.close()
		return nil
	}
	for i := range w.Layers {
		layer, ok := g.layer(cfg, w, i, canBorrow)
		if !ok || !g.graph.SetLayer(i, layer) {
			g.close()
			return nil
		}
	}
	return g
}

func inklingResidentHead(w Weight) *metalbackend.Weight {
	if w.Metal == nil || w.Metal.typ != w.Type || w.Metal.rows != w.Rows || w.Metal.cols != w.Cols {
		return nil
	}
	switch w.Type {
	case GGMLTypeQ4_K:
		return w.Metal.q4
	case GGMLTypeQ5_K:
		return w.Metal.q5
	case GGMLTypeQ6_K:
		return w.Metal.q6
	case GGMLTypeQ8_0:
		return w.Metal.q8
	case GGMLTypeBF16:
		return w.Metal.bf16
	}
	return nil
}

// The matrix's expected shape comes from its role in the graph. Materialized
// F32 tensors may omit Rows and Cols, unlike packed or mmap-backed tensors.
func (g *inklingResidentGraph) matrix(w Weight, existing *metalbackend.Weight, rows, cols int, canBorrow func([]byte) bool, scalar bool) (*metalbackend.Weight, uint32) {
	if rows <= 0 || cols <= 0 || rows > math.MaxInt/4/cols ||
		w.Rows != 0 && w.Rows != rows || w.Cols != 0 && w.Cols != cols || w.LittleBit != nil {
		return nil, 0
	}
	if existing != nil && w.F32 == nil && !scalar {
		return existing, uint32(w.Type)
	}
	count := rows * cols
	var handle *metalbackend.Weight
	typ := w.Type
	borrow := len(w.Raw) > 0 && canBorrow(w.Raw)
	if w.F32 != nil || typ == GGMLTypeF32 || typ == GGMLTypeF16 || typ == GGMLTypeBF16 && (scalar || !borrow || cols%16 != 0) {
		f32 := inklingResidentScalar(w, rows, cols)
		if len(f32) != count {
			return nil, 0
		}
		bytes := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(f32))), count*4)
		borrow = canBorrow(bytes)
		if borrow || count <= inklingResidentMaxWeightCopy/4 {
			handle = metalbackend.PrepareInklingF32(f32, rows, cols, borrow)
		}
		typ = GGMLTypeF32
	} else if !scalar && (borrow || len(w.Raw) <= inklingResidentMaxWeightCopy) {
		switch typ {
		case GGMLTypeQ4_K:
			handle = metalbackend.PrepareQ4K(w.Raw, rows, cols, borrow)
		case GGMLTypeQ5_K:
			handle = metalbackend.PrepareQ5K(w.Raw, rows, cols, borrow)
		case GGMLTypeQ6_K:
			handle = metalbackend.PrepareQ6K(w.Raw, rows, cols, borrow)
		case GGMLTypeQ8_0:
			handle = metalbackend.PrepareQ8_0(w.Raw, rows, cols, borrow)
		case GGMLTypeBF16:
			handle = metalbackend.PrepareBorrowedBF16Head(w.Raw, rows, cols)
		}
	}
	if handle != nil {
		g.owned = append(g.owned, handle)
	}
	return handle, uint32(typ)
}

func inklingResidentScalar(w Weight, rows, cols int) []float32 {
	if w.F32 != nil {
		return w.F32
	}
	count := rows * cols
	width := scalarBytesPerElement(w.Type)
	if width == 0 || count > len(w.Raw)/width {
		return nil
	}
	ptr := unsafe.Pointer(unsafe.SliceData(w.Raw))
	if w.Type == GGMLTypeF32 && uintptr(ptr)%unsafe.Alignof(float32(0)) == 0 {
		// Darwin's supported CPUs, like GGUF, store F32 in little-endian order.
		return unsafe.Slice((*float32)(ptr), count)
	}
	if count > inklingResidentMaxWeightCopy/4 {
		return nil
	}
	f32 := make([]float32, count)
	for row := range rows {
		dst := f32[row*cols : (row+1)*cols]
		w.RowInto(row, cols, &dst)
	}
	return f32
}

func (g *inklingResidentGraph) layer(cfg Config, w *inklingWeights, i int, canBorrow func([]byte) bool) (metalbackend.InklingGraphLayer, bool) {
	l := &w.Layers[i]
	var dst metalbackend.InklingGraphLayer
	dim, heads, kv := cfg.Dim, cfg.NHeads, cfg.KVDim
	q, rel, taps := heads*cfg.HeadDim, heads*w.RelativeWidth, w.ConvWidth
	dst.Local, dst.Extent = l.SWA, w.RelativeExtent
	if l.SWA {
		dst.Extent = w.SlidingWindow
	}
	for j := range dst.Offsets {
		dst.Offsets[j] = math.MaxUint32
	}
	qn, kn, vn := l.QNorm, l.KNorm, l.VNorm
	if l.SWA {
		qn, kn, vn = l.AttnNorm, nil, nil
	}
	attentionQuerySize := 3 * dim
	if l.SWA {
		attentionQuerySize = dim
	}
	loop := i >= w.LoopStart && i < w.LoopEnd
	vectors := [14][]float32{
		l.QClip, l.RelClip, l.RelBias, l.KConv, l.VConv, l.PostConv, l.FFNConv,
		qn, kn, vn, l.AttnResQuery, l.FFNNorm, l.FFNResQuery, l.LoopQueries,
	}
	sizes := [14]int{q, rel, w.RelativeWidth * dst.Extent, kv * taps, kv * taps, dim * taps, dim * taps,
		dim, dim, dim, attentionQuerySize, dim, dim, 4 * dim}
	for j, v := range vectors {
		if l.SWA && (j == 8 || j == 9) {
			dst.Offsets[j] = dst.Offsets[7]
			continue
		}
		if len(v) == 0 && (j == 10 && i == 0 || j == 13 && !loop) {
			continue
		}
		if sizes[j] <= 0 || len(v) != sizes[j] || uint64(len(dst.Vectors))+uint64(len(v)) >= math.MaxUint32 {
			return dst, false
		}
		dst.Offsets[j] = uint32(len(dst.Vectors))
		dst.Vectors = append(dst.Vectors, v...)
	}

	matrices := [9]Weight{l.WQ, l.WK, l.WV, l.Rel, l.SinkProj, l.Gate, l.WO, l.KConvProj, l.VConvProj}
	rows := [9]int{q, kv, kv, rel, heads, q, dim, taps * cfg.NKVHeads, taps * cfg.NKVHeads}
	for j, matrix := range matrices {
		if l.SWA && j >= 7 {
			break
		}
		var existing *metalbackend.Weight
		if a := l.MetalAttention; a != nil && j < len(a.weights) && a.rows[j] == rows[j] && a.types[j] == uint32(matrix.Type) {
			existing = a.weights[j]
		}
		cols := dim
		if j == 6 {
			cols = q
		}
		dst.Matrices[j], dst.MatrixTypes[j] = g.matrix(matrix, existing, rows[j], cols, canBorrow, false)
		if dst.Matrices[j] == nil {
			return dst, false
		}
	}
	if loop {
		for j, control := range l.Controls {
			rank := w.GateRank
			dst.Controls[3*j], _ = g.matrix(control.Down, nil, rank, 2*dim, canBorrow, true)
			dst.Controls[3*j+1], _ = g.matrix(control.Gain, nil, dim, rank, canBorrow, true)
			dst.Controls[3*j+2], _ = g.matrix(control.Forget, nil, dim, rank, canBorrow, true)
			if dst.Controls[3*j] == nil || dst.Controls[3*j+1] == nil || dst.Controls[3*j+2] == nil {
				return dst, false
			}
		}
	}
	ok := g.layerExperts(&dst, l, cfg, canBorrow)
	return dst, ok
}

func (g *inklingResidentGraph) layerExperts(dst *metalbackend.InklingGraphLayer, l *inklingLayer, cfg Config, canBorrow func([]byte) bool) bool {
	m := l.MoE
	experts := cfg.ExpertCount
	if m == nil || m.ExpertUsed != cfg.ExpertUsedCount || m.Gate.Experts != experts ||
		m.Gate.Input != cfg.Dim || m.Gate.Output != cfg.ExpertFeedForwardDim ||
		!m.RoutingSigmoid || !m.NormalizeTopK || m.GroupCount > 1 || m.OAIActivation ||
		m.SharedGateIn != nil || m.SharedGate != nil || m.SharedUp != nil || m.SharedDown != nil ||
		len(m.RouterBias) != 0 || len(m.Router.F32) != cfg.Dim*experts ||
		(len(m.RouterCorrectionBias) != 0 && len(m.RouterCorrectionBias) != experts) ||
		(len(m.GateUpScale) != 0 && len(m.GateUpScale) != experts) ||
		(len(m.DownScale) != 0 && len(m.DownScale) != experts) ||
		!finite32(m.Scale) || m.Scale <= 0 {
		return false
	}
	if l.MetalExperts != nil {
		dst.Experts = l.MetalExperts.bank
	} else {
		gate, down := m.Gate.Weight.Raw, m.Down.Weight.Raw
		borrow := len(gate) > 0 && len(down) > 0 && canBorrow(gate) && canBorrow(down)
		if !borrow && (len(gate) > inklingResidentMaxWeightCopy || len(down) > inklingResidentMaxWeightCopy) {
			return false
		}
		bound := makeInklingMetalExperts(m, borrow)
		if bound == nil {
			return false
		}
		dst.Experts = bound.bank
		g.experts = append(g.experts, dst.Experts)
	}
	dst.Router, dst.Correction = m.Router.F32, m.RouterCorrectionBias
	dst.GateScale, dst.DownScale, dst.Scale = m.GateUpScale, m.DownScale, m.Scale
	return dst.Experts != nil
}
