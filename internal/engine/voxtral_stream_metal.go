//go:build darwin && cgo && metal

package engine

import (
	"context"
	"fmt"
	"math"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

type voxtralMetalDecoder struct {
	decoder                                *metalbackend.Decoder
	owned                                  []*metalbackend.Weight
	refs                                   []*metalbackend.Weight
	physical, capacity, window             int
	layers, kvWidth                        int
	borrowedWeightBytes, copiedWeightBytes int64
	interleaved                            bool
	inv, sin, cos                          []float32
}

func newVoxtralFastDecoder(cfg VoxtralRealtimeConfig, w VoxtralRealtimeWeights, state *VoxtralRealtimeDecoderState, mapping ...[]byte) voxtralFastDecoder {
	dc := cfg.Decoder
	if !MetalAvailable() || dc.HeadDim != 128 || dc.SlidingWindow <= 1 || dc.SlidingWindow > 8192 {
		return nil
	}
	s := &voxtralMetalDecoder{
		capacity: min(256, dc.SlidingWindow+256), window: dc.SlidingWindow,
		layers: len(w.Decoder.Layers), kvWidth: dc.NKVHeads * dc.HeadDim,
		interleaved: cfg.RopeInterleaved, inv: standardRopeInvFreqSlice(128, dc.RopeTheta),
	}
	s.decoder = metalbackend.NewDecoder(dc.HiddenSize, dc.IntermediateSize, dc.NHeads, dc.NKVHeads, len(w.Decoder.Layers), s.capacity, dc.Epsilon, float32(1/math.Sqrt(128)), w.Decoder.OutputNorm)
	if s.decoder == nil {
		return nil
	}
	fail := func() voxtralFastDecoder { s.Close(); return nil }
	bind := func(m Weight) (*metalbackend.Weight, uint32) {
		var p *metalbackend.Weight
		var q uint32
		switch m.Type {
		case GGMLTypeQ4_K:
			q = 4
			if m.Metal != nil {
				p = m.Metal.q4
			}
		case GGMLTypeQ6_K:
			q = 6
			if m.Metal != nil {
				p = m.Metal.q6
			}
		case GGMLTypeQ8_0:
			q = 8
			if m.Metal != nil {
				p = m.Metal.q8
			}
		default:
			return nil, 0
		}
		if p == nil {
			borrow := len(mapping) > 0 && weightBytesInMapping(m.Raw, mapping[0])
			switch q {
			case 4:
				p = metalbackend.PrepareQ4K(m.Raw, m.Rows, m.Cols, borrow)
			case 6:
				p = metalbackend.PrepareQ6K(m.Raw, m.Rows, m.Cols, borrow)
			case 8:
				p = metalbackend.PrepareQ8_0(m.Raw, m.Rows, m.Cols, borrow)
			}
			if p != nil {
				s.owned = append(s.owned, p)
				rowBytes, _ := m.Type.DataSize(m.Cols)
				bytes := int64(m.Rows) * int64(rowBytes)
				if borrow {
					s.borrowedWeightBytes += bytes
				} else {
					s.copiedWeightBytes += bytes
				}
			}
		}
		s.refs = append(s.refs, p)
		return p, q
	}
	for i, l := range w.Decoder.Layers {
		matrices := [7]Weight{l.Q, l.K, l.V, l.O, l.FFNGate, l.FFNUp, l.FFNDown}
		var refs [7]*metalbackend.Weight
		var quant [7]uint32
		for j, m := range matrices {
			refs[j], quant[j] = bind(m)
			if refs[j] == nil {
				return fail()
			}
		}
		// Ada is constant. Fold its gate into FFN RMSNorm weights for the fused kernel.
		ffn := make([]float32, len(l.FFNNorm))
		for j, v := range l.FFNNorm {
			ffn[j] = v * (1 + state.AdaScale[i][j])
		}
		if !s.decoder.BindLayer(i, refs, quant, l.AttnNorm, ffn, nil, nil, dc.SlidingWindow-1) {
			return fail()
		}
	}
	output, q := bind(w.Decoder.TokenEmbd)
	if output == nil || !s.decoder.BindOutput(output, q) {
		return fail()
	}
	return s
}

func (s *voxtralMetalDecoder) Step(input []float32, pos int, generate bool) (int, error) {
	return s.step(input, pos, generate, nil, nil)
}

func (s *voxtralMetalDecoder) prefillPrefix(ctx context.Context, input []float32, batch int) (bool, error) {
	if s.physical != 0 || batch < 2 || batch > s.capacity {
		return false, nil
	}
	const pairs = 64
	sin := make([]float32, batch*pairs)
	cos := make([]float32, batch*pairs)
	temperature := make([]float32, batch)
	for pos := range batch {
		prepareRopeScratch(pos, 128, 128, s.inv, 1, &s.sin, &s.cos)
		copy(sin[pos*pairs:], s.sin)
		copy(cos[pos*pairs:], s.cos)
		temperature[pos] = 1
	}
	ok, err := s.decoder.PrefillPrivatePrefix(ctx, input, sin, cos, temperature, batch, s.interleaved)
	if ok {
		s.physical = batch
	}
	return ok, err
}

func (s *voxtralMetalDecoder) snapshotPrefix() *voxtralDecoderPrefix {
	// Keep the optional decoder copy below 16 MiB even for unusual checkpoints.
	const maxFloats = (16 << 20) / 4
	n := s.physical
	if n <= 0 || s.layers <= 0 || s.kvWidth <= 0 || s.kvWidth > maxFloats/2/n/s.layers {
		return nil
	}
	p := &voxtralDecoderPrefix{
		steps: n, width: s.kvWidth,
		k: audioMatrixRows(s.layers, n*s.kvWidth),
		v: audioMatrixRows(s.layers, n*s.kvWidth),
	}
	for l := range s.layers {
		for pos := range n {
			offset := pos * s.kvWidth
			if !s.decoder.Cache(l, pos, p.k[l][offset:], p.v[l][offset:], false) {
				return nil
			}
		}
	}
	return p
}

func (s *voxtralMetalDecoder) restorePrefix(p *voxtralDecoderPrefix) bool {
	if s.physical != 0 || p.steps <= 0 || p.steps > s.capacity || p.width != s.kvWidth || len(p.k) != s.layers || len(p.v) != s.layers {
		return false
	}
	for layer := range s.layers {
		if !s.decoder.CacheAppend(layer, 0, p.steps, p.k[layer], p.v[layer]) {
			// Leave physical at zero so ordinary prefill overwrites every layer.
			return false
		}
	}
	s.physical = p.steps
	return true
}

func (s *voxtralMetalDecoder) step(input []float32, pos int, generate bool, residual, normed []float32) (int, error) {
	if s.physical == s.capacity && s.capacity < s.window+256 {
		capacity := min(2*s.capacity, s.window+256)
		// Include compaction headroom on the last doubling, avoiding a second
		// full-history copy immediately after reaching the attention window.
		if capacity >= s.window {
			capacity = s.window + 256
		}
		if !s.decoder.GrowCache(s.physical, capacity) {
			return 0, fmt.Errorf("cannot grow Voxtral GPU cache")
		}
		s.capacity = capacity
	}
	if s.physical == s.capacity {
		drop := s.physical - s.window + 1
		if !s.decoder.ShiftCache(s.physical, drop) {
			return 0, fmt.Errorf("cannot compact Voxtral GPU cache")
		}
		s.physical -= drop
	}
	_, pairs := prepareRopeScratch(pos, 128, 128, s.inv, 1, &s.sin, &s.cos)
	var token uint32
	var next *uint32
	if generate {
		next = &token
	}
	if !s.decoder.Step(input, s.sin, s.cos, pairs, s.physical, s.interleaved, 1, residual, normed, nil, nil, 1, next) {
		return 0, fmt.Errorf("Voxtral GPU decoder failed")
	}
	s.physical++
	return int(token), nil
}
func (s *voxtralMetalDecoder) Close() {
	if s == nil {
		return
	}
	s.decoder.Close()
	for _, w := range s.owned {
		metalbackend.Release(w)
	}
	s.owned = nil
	s.refs = nil
}
