//go:build darwin && cgo && metal

package engine

import (
	"context"
	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
	"math"
	"os"
	"runtime"
	"unsafe"
)

var metalDenseDecodeEnabled = os.Getenv("GOPHERLLM_METAL_DENSE_DECODE") != "0"

type metalDenseState struct {
	pin                                         runtime.Pinner
	sharedK, sharedV                            []unsafe.Pointer
	output                                      *metalbackend.Weight
	decoder                                     *metalbackend.Decoder
	owner                                       *LayerWeights
	cache                                       *KVCache
	format                                      kvFormat
	maxLen                                      int
	dim, hidden, heads, kvheads, layers, window int
	eps, scale                                  float32
	refs, owned                                 []*metalbackend.Weight
	expertBanks                                 []*metalbackend.InklingExperts
	borrowedWeightBytes, copiedWeightBytes      int64
	littleBit                                   bool
}

func (s *metalDenseState) close() {
	if s == nil {
		return
	}
	s.decoder.Close()
	s.decoder = nil
	s.pin.Unpin()
	s.sharedK = nil
	s.sharedV = nil
	for _, w := range s.owned {
		metalbackend.Release(w)
	}
	for _, bank := range s.expertBanks {
		metalbackend.ReleaseInklingExperts(bank)
	}
	s.expertBanks = nil
	s.owned = nil
	s.refs = nil
	s.output = nil
	runtime.SetFinalizer(s, nil)
}

func metalDenseEligible(c Config, w ModelWeights, k *KVCache) bool {
	// k.MaxLen must not exceed metalbackend.NewDecoder's own buffer-sizing
	// ceiling (its partial-attention and per-layer K/V buffers are allocated
	// once, sized proportional to maxlen, up to that limit) -- keeping this
	// check here (rather than only inside newMetalDenseState) avoids retrying
	// a doomed, non-trivial device allocation on every single decoded token
	// once a too-long context is configured.
	if k == nil || k.MaxLen > metalDenseMaxKVLen || k.MaxLen <= 0 || k.PerPosKDim != c.NKVHeads*128 || k.PerPosVDim != c.NKVHeads*128 ||
		!metalDenseModelEligible(c, w) {
		return false
	}
	format := k.kvFormat()
	switch format {
	case kvF32:
		if len(k.K) != c.NLayers || len(k.V) != c.NLayers {
			return false
		}
	case kvF16:
		if metalDenseLittleBitModel(w) || !metalDenseF16KVEnabled() ||
			len(k.K16) != c.NLayers || len(k.V16) != c.NLayers {
			return false
		}
	default:
		return false
	}
	for i := range w.Layers {
		if format == kvF16 {
			if len(k.K16[i])/k.MaxLen < k.PerPosKDim || len(k.V16[i])/k.MaxLen < k.PerPosVDim ||
				!metalKVShareable(k.K16[i]) || !metalKVShareable(k.V16[i]) {
				return false
			}
		} else if len(k.K[i])/k.MaxLen < k.PerPosKDim || len(k.V[i])/k.MaxLen < k.PerPosVDim {
			return false
		}
	}
	return true
}

func metalDenseF16KVEnabled() bool {
	return os.Getenv("GOPHERLLM_METAL_DENSE_F16_KV") != "0" && os.Getenv("GOPHERLLM_METAL_DENSE_SHARED_KV") != "0"
}

func metalDenseModelEligible(c Config, w ModelWeights) bool {
	muse, mini := c.Arch == museArch, c.Arch == miniCPM5Arch
	if (muse || mini) && (w.Output.Metal == nil || c.HiddenDim < max(c.NHeads*128, c.Dim)) {
		return false
	}
	if muse && (c.SlidingWindow < 2 || len(c.SWAPattern) != c.NLayers || c.RopeThetaSWA <= 0) {
		return false
	}
	if !metalDenseDecodeEnabled ||
		(c.Arch != "mistral" && c.Arch != "mistral3" && c.Arch != "ministral" && c.Arch != "qwen3" && c.Arch != "llama" && !muse && !mini) ||
		c.HeadDim != 128 || c.ValueDim != 128 || c.RopeDimensionCount != 128 || (!muse && c.RopeThetaSWA != 0) ||
		c.UseLayerNorm || c.ParallelResidual || c.UseGELU || c.UsesMLA || c.AttnLogitSoftcap != 0 ||
		c.ResidualScale != 1 || c.usesAbsolutePositionEmbd() || c.usesALiBi() ||
		c.NLayers <= 0 || len(w.Layers) != c.NLayers || len(w.OutputNorm) != c.Dim || !metalDenseZero(w.OutputNormBias) ||
		c.NHeads <= 0 || c.NKVHeads <= 0 || c.NHeads%c.NKVHeads != 0 || max(1, c.KVMul) != c.NHeads/c.NKVHeads || len(c.LayerHeads)+len(c.LayerKVHeads)+len(c.LayerFFNDim) != 0 {
		return false
	}
	littleBit := metalDenseLittleBitModel(w)
	if littleBit && os.Getenv("GOPHERLLM_METAL_LITTLEBIT_RESIDENT") == "0" {
		return false
	}
	for i := range w.Layers {
		l := &w.Layers[i]
		if (l.attnGate != nil) != (muse || mini) || (l.MoE != nil) != (mini && i >= c.LeadingDenseBlockCount) {
			return false
		}
		if muse {
			if len(l.PostAttnNorm) != c.Dim || len(l.PostFFNNorm) != c.Dim || len(l.AttnQNorm) != 128 || len(l.AttnKNorm) != 128 {
				return false
			}
		} else if len(l.PostAttnNorm)+len(l.PostFFNNorm) != 0 {
			return false
		}
		if l.MoE != nil && !miniCPM5MetalExperts(c, l.MoE) {
			return false
		}
		if l.HasQKV || l.HasGateUp || l.MLA != nil ||
			len(l.AttnNorm) != c.Dim || len(l.FFNNorm) != c.Dim ||
			!metalDenseZero(l.AttnNormBias, l.FFNNormBias, l.BQ, l.BK, l.BV, l.BO, l.FFNUpBias, l.FFNDownBias) || len(l.AttnSinks) != 0 ||
			(len(l.AttnQNorm) != 0 && len(l.AttnQNorm) != 128) || (len(l.AttnKNorm) != 0 && len(l.AttnKNorm) != 128) {
			return false
		}
		if littleBit {
			if _, ok := metalDenseLittleBitLayer(l); !ok {
				return false
			}
		} else if (l.MoE == nil && l.W1.Metal == nil) || l.WQ.LittleBit != nil || l.WK.LittleBit != nil || l.WV.LittleBit != nil || l.WO.LittleBit != nil ||
			l.W1.LittleBit != nil || l.W2.LittleBit != nil || l.W3.LittleBit != nil {
			return false
		}
	}
	return true
}

func (r *Runner) metalKVAutoEligible() bool {
	c, w := r.config, r.standard
	ministral3 := c.Dim == 3072 && c.NLayers == 26
	ministral14 := c.Dim == 5120 && c.HiddenDim == 16384 && c.NLayers == 40
	if runtime.GOARCH != "arm64" || r.kind != loadedStandard || r.outOfCore || len(r.metalMapping) == 0 ||
		(c.Arch != "ministral" && c.Arch != "mistral3") || (!ministral3 && !ministral14) || c.NHeads != 32 || c.NKVHeads != 8 ||
		c.SlidingWindow != 0 || c.MaxSeqLen < metalF16AutoMinKVLen || !metalDenseF16KVEnabled() ||
		os.Getenv("GOPHERLLM_METAL_DENSE_PREFILL") == "0" || os.Getenv("GOPHERLLM_METAL_WHOLE_PREFILL") == "0" ||
		!metalBatchAttentionEnabled || !metalFusedFFNEnabled || metalDenseLittleBitModel(w) || !metalDenseModelEligible(c, w) {
		return false
	}
	if output, _ := metalDenseOutputWeight(c, w.Output); output == nil {
		return false
	}
	for i := range w.Layers {
		if _, ok := metalDenseLayerProjections(c, &w.Layers[i]); !ok {
			return false
		}
	}
	return true
}

func metalDenseLittleBitModel(w ModelWeights) bool {
	return len(w.Layers) != 0 && w.Layers[0].W1.LittleBit != nil
}

func metalDenseLittleBitLayer(l *LayerWeights) ([7]*metalbackend.LittleBitWeight, bool) {
	var handles [7]*metalbackend.LittleBitWeight
	for i, w := range [7]Weight{l.WQ, l.WK, l.WV, l.WO, l.W1, l.W3, l.W2} {
		handles[i] = metalLittleBitProjection(w)
		if handles[i] == nil {
			return handles, false
		}
	}
	return handles, true
}

func newMetalDenseState(c Config, w ModelWeights, k *KVCache, mapping []byte, shards ...[]byte) *metalDenseState {
	scale := c.AttentionScale
	if scale == 0 {
		scale = float32(1 / math.Sqrt(128))
	}
	s := &metalDenseState{sharedK: make([]unsafe.Pointer, c.NLayers), sharedV: make([]unsafe.Pointer, c.NLayers), owner: &w.Layers[0], cache: k, format: k.kvFormat(), maxLen: k.MaxLen, dim: c.Dim, hidden: c.HiddenDim, heads: c.NHeads, kvheads: c.NKVHeads, layers: c.NLayers, window: c.SlidingWindow, eps: c.RMSNormEps, scale: c.AttentionScale}
	s.littleBit = metalDenseLittleBitModel(w)
	if s.format == kvF16 {
		s.decoder = metalbackend.NewDecoderF16KV(c.Dim, c.HiddenDim, c.NHeads, c.NKVHeads, c.NLayers, k.MaxLen, c.RMSNormEps, scale, w.OutputNorm)
	} else {
		s.decoder = metalbackend.NewDecoder(c.Dim, c.HiddenDim, c.NHeads, c.NKVHeads, c.NLayers, k.MaxLen, c.RMSNormEps, scale, w.OutputNorm)
	}
	if s.decoder == nil {
		return nil
	}
	fail := func() *metalDenseState { s.close(); return nil }
	shareF32 := os.Getenv("GOPHERLLM_METAL_DENSE_SHARED_KV") != "0"
	for i := range w.Layers {
		// Bind shared K/V before layer setup so Metal can skip allocating
		// staging buffers. An unshareable F32 layer still gets staging.
		if s.format == kvF16 {
			keys, values := k.K16[i], k.V16[i]
			s.pin.Pin(&keys[0])
			s.pin.Pin(&values[0])
			if !s.decoder.BindCacheF16(i, keys, values) {
				return fail()
			}
			s.sharedK[i], s.sharedV[i] = unsafe.Pointer(&keys[0]), unsafe.Pointer(&values[0])
		} else if shareF32 && metalKVShareable(k.K[i]) && metalKVShareable(k.V[i]) {
			keys, values := k.K[i], k.V[i]
			s.pin.Pin(&keys[0])
			s.pin.Pin(&values[0])
			if s.decoder.BindCache(i, keys, values) {
				s.sharedK[i], s.sharedV[i] = unsafe.Pointer(&keys[0]), unsafe.Pointer(&values[0])
			}
		}
		l := &w.Layers[i]
		// Per-layer windows can differ on models with interleaved SWA.
		window := 0
		if c.layerUsesSWA(i) {
			window = c.windowLookback()
		}
		if s.littleBit {
			handles, ok := metalDenseLittleBitLayer(l)
			if !ok || !s.decoder.BindLittleBitLayer(i, handles, l.AttnNorm, l.FFNNorm, l.AttnQNorm, l.AttnKNorm, window) {
				return fail()
			}
		} else if !s.bindQuantizedLayer(c, l, i, window, mapping, shards) {
			return fail()
		}
	}
	runtime.SetFinalizer(s, (*metalDenseState).close)
	return s
}

func metalDenseLayerProjections(c Config, l *LayerWeights) ([7]Weight, bool) {
	matrices := [7]Weight{l.WQ, l.WK, l.WV, l.WO, l.W1, l.W3, l.W2}
	hidden := c.HiddenDim
	if l.MoE != nil {
		if c.Arch != miniCPM5Arch || !miniCPM5MetalExperts(c, l.MoE) {
			return matrices, false
		}
		matrices[4], matrices[5], matrices[6] = *l.MoE.SharedGate, *l.MoE.SharedUp, *l.MoE.SharedDown
		hidden = c.ExpertFeedForwardDim
	}
	rows := [7]int{c.NHeads * 128, c.NKVHeads * 128, c.NKVHeads * 128, c.Dim, hidden, hidden, c.Dim}
	cols := [7]int{c.Dim, c.Dim, c.Dim, c.NHeads * 128, c.Dim, c.Dim, hidden}
	for j, m := range matrices {
		if m.Rows != rows[j] || m.Cols != cols[j] || m.F32 != nil || m.Cols%256 != 0 {
			return matrices, false
		}
		switch m.Type {
		case GGMLTypeQ4_K, GGMLTypeQ6_K, GGMLTypeQ8_0, GGMLTypeQ4_1:
		default:
			return matrices, false
		}
	}
	return matrices, true
}

func miniCPM5MetalExperts(c Config, m *SparseMoEWeights) bool {
	// Keep CPU telemetry/paging and unusual router or tensor layouts on
	// the ordinary path. The resident kernels consume separate packed banks.
	fullBank := func(w ExpertWeight, input, output int) bool {
		return w.Input == input && w.Output == output && w.Experts == c.ExpertCount &&
			w.StorageOutput == 0 && w.RowOffset == 0
	}
	return m.activity == nil && !m.OAIActivation && m.SituGateCap == 0 && m.SituUpCap == 0 && m.SharedAlways && m.SharedGateIn == nil && m.SharedGate != nil && m.SharedUp != nil && m.SharedDown != nil &&
		m.NormalizeTopK && m.RoutingSigmoid && m.GroupCount == 1 && m.GroupUsed == 1 && m.ExpertUsed > 0 && m.ExpertUsed <= 32 &&
		len(m.Router.F32) == c.Dim*c.ExpertCount && len(m.RouterCorrectionBias) == c.ExpertCount && len(m.RouterBias) == 0 &&
		len(m.GateBias.Values)+len(m.UpBias.Values)+len(m.DownBias.Values)+len(m.GateUpScale)+len(m.DownScale) == 0 &&
		fullBank(m.Gate, c.Dim, c.ExpertFeedForwardDim) && fullBank(m.Up, c.Dim, c.ExpertFeedForwardDim) &&
		fullBank(m.Down, c.ExpertFeedForwardDim, c.Dim) && m.Gate.Weight.Type == GGMLTypeQ4_K && m.Up.Weight.Type == GGMLTypeQ4_K &&
		(m.Down.Weight.Type == GGMLTypeQ4_K || m.Down.Weight.Type == GGMLTypeQ6_K)
}

func (s *metalDenseState) projection(m Weight, mapping []byte, shards [][]byte) (*metalbackend.Weight, uint32) {
	var quant uint32
	var p *metalbackend.Weight
	switch m.Type {
	case GGMLTypeQ4_1:
		quant = metalbackend.DecodeQ4_1
		if m.Metal != nil {
			p = m.Metal.packed
		}
	case GGMLTypeQ4_K:
		quant = 4
		if m.Metal != nil {
			p = m.Metal.q4
		}
	case GGMLTypeQ6_K:
		quant = 6
		if m.Metal != nil {
			p = m.Metal.q6
		}
	case GGMLTypeQ8_0:
		quant = 8
		if m.Metal != nil {
			p = m.Metal.q8
		}
	}
	if p == nil {
		borrow := weightBytesInMetalMappings(m.Raw, mapping, shards)
		switch quant {
		case metalbackend.DecodeQ4_1:
			p = metalbackend.PrepareQ4_1(m.Raw, m.Rows, m.Cols, borrow)
		case 4:
			p = metalbackend.PrepareQ4K(m.Raw, m.Rows, m.Cols, borrow)
		case 6:
			p = metalbackend.PrepareQ6K(m.Raw, m.Rows, m.Cols, borrow)
		case 8:
			p = metalbackend.PrepareQ8_0(m.Raw, m.Rows, m.Cols, borrow)
		}
		if p == nil {
			return nil, 0
		}
		s.owned = append(s.owned, p)
		rowBytes, _ := m.Type.DataSize(m.Cols)
		weightBytes := int64(m.Rows) * int64(rowBytes)
		if borrow {
			s.borrowedWeightBytes += weightBytes
		} else {
			s.copiedWeightBytes += weightBytes
		}
	}

	s.refs = append(s.refs, p)
	return p, quant
}

func (s *metalDenseState) bindQuantizedLayer(c Config, l *LayerWeights, i, window int, mapping []byte, shards [][]byte) bool {
	matrices, ok := metalDenseLayerProjections(c, l)
	if !ok {
		return false
	}
	var refs [7]*metalbackend.Weight
	var quant [7]uint32
	for j, m := range matrices {
		refs[j], quant[j] = s.projection(m, mapping, shards)
		if refs[j] == nil {
			return false
		}
	}
	if !s.decoder.BindLayer(i, refs, quant, l.AttnNorm, l.FFNNorm, l.AttnQNorm, l.AttnKNorm, window) {
		return false
	}
	if l.attnGate != nil {
		m := *l.attnGate
		if m.Rows != c.NHeads*128 || m.Cols != c.Dim || m.F32 != nil || (m.Type != GGMLTypeQ4_K && m.Type != GGMLTypeQ6_K) {
			return false
		}
		gate, kind := s.projection(m, mapping, shards)
		if !s.decoder.BindAttentionGate(i, gate, kind, !c.layerUsesRoPE(i), l.PostAttnNorm, l.PostFFNNorm) {
			return false
		}
	}
	if m := l.MoE; m != nil {
		g, u, d := m.Gate.Weight, m.Up.Weight, m.Down.Weight
		// Avoid duplicating entire expert banks when mmap borrowing isn't safe.
		for _, raw := range [][]byte{g.Raw, u.Raw, d.Raw} {
			if !weightBytesInMetalMappings(raw, mapping, shards) {
				return false
			}
		}
		bank := metalbackend.PrepareQwen4Experts(g.Raw, u.Raw, d.Raw, uint32(g.Type), uint32(d.Type), c.Dim, c.ExpertFeedForwardDim, c.ExpertCount, true)
		if bank == nil {
			return false
		}
		s.expertBanks = append(s.expertBanks, bank)
		s.borrowedWeightBytes += int64(len(g.Raw) + len(u.Raw) + len(d.Raw))
		if !s.decoder.BindRoutedExperts(i, bank, m.Router.F32, m.RouterCorrectionBias, m.ExpertUsed, m.Scale, moeWeightFloor) {
			return false
		}
	}
	return true
}

func tryMetalDenseDecode(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, token uint32, pos int) bool {
	return tryMetalDenseDecodeOutput(c, w, k, b, token, pos, nil)
}

func tryMetalDenseDecodeOutput(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, token uint32, pos int, logits *[]float32) bool {
	return tryMetalDenseStep(c, w, k, b, token, pos, logits, nil, 1, nil)
}

func tryMetalDenseGreedy(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, token uint32, pos int, recent []uint32, penalty float32) (uint32, bool) {
	if len(w.OutputBias) > 0 || !finite32(c.LogitScale) || c.LogitScale <= 0 || !finite32(c.FinalLogitSoftcap) || c.FinalLogitSoftcap < 0 || (penalty != 1 && c.FinalLogitSoftcap > 0) || !finite32(penalty) || penalty <= 0 || len(recent) > 64 {
		return 0, false
	}
	var next uint32
	ok := tryMetalDenseStep(c, w, k, b, token, pos, nil, recent, penalty, &next)
	return next, ok
}

// tryMetalDenseVerify keeps hidden states on-device between the transformer
// and vocabulary projection. False leaves all Go KV rows unchanged.
func tryMetalDenseVerify(ctx context.Context, c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, tokens []uint32, start int, recent [][]uint32, penalty float32, predictions *[]uint32) ([][]float32, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	n := len(tokens)
	if n < 2 || n > 8 || len(recent) != n || predictions == nil || k == nil || b == nil || start < 0 || start > k.MaxLen-n || metalDenseLittleBitModel(w) || w.Output.Type == GGMLTypeBF16 ||
		os.Getenv("GOPHERLLM_NO_GREEDY_ARGMAX") == "1" ||
		os.Getenv("GOPHERLLM_METAL_WHOLE_PREFILL") == "0" || os.Getenv("GOPHERLLM_METAL_DENSE_PREFILL") == "0" ||
		!metalBatchAttentionEnabled || !metalFusedFFNEnabled || len(b.RopeInvFreq) < 64 ||
		len(w.OutputBias) > 0 || !finite32(c.LogitScale) || c.LogitScale <= 0 || !finite32(c.FinalLogitSoftcap) || c.FinalLogitSoftcap < 0 ||
		(penalty != 1 && c.FinalLogitSoftcap > 0) || !finite32(penalty) || penalty <= 0 {
		return nil, false, nil
	}
	for _, history := range recent {
		if len(history) > 64 {
			return nil, false, nil
		}
	}
	s := metalDenseFor(c, w, k, b)
	if s == nil || !s.bindOutput(c, w) {
		return nil, false, nil
	}
	prepareDenseBatchInputs(c, w, b, tokens, start)
	ensureLenNoClear(predictions, n)
	work := &b.batch
	var ok bool
	var err error
	if s.format == kvF16 {
		ok, err = s.decoder.VerifyBatchF16(ctx, work.XFlat, work.RopeSinFlat, work.RopeCosFlat, work.RopeTemperature, start, n, ropeInterleaved(c.Arch), metalBatchAttentionTiled, k.K16, k.V16, work.XFlat, work.XNFlat, recent, penalty, *predictions)
	} else {
		ok, err = s.decoder.VerifyBatch(ctx, work.XFlat, work.RopeSinFlat, work.RopeCosFlat, work.RopeTemperature, start, n, ropeInterleaved(c.Arch), metalBatchAttentionTiled, k.K, k.V, work.XFlat, work.XNFlat, recent, penalty, *predictions)
	}
	runtime.KeepAlive(s)
	if !ok || err != nil {
		return nil, false, err
	}
	ensureLenNoClear(&b.XN, c.Dim)
	copy(b.XN, work.XN[n-1])
	return work.XN, true, nil
}

func metalDenseOutputWeight(c Config, w Weight) (*metalbackend.Weight, uint32) {
	if w.LittleBit != nil || w.F32 != nil || w.Metal == nil || w.Cols != c.Dim || w.Rows != c.VocabSize {
		return nil, 0
	}
	switch w.Type {
	case GGMLTypeQ4_1:
		return w.Metal.packed, metalbackend.DecodeQ4_1
	case GGMLTypeQ4_K:
		return w.Metal.q4, 4
	case GGMLTypeQ6_K:
		return w.Metal.q6, 6
	case GGMLTypeQ8_0:
		return w.Metal.q8, 8
	case GGMLTypeBF16:
		return w.Metal.bf16, 16
	}
	return nil, 0
}

func (s *metalDenseState) bindOutput(c Config, w ModelWeights) bool {
	output, quant := metalDenseOutputWeight(c, w.Output)
	if output == nil {
		return false
	}
	if s.output != output {
		if !s.decoder.BindOutput(output, quant) {
			return false
		}
		s.output = output
	}
	return true
}

func tryMetalDenseStep(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, token uint32, pos int, logits *[]float32, recent []uint32, penalty float32, next *uint32) bool {
	s := metalDenseFor(c, w, k, b)
	if s == nil || pos < 0 || pos >= k.MaxLen {
		return false
	}

	if logits != nil || next != nil {
		if !s.bindOutput(c, w) {
			return false
		}
		if logits != nil {
			ensureLenNoClear(logits, c.VocabSize)
		}
	}
	var projected []float32
	if logits != nil {
		projected = *logits
	}
	freq, scale := b.RopeInvFreq, b.RopeMscale
	if c.Arch == museArch {
		freq, scale = b.RopeSWAInvFreq, b.RopeSWAMscale
	}
	_, pairs := prepareRopeScratch(pos, 128, c.RopeDimensionCount, freq, scale, &b.RopeSin, &b.RopeCos)
	if pairs != 64 {
		return false
	}
	w.TokenEmbd.RowInto(int(token), c.Dim, &b.X)
	if image, ok := b.ImageEmbeds[pos]; ok {
		copy(b.X, image)
	} else if c.EmbeddingScale != 1 {
		ScaleF32(b.X, c.EmbeddingScale)
	}
	if c.Arch == museArch {
		rmsNormInto(b.X, nil, c.RMSNormEps, &b.X)
	}
	ensureLenNoClear(&b.XN, c.Dim)
	// CPU cache remains authoritative. Page-aligned pinned caches are shared
	// directly. External F32 allocations copy the prefix and read back the new
	// row. Both preserve cache edits, rewinds, restoration and CPU fallback.
	if s.format == kvF32 {
		for i := range w.Layers {
			if s.sharedK[i] == nil && !s.decoder.Cache(i, pos, k.K[i], k.V[i], true) {
				return false
			}
		}
	}
	if !s.decoder.Step(b.X, b.RopeSin, b.RopeCos, pairs, pos, ropeInterleaved(c.Arch), attentionTemperatureAt(c, pos), b.X, b.XN, projected, recent, penalty, next) {
		s.close()
		b.metalDense = nil
		return false
	}
	if s.format == kvF32 {
		for i := range w.Layers {
			if s.sharedK[i] == nil {
				s.decoder.Cache(i, pos, k.K[i][pos*k.PerPosKDim:], k.V[i][pos*k.PerPosVDim:], false)
			}
		}
	}
	runtime.KeepAlive(s)
	return true
}

// A one-off request can exceed the retained KV budget. Its pinned caches
// must not survive indirectly through the reusable activation workspace.
func releaseTransientMetalCache(buf *DecodeBuffer, cache, retained *KVCache) {
	if cache == retained {
		return
	}
	releaseNemoState(cache)
	if buf == nil || buf.metalDense == nil || buf.metalDense.cache != cache {
		return
	}
	buf.metalDense.close()
	buf.metalDense = nil
}

func metalDenseZero(vectors ...[]float32) bool {
	for _, v := range vectors {
		for _, x := range v {
			if x != 0 {
				return false
			}
		}
	}
	return true
}

// Metal's no-copy buffers require page-aligned starts and lengths. Retain
// enough capacity after the visible KV rows to round the buffer length up.
func makeKVF32(n int) []float32 { return makeMetalKV[float32](n) }
func makeKVF16(n int) []uint16  { return makeMetalKV[uint16](n) }

func makeMetalKV[T float32 | uint16](n int) []T {
	var elem T
	pageBytes := os.Getpagesize()
	elemBytes := int(unsafe.Sizeof(elem))
	page := pageBytes / elemBytes
	if n <= 0 || n > int(^uint(0)>>1)-2*page {
		return make([]T, n)
	}
	storage := make([]T, n+2*page)
	offset := int((uintptr(pageBytes)-uintptr(unsafe.Pointer(&storage[0]))%uintptr(pageBytes))%uintptr(pageBytes)) / elemBytes
	return storage[offset : offset+n]
}

func metalKVShareable[T float32 | uint16](v []T) bool {
	var elem T
	page := os.Getpagesize()
	n := page / int(unsafe.Sizeof(elem))
	return len(v) > 0 && uintptr(unsafe.Pointer(&v[0]))%uintptr(page) == 0 && (len(v)-1)/n < cap(v)/n
}

func matchingMetalKVSlices[T float32 | uint16](keys, values [][]T, sharedK, sharedV []unsafe.Pointer, required int) bool {
	if len(keys) != len(sharedK) || len(values) != len(sharedV) {
		return false
	}
	for i, key := range keys {
		value := values[i]
		if len(key) < required || len(value) < required ||
			(sharedK[i] != nil && unsafe.Pointer(unsafe.SliceData(key)) != sharedK[i]) ||
			(sharedV[i] != nil && unsafe.Pointer(unsafe.SliceData(value)) != sharedV[i]) {
			return false
		}
	}
	return true
}

func (s *metalDenseState) matchesCache(k *KVCache) bool {
	width := s.kvheads * 128
	if s.cache != k || s.format != k.kvFormat() || s.maxLen != k.MaxLen || width != k.PerPosKDim || width != k.PerPosVDim {
		return false
	}
	required := width * s.maxLen
	if s.format == kvF16 {
		return matchingMetalKVSlices(k.K16, k.V16, s.sharedK, s.sharedV, required)
	}
	return matchingMetalKVSlices(k.K, k.V, s.sharedK, s.sharedV, required)
}

// valid reports whether s is still the correct bound decoder for c/w/k: the
// same loaded model (owner is a pointer into that model's own layer slice),
// the same (unresized, unreplaced) KV cache, and every config field the
// decoder was actually built from. Once true, none of metalDenseEligible's
// checks can have started failing, since nothing they inspect changes
// without also changing one of these.
func (s *metalDenseState) valid(c Config, w ModelWeights, k *KVCache) bool {
	return len(w.Layers) != 0 && s.matchesCache(k) && s.owner == &w.Layers[0] && s.dim == c.Dim &&
		s.hidden == c.HiddenDim && s.heads == c.NHeads && s.kvheads == c.NKVHeads &&
		s.layers == c.NLayers && s.window == c.SlidingWindow && s.eps == c.RMSNormEps && s.scale == c.AttentionScale
}

func metalDenseFor(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer) *metalDenseState {
	if b == nil {
		return nil
	}
	// Fast path: metalDenseEligible is a long per-layer scan (dozens of field
	// comparisons plus a zero-check over every bias slice in every layer),
	// re-run from scratch on every call by the code below -- profiling a real
	// decode loop showed this costing a measurable slice of per-token CPU
	// time despite deciding the same "yes" every single token. Once a decoder
	// is already correctly bound for this exact model/cache/config, nothing
	// eligibility would check can have changed without also changing one of
	// the fields valid() compares, so re-deriving the same answer the
	// expensive way is pure waste.
	if s := b.metalDense; s != nil && s.valid(c, w, k) {
		return s
	}
	if !metalDenseEligible(c, w, k) {
		if b.metalDense != nil {
			b.metalDense.close()
			b.metalDense = nil
		}
		return nil
	}
	s := b.metalDense
	if s != nil && !s.valid(c, w, k) {
		s.close()
		b.metalDense = nil
		s = nil
	}
	if s == nil {
		s = newMetalDenseState(c, w, k, b.metalMapping, b.metalShardMappings...)
		if s == nil {
			return nil
		}
		b.metalDense = s
	}
	return s
}

func prepareMetalDenseBatch(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, batch int) bool {
	return batch >= 16 && batch <= metalBatchFFNMaxTokens && !metalDenseLittleBitModel(w) && os.Getenv("GOPHERLLM_METAL_DENSE_PREFILL") != "0" && metalDenseFor(c, w, k, b) != nil
}

// Mistral Small 24B (2501) is exported under the llama namespace.
func metalMistralSmall(c Config) bool {
	return c.Arch == "llama" && c.Dim == 5120 && c.HiddenDim == 32768 && c.NLayers == 40 &&
		c.NHeads == 32 && c.NKVHeads == 8 && c.HeadDim == 128
}

func tryMetalDensePrefill(ctx context.Context, c Config, w ModelWeights, k *KVCache, b *DecodeBuffer, start, batch int, shortVerifier, allRows, last bool) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if os.Getenv("GOPHERLLM_METAL_WHOLE_PREFILL") == "0" || !metalBatchAttentionEnabled || !metalFusedFFNEnabled {
		return false, nil
	}
	generation := !allRows && os.Getenv("GOPHERLLM_NO_METAL_PREFILL_TAIL") != "1"
	eligible := false
	if metalDenseLittleBitModel(w) {
		// Short generation suffixes also benefit from one submission.
		// Speculative verification requires the separate device-logits path.
		eligible = !shortVerifier && batch > 0 && batch <= metalBatchFFNMaxTokens && (batch >= 16 || generation) &&
			os.Getenv("GOPHERLLM_METAL_LITTLEBIT_PREFILL") != "0" && os.Getenv("GOPHERLLM_METAL_DENSE_PREFILL") != "0" &&
			metalDenseFor(c, w, k, b) != nil
	} else if shortVerifier && batch >= 2 && batch <= 8 {
		eligible = os.Getenv("GOPHERLLM_METAL_DENSE_PREFILL") != "0" && metalDenseFor(c, w, k, b) != nil
	} else if !allRows && batch > 0 && batch < 16 && (c.Arch == museArch || c.Arch == miniCPM5Arch || c.Arch == "mistral" || c.Arch == "mistral3" || c.Arch == "ministral" || c.Arch == "qwen3" || metalMistralSmall(c) || (c.Arch == "llama" && len(w.Layers) > 0 && w.Layers[0].WQ.Type == GGMLTypeQ4_1)) {
		// Chat cache hits and the last slab of a long prompt can leave
		// only a few tokens. Keep those projections in one submission too.
		eligible = os.Getenv("GOPHERLLM_METAL_DENSE_PREFILL") != "0" && metalDenseFor(c, w, k, b) != nil
	} else {
		eligible = prepareMetalDenseBatch(c, w, k, b, batch)
	}
	if !eligible {
		return false, nil
	}
	s := b.metalDense
	work := &b.batch
	sin, cos := work.RopeSinFlat, work.RopeCosFlat
	if c.Arch == museArch {
		sin, cos = work.RopeSWASinFlat, work.RopeSWACosFlat
	}
	ensureLenNoClear(&work.RopeTemperature, batch)
	for i := range work.RopeTemperature {
		work.RopeTemperature[i] = attentionTemperatureAt(c, start+i)
	}
	var ok bool
	var err error
	switch {
	case s.format == kvF16 && generation:
		ok, err = s.decoder.PrefillGenerationF16(ctx, work.XFlat, sin, cos, work.RopeTemperature, start, batch, ropeInterleaved(c.Arch), metalBatchAttentionTiled, k.K16, k.V16, work.XFlat, work.XNFlat, last)
	case s.format == kvF16:
		ok, err = s.decoder.PrefillBatchF16(ctx, work.XFlat, sin, cos, work.RopeTemperature, start, batch, ropeInterleaved(c.Arch), metalBatchAttentionTiled, k.K16, k.V16, work.XFlat, work.XNFlat)
	case generation:
		ok, err = s.decoder.PrefillGeneration(ctx, work.XFlat, sin, cos, work.RopeTemperature, start, batch, ropeInterleaved(c.Arch), metalBatchAttentionTiled, k.K, k.V, work.XFlat, work.XNFlat, last)
	default:
		ok, err = s.decoder.PrefillBatch(ctx, work.XFlat, sin, cos, work.RopeTemperature, start, batch, ropeInterleaved(c.Arch), metalBatchAttentionTiled, k.K, k.V, work.XFlat, work.XNFlat)
	}
	runtime.KeepAlive(s)
	return ok, err
}
func metalDenseBatchProjection(b *DecodeBuffer, layer, matrix int, x, out []float32, batch int) bool {
	if b == nil || b.metalDense == nil {
		return false
	}
	s := b.metalDense
	ok := s.decoder.Project(layer, matrix, x, out, batch)
	runtime.KeepAlive(s) // The state owns/pins the decoder's borrowed weights and KV.
	return ok
}

// metalDenseBatchProjectionQKV is metalDenseBatchProjection for Q, K, and V
// fused into one command buffer instead of three -- see
// gllm_decode_project_qkv's doc comment for why that matters at realistic
// prefill chunk sizes.
func metalDenseBatchProjectionQKV(b *DecodeBuffer, layer int, x, qOut, kOut, vOut []float32, batch int) bool {
	if b == nil || b.metalDense == nil {
		return false
	}
	s := b.metalDense
	ok := s.decoder.ProjectQKV(layer, x, qOut, kOut, vOut, batch)
	runtime.KeepAlive(s) // The state owns/pins the decoder's borrowed weights and KV.
	return ok
}

var metalBatchAttentionEnabled = os.Getenv("GOPHERLLM_METAL_BATCH_ATTENTION") != "0"

// metalBatchAttentionTiled selects BatchAttentionTiled (independent
// 32-position chunks per (token,head), matching the single-token decode
// path's dec_attention_part/dec_attention_merge design) over BatchAttention
// (one simdgroup per (token,head) serially walking that token's whole
// causal range). Default on: for a model with no sliding window, a long
// prefill's per-token attended range varies from 1 to the whole prompt
// within the same dispatch, so the untiled kernel's total time is set by
// its single longest chain while most (token,head) pairs sit essentially
// idle once done -- tiling gives the GPU scheduler many more, evenly-sized
// independent items to fill cores with instead.
var metalBatchAttentionTiled = os.Getenv("GOPHERLLM_METAL_BATCH_ATTENTION_TILED") != "0"

// metalDenseBatchAttention runs causal batched multi-head attention for one
// layer's prompt chunk on Metal: gllm_decode_batch_attention's doc comment
// has the full contract. q is [batch][heads*128], already RoPE-rotated and
// temperature-scaled on the CPU exactly as the CPU attention path expects;
// out is the same shape. It first syncs the decoder's persistent per-layer
// K/V buffers (a plain memcpy, or a no-op when they already alias cache
// directly) through the end of this chunk, since attendHeadGroup's CPU
// counterpart reads the equivalent Go-side cache.K/cache.V slices, which
// forward_batch.go's cache.storeKV calls have already updated by the time
// attention runs.
//
// A profiled real prefill (long prompt, real Ministral-3B checkpoint) found
// this CPU attention step -- not the projections -- was 93% of prefill wall
// time: an O(n^2) computation the CPU path parallelizes only across
// goroutines, where Metal parallelizes across thousands of independent
// (token, head) GPU threads instead.
func metalDenseBatchAttention(b *DecodeBuffer, layer int, cache *KVCache, q []float32, startPos, batch int, out []float32) bool {
	if !metalBatchAttentionEnabled || b == nil || b.metalDense == nil || cache == nil || cache.kvFormat() != kvF32 {
		return false
	}
	s := b.metalDense
	pos := startPos + batch
	// A restored branch can reuse the same cache address and position. A
	// synchronization count cannot prove its prefix contents are unchanged.
	// Shared caches are already current; private buffers copy the full prefix.
	if !s.decoder.CacheAppend(layer, 0, pos, cache.K[layer], cache.V[layer]) {
		return false
	}
	var ok bool
	if metalBatchAttentionTiled {
		ok = s.decoder.BatchAttentionTiled(layer, q, startPos, batch, out)
	} else {
		ok = s.decoder.BatchAttention(layer, q, startPos, batch, out)
	}
	runtime.KeepAlive(s) // The state owns/pins the decoder's borrowed weights and KV.
	return ok
}
