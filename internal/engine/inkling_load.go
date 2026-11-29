package engine

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"unsafe"
)

const (
	inklingArch = "inkling2_loop"
	// Published GGUFs follow llama.cpp's limit on physical plus loop slots.
	inklingMaxLayerVisits = 512
)

type inklingWeights struct {
	TokenEmbd, Output                                           Weight
	TokNorm, OutputNorm, OutputResQuery                         []float32
	Layers                                                      []inklingLayer
	LoopStart, LoopEnd, LoopCount, GateRank, BlockSize          int
	ConvWidth, RelativeWidth, RelativeExtent, SlidingWindow     int
	VocabPadded, LogScaleFloor                                  int
	QKClip, RelativeClip, SituBeta, SituLinearBeta, ExpertScale float32
	LogScaleAlpha, LogitSoftcap                                 float32
	metalDecodeExperts                                          bool
	resident                                                    *inklingResidentGraph
	metalPrefill                                                bool
}

type inklingLayer struct {
	WQ, WK, WV, WO, Gate, SinkProj, Rel, KConvProj, VConvProj Weight
	QClip, RelBias, RelClip, KConv, VConv, PostConv, FFNConv  []float32
	AttnNorm, QNorm, KNorm, VNorm, AttnResQuery, FFNResQuery  []float32
	FFNNorm, LoopQueries                                      []float32
	MoE                                                       *SparseMoEWeights
	MetalExperts                                              *inklingMetalExpertWeight
	MetalAttention                                            *inklingMetalAttentionWeight
	SWA                                                       bool
	Controls                                                  [4]inklingControl
}

type inklingControl struct {
	Down, Gain, Forget Weight
}

// loadInklingModel loads the fixed-pass text graph. Borrowed weights keep the
// model's storage layout intact, including the shared gate/up expert banks.
func loadInklingModel(data []byte, gguf *GGUFFile, borrowQuantized, prepareQuantized bool, logw io.Writer) (Config, inklingWeights, error) {
	if gguf == nil {
		return Config{}, inklingWeights{}, fmt.Errorf("missing %s GGUF header", inklingArch)
	}
	if arch, _ := gguf.GetString("general.architecture"); arch != inklingArch {
		return Config{}, inklingWeights{}, fmt.Errorf("expected %s GGUF architecture", inklingArch)
	}
	cfg, w, err := inklingConfigFromGGUF(gguf)
	if err != nil {
		return cfg, inklingWeights{}, err
	}
	if gguf.DataOffset < 0 || gguf.DataOffset > len(data) {
		return cfg, inklingWeights{}, fmt.Errorf("inkling2: data offset exceeds the GGUF container")
	}
	if err := validateInklingTensorEncodings(gguf); err != nil {
		return cfg, inklingWeights{}, err
	}
	idx := indexTensors(gguf)
	if len(idx) != len(gguf.Tensors) {
		return cfg, inklingWeights{}, fmt.Errorf("inkling2: duplicate GGUF tensor name")
	}
	for _, t := range gguf.Tensors {
		if t.Offset > uint64(inklingTensorAvailable(data, gguf.DataOffset, t)) {
			return cfg, inklingWeights{}, fmt.Errorf("inkling2: tensor %s offset exceeds the GGUF container", t.Name)
		}
	}
	l := inklingTensorLoader{
		data: data, offset: gguf.DataOffset, tensors: idx, inferred: inferTensorSizes(data, gguf),
		borrow: borrowQuantized, prepare: prepareQuantized,
	}
	w.TokenEmbd = l.matrix("token_embd.weight", cfg.Dim, w.VocabPadded)
	w.TokNorm = l.vector("token_embd_norm.weight", cfg.Dim)
	w.Output = l.matrix("output.weight", cfg.Dim, w.VocabPadded)
	w.OutputNorm = l.vector("output_norm.weight", cfg.Dim)
	w.OutputResQuery = l.vector("output_res_query.weight", cfg.Dim)
	w.Layers = make([]inklingLayer, cfg.NLayers)
	for i := range w.Layers {
		w.Layers[i] = l.layer(cfg, &w, i)
		if l.err != nil {
			return cfg, inklingWeights{}, l.err
		}
	}
	if logw != nil {
		fmt.Fprintf(logw, "Inkling 2: %d physical layers, %d passes through [%d, %d), %d/%d experts, %d/%d vocabulary rows\n",
			cfg.NLayers, w.LoopCount, w.LoopStart, w.LoopEnd, cfg.ExpertUsedCount, cfg.ExpertCount, cfg.VocabSize, w.VocabPadded)
	}
	return cfg, w, nil
}

func inklingTensorTypeSupported(dtype GGMLType) bool {
	switch dtype {
	case GGMLTypeF32, GGMLTypeF16, GGMLTypeBF16,
		GGMLTypeQ4_0, GGMLTypeQ4_1, GGMLTypeQ5_0, GGMLTypeQ5_1, GGMLTypeQ8_0, GGMLTypeIQ4_NL,
		GGMLTypeQ2_K, GGMLTypeQ3_K, GGMLTypeQ4_K, GGMLTypeQ5_K, GGMLTypeQ6_K,
		GGMLTypeIQ2_XS, GGMLTypeIQ2_S, GGMLTypeIQ3_XXS, GGMLTypeIQ3_S, GGMLTypeNVFP4:
		return true
	}
	return false
}

// Model discovery can reject unsupported external scales from the header,
// before any weight bytes are accessed.
func validateInklingTensorEncodings(gguf *GGUFFile) error {
	layers, _ := inklingInteger(gguf.Metadata[inklingArch+".block_count"])
	for _, t := range gguf.Tensors {
		if !inklingTensorTypeSupported(t.DType) {
			return fmt.Errorf("inkling2: tensor %s uses unsupported GGML type %s", t.Name, t.DType)
		}
		if strings.HasSuffix(t.Name, ".scale") && t.DType == GGMLTypeF32 && inklingExpertScaleName(t.Name, layers) {
			continue
		}
		if strings.HasSuffix(t.Name, ".scale") || strings.HasSuffix(t.Name, ".input_scale") || strings.HasSuffix(t.Name, ".weight_scale") {
			return fmt.Errorf("inkling2: external quantization scale %s is unsupported", t.Name)
		}
	}
	return nil
}

func inklingExpertScaleName(name string, layers int) bool {
	rest, ok := strings.CutPrefix(name, "blk.")
	if !ok {
		return false
	}
	id, leaf, _ := strings.Cut(rest, ".")
	layer, err := strconv.Atoi(id)
	return err == nil && layer >= 0 && layer < layers && strconv.Itoa(layer) == id &&
		(leaf == "ffn_gate_up_exps.scale" || leaf == "ffn_down_exps.scale")
}

type inklingMetadata struct {
	file *GGUFFile
	err  error
}

func (m *inklingMetadata) fail(key, want string) {
	if m.err == nil {
		m.err = fmt.Errorf("inkling2: %s.%s must be %s", inklingArch, key, want)
	}
}

// Keep metadata within the unsigned GGUF values used by the reference
// converter and the signed dimensions used by the graph.
func inklingInteger(v MetaValue) (int, bool) {
	switch n := v.Value.(type) {
	case uint64:
		if n > math.MaxInt32 {
			return 0, false
		}
	case int64:
		if n < 0 || n > math.MaxInt32 {
			return 0, false
		}
	}
	n, ok := v.AsU32()
	return int(n), ok && n <= math.MaxInt32
}

func (m *inklingMetadata) integer(key string, fallback, layers int) int {
	v, present := m.file.Metadata[inklingArch+"."+key]
	if !present && fallback >= 0 {
		return fallback
	}
	if n, ok := inklingInteger(v); ok {
		return n
	}
	if layers > 0 {
		if a, ok := v.AsU32Array(); ok && len(a) == layers && a[0] <= math.MaxInt32 {
			for _, n := range a[1:] {
				if n != a[0] {
					m.fail(key, "uniform across all layers")
					return 0
				}
			}
			// Parsed arrays retain their original integer widths.
			if a, ok := v.Value.([]MetaValue); ok {
				for _, item := range a {
					if _, ok := inklingInteger(item); !ok {
						m.fail(key, "an array of valid dimensions")
						return 0
					}
				}
			}
			return int(a[0])
		}
	}
	m.fail(key, "a valid integer dimension")
	return 0
}

func (m *inklingMetadata) number(key string, fallback float32) float32 {
	v, present := m.file.Metadata[inklingArch+"."+key]
	if !present && fallback >= 0 {
		return fallback
	}
	x, ok := v.AsF32()
	if !ok || math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) || x < 0 {
		m.fail(key, "a finite nonnegative number")
		return 0
	}
	return x
}

func inklingConfigFromGGUF(gguf *GGUFFile) (Config, inklingWeights, error) {
	m := inklingMetadata{file: gguf}
	cfg := Config{
		Arch: inklingArch,
		Dim:  m.integer("embedding_length", -1, 0), NLayers: m.integer("block_count", -1, 0),
		VocabSize: m.integer("vocab_size_unpadded", -1, 0), MaxSeqLen: m.integer("context_length", -1, 0),
		ExpertCount: m.integer("expert_count", -1, 0), ExpertWeightsNorm: true,
		RMSNormEps: m.number("attention.layer_norm_rms_epsilon", -1),
	}
	w := inklingWeights{
		LoopStart: m.integer("loop.start", -1, 0), LoopEnd: m.integer("loop.end", -1, 0),
		LoopCount: m.integer("loop.count", -1, 0), GateRank: m.integer("loop.gate_rank", -1, 0),
		BlockSize: m.integer("attn_res.block_size", -1, 0), ConvWidth: m.integer("shortconv.l_cache", -1, 0),
		VocabPadded: m.integer("vocab_size", -1, 0), SlidingWindow: m.integer("attention.sliding_window", -1, 0),
		RelativeWidth: m.integer("attention.relative_length", -1, 0), RelativeExtent: m.integer("attention.relative_extent", -1, 0),
		LogScaleFloor: m.integer("attention.log_scale_floor", -1, 0),
		QKClip:        m.number("attention.qk_clip", -1), RelativeClip: m.number("attention.relative_clip", -1),
		SituBeta: m.number("activation.situ_beta", -1), SituLinearBeta: m.number("activation.situ_linear_beta", -1),
		ExpertScale: m.number("expert_weights_scale", 1), LogScaleAlpha: m.number("attention.log_scale_alpha", -1),
		LogitSoftcap: m.number("final_logit_softcapping", 0),
	}
	cfg.NHeads = m.integer("attention.head_count", -1, cfg.NLayers)
	cfg.NKVHeads = m.integer("attention.head_count_kv", -1, cfg.NLayers)
	cfg.HeadDim = m.integer("attention.key_length", -1, 0)
	cfg.ValueDim = m.integer("attention.value_length", -1, 0)
	swaKey := m.integer("attention.key_length_swa", cfg.HeadDim, 0)
	swaValue := m.integer("attention.value_length_swa", cfg.ValueDim, 0)
	cfg.ExpertUsedCount = m.integer("expert_used_count", -1, cfg.NLayers)
	cfg.ExpertFeedForwardDim = m.integer("expert_feed_forward_length", -1, cfg.NLayers)
	rope := m.integer("rope.dimension_count", 0, 0)
	next := m.integer("nextn_predict_layers", 0, 0)
	shared := m.integer("expert_shared_count", 0, 0)
	groups := m.integer("expert_group_count", 0, 0)
	groupsUsed := m.integer("expert_group_used_count", 0, 0)
	if m.err != nil {
		return cfg, w, m.err
	}
	if v, exists := gguf.Metadata[inklingArch+".loop.varying"]; exists {
		varying, isBool := v.AsBool()
		if !isBool || varying {
			return cfg, w, fmt.Errorf("inkling2: only fixed loop passes are supported")
		}
	}
	if rope != 0 || next != 0 || shared != 0 || groups > 1 || groupsUsed > 1 {
		return cfg, w, fmt.Errorf("inkling2: RoPE, draft layers, shared experts and grouped routing are unsupported")
	}
	if cfg.NLayers <= 0 || cfg.NLayers > inklingMaxLayerVisits || cfg.NLayers > len(gguf.Tensors)/16 ||
		cfg.MaxSeqLen <= 0 || cfg.Dim <= 0 ||
		w.VocabPadded <= 0 || cfg.VocabSize <= 0 || cfg.VocabSize > w.VocabPadded || w.BlockSize <= 0 ||
		w.ConvWidth < 2 || w.ConvWidth > 64 || w.RelativeWidth <= 0 || w.RelativeExtent <= 0 ||
		w.SlidingWindow <= 0 || w.LogScaleFloor <= 0 || cfg.RMSNormEps <= 0 || w.QKClip <= 0 ||
		w.RelativeClip <= 0 || w.SituBeta <= 0 || w.SituLinearBeta <= 0 {
		return cfg, w, fmt.Errorf("inkling2: invalid dimensions, vocabulary, normalization or clipping")
	}
	if w.LoopStart <= 0 || w.LoopStart >= w.LoopEnd || w.LoopEnd > cfg.NLayers ||
		w.LoopStart%w.BlockSize != 0 || w.LoopEnd%w.BlockSize != 0 || w.LoopCount < 2 || w.GateRank <= 0 {
		return cfg, w, fmt.Errorf("inkling2: invalid loop core [%d, %d), block size %d, passes %d or gate rank %d",
			w.LoopStart, w.LoopEnd, w.BlockSize, w.LoopCount, w.GateRank)
	}
	loopLen := w.LoopEnd - w.LoopStart
	if w.LoopCount-1 > (inklingMaxLayerVisits-cfg.NLayers)/loopLen {
		return cfg, w, fmt.Errorf("inkling2: more than %d cache slots", inklingMaxLayerVisits)
	}
	if cfg.NHeads <= 0 || cfg.NKVHeads <= 0 || cfg.NHeads%cfg.NKVHeads != 0 || cfg.HeadDim <= 0 ||
		cfg.HeadDim != cfg.ValueDim || cfg.HeadDim != swaKey || cfg.ValueDim != swaValue ||
		cfg.ExpertUsedCount <= 0 || cfg.ExpertUsedCount > cfg.ExpertCount || cfg.ExpertFeedForwardDim <= 0 {
		return cfg, w, fmt.Errorf("inkling2: invalid or heterogeneous attention and expert dimensions")
	}
	const maxFloats = math.MaxInt / 4
	if cfg.NHeads > maxFloats/max(cfg.HeadDim, w.RelativeWidth) || cfg.NKVHeads > maxFloats/w.ConvWidth ||
		cfg.Dim > maxFloats/2 || cfg.ExpertFeedForwardDim > maxFloats/2 {
		return cfg, w, fmt.Errorf("inkling2: projection dimensions overflow")
	}
	cfg.KVDim = cfg.NKVHeads * cfg.HeadDim
	if cfg.KVDim > maxFloats/(2*(w.ConvWidth-1))-cfg.Dim || cfg.KVDim > maxFloats/cfg.MaxSeqLen ||
		cfg.Dim > maxFloats/((cfg.NLayers+w.BlockSize-1)/w.BlockSize) {
		return cfg, w, fmt.Errorf("inkling2: cache or convolution state dimensions overflow")
	}
	var ok bool
	cfg.SWAPattern, ok = gguf.Metadata[inklingArch+".attention.sliding_window_pattern"].AsBoolArray()
	if !ok || len(cfg.SWAPattern) != cfg.NLayers {
		return cfg, w, fmt.Errorf("inkling2: expected one sliding-window flag per physical layer")
	}
	if v, exists := gguf.Metadata["tokenizer.ggml.tokens"]; exists {
		switch a := v.Value.(type) {
		case []MetaValue:
			ok = len(a) == cfg.VocabSize
		case []string:
			ok = len(a) == cfg.VocabSize
		default:
			ok = false
		}
		if !ok {
			return cfg, w, fmt.Errorf("inkling2: tokenizer size must equal the unpadded vocabulary size %d", cfg.VocabSize)
		}
	}
	cfg.HiddenDim = cfg.ExpertFeedForwardDim
	cfg.KVMul = cfg.NHeads / cfg.NKVHeads
	cfg.SlidingWindow = w.SlidingWindow
	if w.ExpertScale == 0 {
		w.ExpertScale = 1
	}
	cfg.ExpertWeightsScale = w.ExpertScale
	cfg.FinalLogitSoftcap = w.LogitSoftcap
	return cfg, w, nil
}

type inklingTensorLoader struct {
	data            []byte
	offset          int
	tensors         map[string]TensorInfo
	inferred        map[string]int
	borrow, prepare bool
	err             error
}

func inklingTensorAvailable(data []byte, offset int, info TensorInfo) int {
	if info.Shard != nil {
		return len(info.Shard)
	}
	return len(data) - offset
}

func (l *inklingTensorLoader) check(name string, scalarOnly bool, shape ...int) bool {
	if l.err != nil {
		return false
	}
	t, ok := l.tensors[name]
	if !ok {
		l.err = fmt.Errorf("inkling2: missing tensor %s", name)
		return false
	}
	if len(shape) != len(t.Dims) {
		l.err = fmt.Errorf("inkling2: tensor %s has shape %v, want %v", name, t.Dims, shape)
		return false
	}
	n := 1
	for i, d := range shape {
		if d <= 0 || uint64(d) != t.Dims[i] || n > math.MaxInt/4/d {
			l.err = fmt.Errorf("inkling2: tensor %s has invalid shape %v, want %v", name, t.Dims, shape)
			return false
		}
		n *= d
	}
	block := t.DType.BlockSize()
	if scalarOnly && block != 1 || shape[0]%block != 0 {
		l.err = fmt.Errorf("inkling2: tensor %s uses %s with unsupported row width %d or scalar layout", name, t.DType, shape[0])
		return false
	}
	size, ok := t.DType.DataSize(n)
	available := uint64(inklingTensorAvailable(l.data, l.offset, t))
	if !ok || size <= 0 || l.inferred[name] < size || t.Offset > available || uint64(size) > available-t.Offset {
		l.err = fmt.Errorf("inkling2: tensor %s is truncated or overlaps the next tensor", name)
		return false
	}
	return true
}

func (l *inklingTensorLoader) matrix(name string, in, out int) Weight {
	if !l.check(name, false, in, out) {
		return Weight{}
	}
	w, err := loadWeight(l.data, l.offset, name, l.tensors, l.inferred, false, l.borrow, l.prepare, false, l.borrow)
	l.err = err
	return w
}

func (l *inklingTensorLoader) controlMatrix(name string, in, out int) Weight {
	w := l.matrix(name, in, out)
	if w.Type == GGMLTypeF32 && w.F32 == nil && len(w.Raw) >= 4 && len(w.Raw)%4 == 0 &&
		binary.NativeEndian.Uint32([]byte{1, 0, 0, 0}) == 1 {
		ptr := unsafe.Pointer(unsafe.SliceData(w.Raw))
		if uintptr(ptr)%unsafe.Alignof(float32(0)) == 0 {
			// The loader checked the byte range. Keep a read-only view of the
			// borrowed tensor so the loop control can use the F32 SIMD kernel.
			w.F32 = unsafe.Slice((*float32)(ptr), len(w.Raw)/4)
		}
	}
	return w
}

func (l *inklingTensorLoader) vector(name string, shape ...int) []float32 {
	if !l.check(name, true, shape...) {
		return nil
	}
	w, err := loadWeight(l.data, l.offset, name, l.tensors, l.inferred, true, l.borrow, false, false)
	l.err = err
	return w.F32
}

func (l *inklingTensorLoader) layer(cfg Config, w *inklingWeights, layer int) inklingLayer {
	p := fmt.Sprintf("blk.%d.", layer)
	dim, heads, headDim := cfg.Dim, cfg.NHeads, cfg.HeadDim
	q, kv := heads*headDim, cfg.KVDim
	conv, relative := w.ConvWidth, w.RelativeWidth
	swa := cfg.SWAPattern[layer]
	extent := w.RelativeExtent
	if swa {
		extent = w.SlidingWindow
	}
	x := inklingLayer{
		WQ: l.matrix(p+"attn_q.weight", dim, q), WK: l.matrix(p+"attn_k.weight", dim, kv),
		WV: l.matrix(p+"attn_v.weight", dim, kv), WO: l.matrix(p+"attn_output.weight", q, dim),
		Gate: l.matrix(p+"attn_gate.weight", dim, q), SinkProj: l.matrix(p+"attn_sink_proj.weight", dim, heads),
		Rel:     l.matrix(p+"attn_rel.weight", dim, relative*heads),
		QClip:   l.vector(p+"attn_q_clip.weight", headDim, heads),
		RelBias: l.vector(p+"attn_rel_bias.weight", relative, extent),
		RelClip: l.vector(p+"attn_rel_clip.weight", relative, heads),
		KConv:   l.vector(p+"attn_k_conv.weight", conv, kv), VConv: l.vector(p+"attn_v_conv.weight", conv, kv),
		PostConv: l.vector(p+"attn_post_conv.weight", conv, dim), FFNConv: l.vector(p+"ffn_post_conv.weight", conv, dim),
		FFNResQuery: l.vector(p+"ffn_res_query.weight", dim), FFNNorm: l.vector(p+"ffn_norm.weight", dim),
		SWA: swa,
	}
	if swa {
		x.AttnNorm = l.vector(p+"attn_norm.weight", dim)
	} else {
		x.QNorm = l.vector(p+"attn_q_inp_norm.weight", dim)
		x.KNorm = l.vector(p+"attn_k_inp_norm.weight", dim)
		x.VNorm = l.vector(p+"attn_v_inp_norm.weight", dim)
		x.KConvProj = l.matrix(p+"attn_k_conv_proj.weight", dim, conv*cfg.NKVHeads)
		x.VConvProj = l.matrix(p+"attn_v_conv_proj.weight", dim, conv*cfg.NKVHeads)
	}
	if layer > 0 {
		name := p + "attn_res_query.weight"
		if !swa {
			x.AttnResQuery = l.vector(name, dim, 3)
		} else if len(l.tensors[name].Dims) == 2 {
			x.AttnResQuery = l.vector(name, dim, 1)
		} else {
			x.AttnResQuery = l.vector(name, dim)
		}
	}
	x.MoE = l.moe(p, cfg, w)
	if layer >= w.LoopStart && layer < w.LoopEnd {
		x.LoopQueries = l.vector(p+"loop_msg_query.weight", dim, len(x.Controls))
		for i, control := range [...]string{"q", "k", "v", "ffn"} {
			src := p + "loop_" + control + "_ctrl_"
			x.Controls[i] = inklingControl{
				Down:   l.controlMatrix(src+"down.weight", 2*dim, w.GateRank),
				Gain:   l.controlMatrix(src+"gain.weight", w.GateRank, dim),
				Forget: l.controlMatrix(src+"forget.weight", w.GateRank, dim),
			}
		}
	}
	return x
}

func (l *inklingTensorLoader) moe(prefix string, cfg Config, w *inklingWeights) *SparseMoEWeights {
	dim, inner, experts := cfg.Dim, cfg.ExpertFeedForwardDim, cfg.ExpertCount
	moe := &SparseMoEWeights{
		ExpertUsed: cfg.ExpertUsedCount, NormalizeTopK: true, RoutingSigmoid: true, Scale: w.ExpertScale,
		SituGateCap: w.SituBeta, SituUpCap: w.SituLinearBeta,
		Router: Weight{F32: l.vector(prefix+"ffn_gate_inp.weight", dim, experts)},
	}
	bias := prefix + "exp_probs_b.bias"
	if _, ok := l.tensors[bias]; ok {
		moe.RouterCorrectionBias = l.vector(bias, experts)
	}
	fused := prefix + "ffn_gate_up_exps.weight"
	if l.check(fused, false, dim, 2*inner, experts) {
		moe.Gate, moe.Up, l.err = loadFusedExpertGateUpWeight(l.data, l.offset, fused, l.tensors, l.inferred, l.borrow, l.borrow)
	}
	down := prefix + "ffn_down_exps.weight"
	if l.check(down, false, inner, dim, experts) {
		moe.Down, l.err = loadExpertWeight(l.data, l.offset, down, l.tensors, l.inferred, l.borrow, l.borrow)
	}
	moe.GateUpScale = l.expertScale(prefix+"ffn_gate_up_exps.scale", experts)
	moe.DownScale = l.expertScale(prefix+"ffn_down_exps.scale", experts)
	return moe
}

func (l *inklingTensorLoader) expertScale(name string, experts int) []float32 {
	if _, exists := l.tensors[name]; !exists {
		return nil
	}
	scales := l.vector(name, experts)
	for _, scale := range scales {
		if !finite32(scale) || scale < 0 {
			l.err = fmt.Errorf("inkling2: tensor %s has a non-finite or negative expert scale", name)
			return nil
		}
	}
	return scales
}
