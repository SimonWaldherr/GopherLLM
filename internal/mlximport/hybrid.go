package mlximport

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"strings"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
)

func isHybridQwen(kind string) bool {
	switch kind {
	case "qwen3_5", "qwen3_5_text", "qwen3_6", "qwen3_6_text":
		return true
	}
	return false
}

// MLX-VLM wraps the text decoder in language_model. MLX-LM may save
// the same decoder directly. Both use group-major DeltaNet value heads.
func planHybridQwen(dir string, raw []byte, tensors map[string]safetensors.Tensor) ([]exportTensor, map[string]gguf.MetaValue, error) {
	var cfg struct {
		hybridTextConfig
		Text *hybridTextConfig `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, nil, fmt.Errorf("config.json: %w", err)
	}
	c := cfg.hybridTextConfig
	if cfg.Text != nil {
		c = *cfg.Text
		if cfg.EOS != nil {
			c.EOS = cfg.EOS
		}
		if cfg.BOS != nil {
			c.BOS = cfg.BOS
		}
		if cfg.Pad != nil {
			c.Pad = cfg.Pad
		}
		c.TieEmbeddings = c.TieEmbeddings || cfg.TieEmbeddings
	}
	var q *quantization
	for _, candidate := range []*quantization{cfg.Quantization, cfg.QuantizationCfg, c.Quantization, c.QuantizationCfg} {
		if candidate == nil {
			continue
		}
		if q != nil && *candidate != *q {
			return nil, nil, fmt.Errorf("inconsistent MLX affine quantization settings")
		}
		q = candidate
	}
	if q == nil || !isHybridQwen(c.ModelType) {
		return nil, nil, fmt.Errorf("expected a dense Qwen hybrid decoder with MLX affine quantization")
	}
	if c.PartialRoPE == 0 {
		c.PartialRoPE = c.Rope.Fraction
	}
	rotary, err := validateHybrid(c)
	if err != nil {
		return nil, nil, err
	}
	source := make(map[string]safetensors.Tensor, len(tensors))
	for name, tensor := range tensors {
		key := strings.TrimPrefix(name, hybridNamespace)
		if strings.HasPrefix(key, "vision_tower.") || strings.HasPrefix(key, "visual.") || strings.HasPrefix(key, "mtp.") || strings.HasPrefix(key, "model.mtp.") {
			continue
		}
		key = hybridNamespace + key
		if _, exists := source[key]; exists {
			return nil, nil, fmt.Errorf("duplicate Qwen text tensor %q", name)
		}
		source[key] = tensor
	}
	p := hybridPlanner{planner: planner{source: source, group: q.Group, bits: q.Bits}}
	if err := p.decoder(c); err != nil {
		return nil, nil, err
	}
	for key := range source {
		return nil, nil, fmt.Errorf("unused Qwen hybrid tensor %q", key)
	}
	meta := hybridMetadata(dir, c, rotary)
	if err := writeTokenizer(dir, c.Vocab, c.BOS, c.EOS, c.Pad, meta); err != nil {
		return nil, nil, err
	}
	return p.output, meta, nil
}

const hybridNamespace = "language_model."

type hybridTextConfig struct {
	modelConfig
	AttentionGate bool     `json:"attn_output_gate"`
	Interval      int      `json:"full_attention_interval"`
	LayerTypes    []string `json:"layer_types"`
	Conv          int      `json:"linear_conv_kernel_dim"`
	KeyWidth      int      `json:"linear_key_head_dim"`
	KeyHeads      int      `json:"linear_num_key_heads"`
	ValueWidth    int      `json:"linear_value_head_dim"`
	ValueHeads    int      `json:"linear_num_value_heads"`
	MTP           int      `json:"mtp_num_hidden_layers"`
	Rope          struct {
		Type     string  `json:"rope_type"`
		Theta    float32 `json:"rope_theta"`
		Fraction float64 `json:"partial_rotary_factor"`
		Sections []int32 `json:"mrope_section"`
	} `json:"rope_parameters"`
}

func validateHybrid(t hybridTextConfig) (int, error) {
	for _, dim := range []int{t.Hidden, t.Intermediate, t.Layers, t.Heads, t.KVHeads, t.HeadDim, t.Vocab, t.Context, t.Interval, t.Conv, t.KeyWidth, t.KeyHeads, t.ValueWidth, t.ValueHeads} {
		if dim <= 0 || uint64(dim) > math.MaxUint32 {
			return 0, fmt.Errorf("missing or invalid Qwen hybrid model dimensions")
		}
	}
	if t.AttentionBias || t.MLPBias || t.SlidingWindow || !t.AttentionGate || t.HiddenAct != "silu" ||
		t.Heads%t.KVHeads != 0 || t.ValueHeads%t.KeyHeads != 0 || t.KeyWidth != t.ValueWidth || t.Interval > t.Layers || len(t.LayerTypes) != t.Layers ||
		uint64(t.Heads)*uint64(t.HeadDim) > min(uint64(math.MaxUint32)/2, uint64(math.MaxInt)/2) ||
		uint64(t.ValueHeads)*uint64(t.ValueWidth) > min(uint64(math.MaxUint32)/3, uint64(math.MaxInt)/3) ||
		t.Epsilon <= 0 || math.IsInf(float64(t.Epsilon), 0) || t.Rope.Type != "default" || t.Rope.Theta <= 0 || math.IsInf(float64(t.Rope.Theta), 0) ||
		t.Rope.Fraction <= 0 || t.Rope.Fraction > 1 || t.PartialRoPE != t.Rope.Fraction || t.RopeScaling != nil {
		return 0, fmt.Errorf("unsupported dense Qwen hybrid configuration")
	}
	for i, kind := range t.LayerTypes {
		want := "linear_attention"
		if (i+1)%t.Interval == 0 {
			want = "full_attention"
		}
		if kind != want {
			return 0, fmt.Errorf("Qwen hybrid layer %d: type %q, want %q", i, kind, want)
		}
	}
	rotary := float64(t.HeadDim) * t.Rope.Fraction
	rotaryDim := int(rotary)
	if rotary != float64(rotaryDim) || rotaryDim <= 0 || rotaryDim%2 != 0 {
		return 0, fmt.Errorf("invalid Qwen hybrid rotary dimension %g", rotary)
	}
	var pairs int64
	for _, section := range t.Rope.Sections {
		if section <= 0 {
			return 0, fmt.Errorf("invalid Qwen hybrid rotary section %d", section)
		}
		pairs += int64(section)
	}
	if len(t.Rope.Sections) != 3 || pairs != int64(rotaryDim/2) {
		return 0, fmt.Errorf("Qwen hybrid rotary sections do not match dimension %d", rotaryDim)
	}
	return rotaryDim, nil
}

// Reverse the MLX group-major GDN head order for conventional GGUF rows.
// The rotated state output projection's input columns stay in their source order.
type gdnRowOrder struct {
	start, groups, repetitions, unit int
}

func (o gdnRowOrder) sourceRow(row int) int {
	if o.groups == 0 || row < o.start {
		return row
	}
	h, lane := (row-o.start)/o.unit, (row-o.start)%o.unit
	return o.start + ((h%o.groups)*o.repetitions+h/o.groups)*o.unit + lane
}

type hybridPlanner struct {
	planner
	modules   map[string]bonsaiModule
	remaining map[string]bool // value is true for inverse embeddings
	signs     map[int][]float32
	block     int
	forward   []string
	inverse   []string
}

func (p *hybridPlanner) packed(src, dst string, rows, cols int, order gdnRowOrder) error {
	if p.modules == nil {
		if err := p.add(src, strings.TrimSuffix(dst, ".weight"), rows, cols); err != nil {
			return err
		}
		p.output[len(p.output)-1].gdnOrder = order
		return nil
	}
	return p.packedBonsai(src, dst, rows, cols, order)
}

func (p *hybridPlanner) vector(src, dst string, width int, order gdnRowOrder, decay bool) error {
	v, err := p.take(src, width)
	if err != nil {
		return err
	}
	if p.modules == nil && (v.DType == safetensors.BF16 || v.DType == safetensors.F16) {
		v.Raw = widen(v.Raw, v.DType)
		v.DType = safetensors.F32
	}
	if v.DType != safetensors.F32 {
		return fmt.Errorf("%s: expected F32 vector", src)
	}
	raw := v.Raw
	if order.groups != 0 || decay {
		raw = make([]byte, len(v.Raw))
		for i := range width {
			bits := binary.LittleEndian.Uint32(v.Raw[4*order.sourceRow(i):])
			if decay {
				x := -float32(math.Exp(float64(math.Float32frombits(bits))))
				if !(x < 0) || math.IsInf(float64(x), 0) {
					return fmt.Errorf("%s: invalid A_log at %d", src, i)
				}
				bits = math.Float32bits(x)
			}
			binary.LittleEndian.PutUint32(raw[i*4:], bits)
		}
	}
	p.output = append(p.output, exportTensor{
		PlannedTensor: gguf.PlannedTensor{Name: dst, Dims: []uint64{uint64(width)}, DType: gguf.GGMLTypeF32}, weights: raw,
	})
	return nil
}

func (p *hybridPlanner) matrix(src, dst string, rows, cols int, order gdnRowOrder, convolution bool) error {
	if !convolution && p.modules == nil {
		return p.packed(strings.TrimSuffix(src, ".weight"), dst, rows, cols, order)
	}
	shape := []int{rows, cols}
	if convolution {
		shape = append(shape, 1)
	}
	v, err := p.take(src, shape...)
	if err != nil {
		return err
	}
	if p.modules == nil && (v.DType == safetensors.BF16 || v.DType == safetensors.F16) {
		v.Raw = widen(v.Raw, v.DType)
		v.DType = safetensors.F32
	}
	if v.DType != safetensors.F32 {
		return fmt.Errorf("%s: expected F32 matrix", src)
	}
	p.output = append(p.output, exportTensor{
		PlannedTensor: gguf.PlannedTensor{Name: dst, Dims: []uint64{uint64(cols), uint64(rows)}, DType: gguf.GGMLTypeF32},
		weights:       v.Raw, gdnOrder: order,
	})
	return nil
}

func (p *hybridPlanner) layer(c hybridTextConfig, i int) error {
	src, dst := fmt.Sprintf("%smodel.layers.%d.", hybridNamespace, i), fmt.Sprintf("blk.%d.", i)
	for _, spec := range []struct{ src, dst string }{
		{"input_layernorm.weight", "attn_norm.weight"}, {"post_attention_layernorm.weight", "post_attention_norm.weight"},
	} {
		if err := p.vector(src+spec.src, dst+spec.dst, c.Hidden, gdnRowOrder{}, false); err != nil {
			return err
		}
	}
	for _, spec := range []struct {
		src, dst   string
		rows, cols int
	}{
		{"mlp.gate_proj", "ffn_gate.weight", c.Intermediate, c.Hidden},
		{"mlp.up_proj", "ffn_up.weight", c.Intermediate, c.Hidden},
		{"mlp.down_proj", "ffn_down.weight", c.Hidden, c.Intermediate},
	} {
		if err := p.packed(src+spec.src, dst+spec.dst, spec.rows, spec.cols, gdnRowOrder{}); err != nil {
			return err
		}
	}
	if c.LayerTypes[i] == "full_attention" {
		q, kv := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
		for _, spec := range []struct {
			src, dst   string
			rows, cols int
		}{
			{"q_proj", "attn_q.weight", 2 * q, c.Hidden}, {"k_proj", "attn_k.weight", kv, c.Hidden},
			{"v_proj", "attn_v.weight", kv, c.Hidden}, {"o_proj", "attn_output.weight", c.Hidden, q},
		} {
			if err := p.packed(src+"self_attn."+spec.src, dst+spec.dst, spec.rows, spec.cols, gdnRowOrder{}); err != nil {
				return err
			}
		}
		if err := p.vector(src+"self_attn.q_norm.weight", dst+"attn_q_norm.weight", c.HeadDim, gdnRowOrder{}, false); err != nil {
			return err
		}
		return p.vector(src+"self_attn.k_norm.weight", dst+"attn_k_norm.weight", c.HeadDim, gdnRowOrder{}, false)
	}
	src += "linear_attn."
	key, value := c.KeyHeads*c.KeyWidth, c.ValueHeads*c.ValueWidth
	head := gdnRowOrder{groups: c.KeyHeads, repetitions: c.ValueHeads / c.KeyHeads, unit: 1}
	values := head
	values.unit = c.ValueWidth
	qkv := values
	qkv.start = 2 * key
	for _, spec := range []struct {
		src, dst   string
		rows, cols int
		order      gdnRowOrder
	}{
		{"in_proj_qkv", "attn_qkv.weight", 2*key + value, c.Hidden, qkv},
		{"in_proj_z", "attn_gate.weight", value, c.Hidden, values},
		{"out_proj", "ssm_out.weight", c.Hidden, value, gdnRowOrder{}},
	} {
		if err := p.packed(src+spec.src, dst+spec.dst, spec.rows, spec.cols, spec.order); err != nil {
			return err
		}
	}
	if p.modules == nil && values.repetitions > 1 && values.groups > 1 {
		p.output[len(p.output)-1].columnOrder = values
	}
	if err := p.matrix(src+"conv1d.weight", dst+"ssm_conv1d.weight", 2*key+value, c.Conv, qkv, true); err != nil {
		return err
	}
	if err := p.matrix(src+"in_proj_a.weight", dst+"ssm_alpha.weight", c.ValueHeads, c.Hidden, head, false); err != nil {
		return err
	}
	if err := p.matrix(src+"in_proj_b.weight", dst+"ssm_beta.weight", c.ValueHeads, c.Hidden, head, false); err != nil {
		return err
	}
	if err := p.vector(src+"A_log", dst+"ssm_a", c.ValueHeads, head, true); err != nil {
		return err
	}
	if err := p.vector(src+"dt_bias", dst+"ssm_dt.bias", c.ValueHeads, head, false); err != nil {
		return err
	}
	return p.vector(src+"norm.weight", dst+"ssm_norm.weight", c.ValueWidth, gdnRowOrder{}, false)
}

func hybridMetadata(dir string, c hybridTextConfig, rotaryDim int) map[string]gguf.MetaValue {
	sections := make([]gguf.MetaValue, 4)
	for i := range sections {
		var width int32
		if i < len(c.Rope.Sections) {
			width = c.Rope.Sections[i]
		}
		sections[i] = gguf.MetaValue{Kind: "i32", Value: width}
	}
	meta := map[string]gguf.MetaValue{
		"general.architecture":                    {Kind: "str", Value: "qwen35"},
		"general.name":                            {Kind: "str", Value: filepath.Base(filepath.Clean(dir))},
		"qwen35.attention.layer_norm_rms_epsilon": {Kind: "f32", Value: c.Epsilon},
		"qwen35.rope.freq_base":                   {Kind: "f32", Value: c.Rope.Theta},
		"qwen35.rope.dimension_sections":          {Kind: "array", Value: sections},
	}
	for key, value := range map[string]int{
		"context_length": c.Context, "embedding_length": c.Hidden, "feed_forward_length": c.Intermediate, "block_count": c.Layers, "vocab_size": c.Vocab,
		"attention.head_count": c.Heads, "attention.head_count_kv": c.KVHeads, "attention.key_length": c.HeadDim, "attention.value_length": c.HeadDim,
		"rope.dimension_count": rotaryDim, "full_attention_interval": c.Interval, "ssm.conv_kernel": c.Conv, "ssm.inner_size": c.ValueHeads * c.ValueWidth,
		"ssm.state_size": c.KeyWidth, "ssm.time_step_rank": c.ValueHeads, "ssm.group_count": c.KeyHeads,
	} {
		meta["qwen35."+key] = gguf.MetaValue{Kind: "u32", Value: uint32(value)}
	}
	return meta
}

func (p *hybridPlanner) decoder(c hybridTextConfig) error {
	embedding := hybridNamespace + "model.embed_tokens"
	if err := p.packed(embedding, "token_embd.weight", c.Vocab, c.Hidden, gdnRowOrder{}); err != nil {
		return err
	}
	if !c.TieEmbeddings {
		if err := p.packed(hybridNamespace+"lm_head", "output.weight", c.Vocab, c.Hidden, gdnRowOrder{}); err != nil {
			return err
		}
	}
	if err := p.vector(hybridNamespace+"model.norm.weight", "output_norm.weight", c.Hidden, gdnRowOrder{}, false); err != nil {
		return err
	}
	for i := range c.Layers {
		if err := p.layer(c, i); err != nil {
			return err
		}
	}
	return nil
}
