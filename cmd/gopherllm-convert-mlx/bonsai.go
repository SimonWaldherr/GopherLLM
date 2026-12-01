package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
)

const bonsaiNamespace = "language_model."

type bonsaiTextConfig struct {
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

type bonsaiModule struct {
	Path      string `json:"path"`
	Block     int    `json:"block"`
	Embedding bool   `json:"embedding"`
	DType     string `json:"dtype"`
}

type bonsaiConfig struct {
	Version    int              `json:"schema_version"`
	Base       string           `json:"base_model_type"`
	Namespace  string           `json:"tensor_namespace"`
	Layout     string           `json:"gdn_activation_layout"`
	Hadamard   string           `json:"hadamard_config"`
	Text       bonsaiTextConfig `json:"text_config"`
	Modules    []bonsaiModule   `json:"modules"`
	Components struct {
		Text   bool `json:"text"`
		Vision bool `json:"vision"`
		MTP    bool `json:"mtp"`
	} `json:"components"`
	Quant struct {
		Bits  int    `json:"bits"`
		Group int    `json:"group_size"`
		Mode  string `json:"mode"`
	} `json:"quantization"`
}

type bonsaiManifest struct {
	Version   uint32    `json:"prism.hadamard.version"`
	Block     uint32    `json:"prism.hadamard.block_size"`
	Transform string    `json:"prism.hadamard.transform"`
	Axis      string    `json:"prism.hadamard.axis"`
	SignMode  string    `json:"prism.hadamard.sign_mode"`
	Forward   []string  `json:"prism.hadamard.weight_names"`
	Inverse   []string  `json:"prism.hadamard.inverse_weight_names"`
	Widths    []uint32  `json:"prism.hadamard.sign_widths"`
	Values    []float32 `json:"prism.hadamard.sign_values"`
	Grouped   bool      `json:"prism.hadamard.gdn_v_grouped"`
}

func (c bonsaiConfig) validate() (int, error) {
	if c.Version != 2 || c.Base != "qwen3_5" || c.Namespace != "mlx-vlm-qwen3_5" || c.Layout != "grouped" || c.Hadamard != "hadamard.json" ||
		!c.Components.Text || c.Components.MTP || c.Text.MTP != 0 || c.Quant.Bits != 2 || c.Quant.Group != 128 || c.Quant.Mode != "affine" {
		return 0, fmt.Errorf("expected Prism Bonsai schema 2 with grouped Qwen hybrid text and affine 2-bit groups of 128")
	}
	t := c.Text
	for _, dim := range []int{t.Hidden, t.Intermediate, t.Layers, t.Heads, t.KVHeads, t.HeadDim, t.Vocab, t.Context, t.Interval, t.Conv, t.KeyWidth, t.KeyHeads, t.ValueWidth, t.ValueHeads} {
		if dim <= 0 || uint64(dim) > math.MaxUint32 {
			return 0, fmt.Errorf("missing or invalid Bonsai model dimensions")
		}
	}
	if t.ModelType != "qwen3_5_text" || t.TieEmbeddings || t.AttentionBias || t.MLPBias || t.SlidingWindow || !t.AttentionGate || t.HiddenAct != "silu" ||
		t.Heads%t.KVHeads != 0 || t.ValueHeads%t.KeyHeads != 0 || t.KeyWidth != t.ValueWidth || t.Interval > t.Layers || len(t.LayerTypes) != t.Layers ||
		uint64(t.Heads)*uint64(t.HeadDim) > min(uint64(math.MaxUint32)/2, uint64(math.MaxInt)/2) ||
		uint64(t.ValueHeads)*uint64(t.ValueWidth) > min(uint64(math.MaxUint32)/3, uint64(math.MaxInt)/3) ||
		t.Epsilon <= 0 || math.IsInf(float64(t.Epsilon), 0) || t.Rope.Type != "default" || t.Rope.Theta <= 0 || math.IsInf(float64(t.Rope.Theta), 0) ||
		t.Rope.Fraction <= 0 || t.Rope.Fraction > 1 || t.PartialRoPE != t.Rope.Fraction || t.RopeScaling != nil {
		return 0, fmt.Errorf("unsupported Bonsai dense Qwen hybrid configuration")
	}
	for i, kind := range t.LayerTypes {
		want := "linear_attention"
		if (i+1)%t.Interval == 0 {
			want = "full_attention"
		}
		if kind != want {
			return 0, fmt.Errorf("Bonsai layer %d: type %q, want %q", i, kind, want)
		}
	}
	rotary := float64(t.HeadDim) * t.Rope.Fraction
	rotaryDim := int(rotary)
	if rotary != float64(rotaryDim) || rotaryDim <= 0 || rotaryDim%2 != 0 {
		return 0, fmt.Errorf("invalid Bonsai rotary dimension %g", rotary)
	}
	var pairs int64
	for _, section := range t.Rope.Sections {
		if section <= 0 {
			return 0, fmt.Errorf("invalid Bonsai rotary section %d", section)
		}
		pairs += int64(section)
	}
	if len(t.Rope.Sections) != 3 || pairs != int64(rotaryDim/2) {
		return 0, fmt.Errorf("Bonsai rotary sections do not match dimension %d", rotaryDim)
	}
	return rotaryDim, nil
}

func (m bonsaiManifest) signs() (map[int][]float32, error) {
	if m.Version != 1 || m.Block != 512 && m.Block != 1024 && m.Block != 2048 && m.Block != 4096 ||
		m.Transform != "normalized-sylvester-walsh-hadamard" || m.Axis != "input-last-dimension" || m.SignMode != "explicit" || !m.Grouped {
		return nil, fmt.Errorf("unsupported Bonsai Hadamard manifest")
	}
	signs := make(map[int][]float32, len(m.Widths))
	var pos int
	for _, width := range m.Widths {
		if width == 0 || width > math.MaxInt32 || width%m.Block != 0 || uint64(width) > uint64(len(m.Values)-pos) || signs[int(width)] != nil {
			return nil, fmt.Errorf("invalid or duplicate Bonsai sign width %d", width)
		}
		next := pos + int(width)
		signs[int(width)] = m.Values[pos:next]
		pos = next
	}
	if pos != len(m.Values) {
		return nil, fmt.Errorf("trailing Bonsai Hadamard sign values")
	}
	for _, sign := range m.Values {
		if sign != -1 && sign != 1 {
			return nil, fmt.Errorf("invalid Bonsai Hadamard sign %g", sign)
		}
	}
	return signs, nil
}

// Reverse the MLX group-major GDN head order for conventional GGUF rows.
// The rotated state output projection's input columns stay in their source order.
type bonsaiRowOrder struct {
	start, groups, repetitions, unit int
}

func (o bonsaiRowOrder) sourceRow(row int) int {
	if o.groups == 0 || row < o.start {
		return row
	}
	h, lane := (row-o.start)/o.unit, (row-o.start)%o.unit
	return o.start + ((h%o.groups)*o.repetitions+h/o.groups)*o.unit + lane
}

type bonsaiPlanner struct {
	planner
	modules   map[string]bonsaiModule
	remaining map[string]bool // value is true for inverse embeddings
	signs     map[int][]float32
	block     int
	forward   []string
	inverse   []string
}

func (p *bonsaiPlanner) packed(src, dst string, rows, cols int, order bonsaiRowOrder) error {
	name := src + ".weight"
	module, hasModule := p.modules[name]
	inverse, hasManifest := p.remaining[name]
	if !hasModule || !hasManifest || module.Embedding != inverse || module.DType != "float16" || module.Block != p.block ||
		cols%p.block != 0 || len(p.signs[cols]) != cols {
		return fmt.Errorf("%s: inconsistent Bonsai packed module or Hadamard manifest", name)
	}
	weight, err := p.take(name, rows, cols/16)
	if err != nil {
		return err
	}
	scale, err := p.take(src+".scales", rows, cols/128)
	if err != nil {
		return err
	}
	bias, err := p.take(src+".biases", rows, cols/128)
	if err != nil {
		return err
	}
	sign, err := p.take(src+".signs", cols)
	if err != nil {
		return err
	}
	if weight.DType != safetensors.U32 || scale.DType != safetensors.F16 || bias.DType != safetensors.F16 || sign.DType != safetensors.F32 {
		return fmt.Errorf("%s: expected U32 weights, F16 affine coefficients and F32 signs", name)
	}
	for i, want := range p.signs[cols] {
		if binary.LittleEndian.Uint32(sign.Raw[i*4:]) != math.Float32bits(want) {
			return fmt.Errorf("%s: sign tensor differs from Hadamard manifest at %d", name, i)
		}
	}
	if inverse {
		p.inverse = append(p.inverse, dst)
	} else {
		p.forward = append(p.forward, dst)
	}
	delete(p.modules, name)
	delete(p.remaining, name)
	p.output = append(p.output, exportTensor{
		PlannedTensor: gguf.PlannedTensor{Name: dst, Dims: []uint64{uint64(cols), uint64(rows)}, DType: gguf.GGMLTypeQ2_0},
		weights:       weight.Raw, scales: scale.Raw, biases: bias.Raw, group: 128, gdnOrder: order,
	})
	return nil
}

func (p *bonsaiPlanner) vector(src, dst string, width int, order bonsaiRowOrder, decay bool) error {
	v, err := p.take(src, width)
	if err != nil {
		return err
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

func (p *bonsaiPlanner) matrix(src, dst string, rows, cols int, order bonsaiRowOrder, convolution bool) error {
	shape := []int{rows, cols}
	if convolution {
		shape = append(shape, 1)
	}
	v, err := p.take(src, shape...)
	if err != nil {
		return err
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

func (p *bonsaiPlanner) layer(c bonsaiTextConfig, i int) error {
	src, dst := fmt.Sprintf("%smodel.layers.%d.", bonsaiNamespace, i), fmt.Sprintf("blk.%d.", i)
	for _, spec := range []struct{ src, dst string }{
		{"input_layernorm.weight", "attn_norm.weight"}, {"post_attention_layernorm.weight", "post_attention_norm.weight"},
	} {
		if err := p.vector(src+spec.src, dst+spec.dst, c.Hidden, bonsaiRowOrder{}, false); err != nil {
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
		if err := p.packed(src+spec.src, dst+spec.dst, spec.rows, spec.cols, bonsaiRowOrder{}); err != nil {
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
			if err := p.packed(src+"self_attn."+spec.src, dst+spec.dst, spec.rows, spec.cols, bonsaiRowOrder{}); err != nil {
				return err
			}
		}
		if err := p.vector(src+"self_attn.q_norm.weight", dst+"attn_q_norm.weight", c.HeadDim, bonsaiRowOrder{}, false); err != nil {
			return err
		}
		return p.vector(src+"self_attn.k_norm.weight", dst+"attn_k_norm.weight", c.HeadDim, bonsaiRowOrder{}, false)
	}
	src += "linear_attn."
	key, value := c.KeyHeads*c.KeyWidth, c.ValueHeads*c.ValueWidth
	head := bonsaiRowOrder{groups: c.KeyHeads, repetitions: c.ValueHeads / c.KeyHeads, unit: 1}
	values := head
	values.unit = c.ValueWidth
	qkv := values
	qkv.start = 2 * key
	for _, spec := range []struct {
		src, dst   string
		rows, cols int
		order      bonsaiRowOrder
	}{
		{"in_proj_qkv", "attn_qkv.weight", 2*key + value, c.Hidden, qkv},
		{"in_proj_z", "attn_gate.weight", value, c.Hidden, values},
		{"out_proj", "ssm_out.weight", c.Hidden, value, bonsaiRowOrder{}},
	} {
		if err := p.packed(src+spec.src, dst+spec.dst, spec.rows, spec.cols, spec.order); err != nil {
			return err
		}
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
	return p.vector(src+"norm.weight", dst+"ssm_norm.weight", c.ValueWidth, bonsaiRowOrder{}, false)
}

func planBonsai(dir string, raw []byte, tensors map[string]safetensors.Tensor) ([]exportTensor, map[string]gguf.MetaValue, error) {
	var cfg bonsaiConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, nil, fmt.Errorf("Bonsai config.json: %w", err)
	}
	rotaryDim, err := cfg.validate()
	if err != nil {
		return nil, nil, err
	}
	manifestRaw, err := os.ReadFile(filepath.Join(dir, cfg.Hadamard))
	if err != nil {
		return nil, nil, err
	}
	var m bonsaiManifest
	if err := json.Unmarshal(manifestRaw, &m); err != nil {
		return nil, nil, fmt.Errorf("hadamard.json: %w", err)
	}
	signs, err := m.signs()
	if err != nil {
		return nil, nil, err
	}
	p := bonsaiPlanner{planner: planner{source: tensors}, modules: map[string]bonsaiModule{}, remaining: map[string]bool{}, signs: signs, block: int(m.Block)}
	for _, module := range cfg.Modules {
		name := bonsaiNamespace + module.Path + ".weight"
		if _, ok := p.modules[name]; ok {
			return nil, nil, fmt.Errorf("duplicate Bonsai module %q", module.Path)
		}
		p.modules[name] = module
	}
	for _, name := range m.Forward {
		if _, ok := p.remaining[name]; ok {
			return nil, nil, fmt.Errorf("duplicate Bonsai Hadamard weight %q", name)
		}
		p.remaining[name] = false
	}
	embedding := bonsaiNamespace + "model.embed_tokens"
	if !slices.Equal(m.Inverse, []string{embedding + ".weight"}) {
		return nil, nil, fmt.Errorf("Bonsai manifest must specify the inverse token embedding")
	}
	if _, ok := p.remaining[m.Inverse[0]]; ok {
		return nil, nil, fmt.Errorf("Bonsai embedding appears in both Hadamard manifests")
	}
	p.remaining[m.Inverse[0]] = true
	c := cfg.Text
	if err := p.packed(embedding, "token_embd.weight", c.Vocab, c.Hidden, bonsaiRowOrder{}); err != nil {
		return nil, nil, err
	}
	if err := p.packed(bonsaiNamespace+"lm_head", "output.weight", c.Vocab, c.Hidden, bonsaiRowOrder{}); err != nil {
		return nil, nil, err
	}
	if err := p.vector(bonsaiNamespace+"model.norm.weight", "output_norm.weight", c.Hidden, bonsaiRowOrder{}, false); err != nil {
		return nil, nil, err
	}
	for i := range c.Layers {
		if err := p.layer(c, i); err != nil {
			return nil, nil, err
		}
	}
	if len(p.modules) != 0 || len(p.remaining) != 0 {
		return nil, nil, fmt.Errorf("Bonsai manifest lists unrecognized or unused packed modules")
	}
	for name := range tensors {
		if !cfg.Components.Vision || !strings.HasPrefix(name, "vision_tower.") {
			return nil, nil, fmt.Errorf("unrecognized Bonsai checkpoint tensor %q", name)
		}
	}
	meta := bonsaiMetadata(dir, c, rotaryDim, m, p.forward, p.inverse)
	if err := writeTokenizer(dir, c.Vocab, c.BOS, c.EOS, c.Pad, meta); err != nil {
		return nil, nil, err
	}
	return p.output, meta, nil
}

func bonsaiMetadata(dir string, c bonsaiTextConfig, rotaryDim int, m bonsaiManifest, forward, inverse []string) map[string]gguf.MetaValue {
	widths := make([]gguf.MetaValue, len(m.Widths))
	for i, width := range m.Widths {
		widths[i] = gguf.MetaValue{Kind: "i32", Value: int32(width)}
	}
	signs := make([]gguf.MetaValue, len(m.Values))
	for i, sign := range m.Values {
		signs[i] = gguf.MetaValue{Kind: "i32", Value: int32(sign)}
	}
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
		"prism.hadamard.version":                  {Kind: "u32", Value: m.Version},
		"prism.hadamard.block_size":               {Kind: "u32", Value: m.Block},
		"prism.hadamard.transform":                {Kind: "str", Value: m.Transform},
		"prism.hadamard.axis":                     {Kind: "str", Value: m.Axis},
		"prism.hadamard.sign_mode":                {Kind: "str", Value: m.SignMode},
		"prism.hadamard.weight_names":             {Kind: "array", Value: forward},
		"prism.hadamard.inverse_weight_names":     {Kind: "array", Value: inverse},
		"prism.hadamard.sign_widths":              {Kind: "array", Value: widths},
		"prism.hadamard.sign_values":              {Kind: "array", Value: signs},
		"prism.hadamard.gdn_v_grouped":            {Kind: "bool", Value: m.Grouped},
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

// The Prism MLX code and GGUF Q2_0 both store consecutive 2-bit codes for
// scale*(q-1). Keep codes packed and duplicate the scale into two 64-value blocks.
func packBonsaiRow(dst, packed, scales, biases []byte) error {
	groups := len(scales) / 2
	if groups == 0 || len(scales) != 2*groups || len(biases) != len(scales) || len(packed) != 32*groups || len(dst) != 36*groups {
		return fmt.Errorf("inconsistent Bonsai packed row lengths")
	}
	for i := range groups {
		s := binary.LittleEndian.Uint16(scales[2*i:])
		b := binary.LittleEndian.Uint16(biases[2*i:])
		if s&0x7c00 == 0x7c00 || (s^b != 0x8000 && (s|b)&0x7fff != 0) {
			return fmt.Errorf("affine group %d cannot be represented exactly as Q2_0", i)
		}
		for half := range 2 {
			src, pos := 32*i+16*half, 36*i+18*half
			binary.LittleEndian.PutUint16(dst[pos:], s)
			copy(dst[pos+2:pos+18], packed[src:src+16])
		}
	}
	return nil
}
