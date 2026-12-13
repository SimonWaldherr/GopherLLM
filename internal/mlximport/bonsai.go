package mlximport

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
	Text       hybridTextConfig `json:"text_config"`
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
	if c.Text.ModelType != "qwen3_5_text" || c.Text.TieEmbeddings {
		return 0, fmt.Errorf("expected untied Bonsai qwen3_5_text decoder")
	}
	return validateHybrid(c.Text)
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
	p := hybridPlanner{planner: planner{source: tensors}, modules: map[string]bonsaiModule{}, remaining: map[string]bool{}, signs: signs, block: int(m.Block)}
	for _, module := range cfg.Modules {
		name := hybridNamespace + module.Path + ".weight"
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
	embedding := hybridNamespace + "model.embed_tokens"
	if !slices.Equal(m.Inverse, []string{embedding + ".weight"}) {
		return nil, nil, fmt.Errorf("Bonsai manifest must specify the inverse token embedding")
	}
	if _, ok := p.remaining[m.Inverse[0]]; ok {
		return nil, nil, fmt.Errorf("Bonsai embedding appears in both Hadamard manifests")
	}
	p.remaining[m.Inverse[0]] = true
	c := cfg.Text
	if err := p.decoder(c); err != nil {
		return nil, nil, err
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

func bonsaiMetadata(dir string, c hybridTextConfig, rotaryDim int, m bonsaiManifest, forward, inverse []string) map[string]gguf.MetaValue {
	widths := make([]gguf.MetaValue, len(m.Widths))
	for i, width := range m.Widths {
		widths[i] = gguf.MetaValue{Kind: "i32", Value: int32(width)}
	}
	signs := make([]gguf.MetaValue, len(m.Values))
	for i, sign := range m.Values {
		signs[i] = gguf.MetaValue{Kind: "i32", Value: int32(sign)}
	}
	meta := hybridMetadata(dir, c, rotaryDim)
	for key, value := range map[string]gguf.MetaValue{
		"prism.hadamard.version":              {Kind: "u32", Value: m.Version},
		"prism.hadamard.block_size":           {Kind: "u32", Value: m.Block},
		"prism.hadamard.transform":            {Kind: "str", Value: m.Transform},
		"prism.hadamard.axis":                 {Kind: "str", Value: m.Axis},
		"prism.hadamard.sign_mode":            {Kind: "str", Value: m.SignMode},
		"prism.hadamard.weight_names":         {Kind: "array", Value: forward},
		"prism.hadamard.inverse_weight_names": {Kind: "array", Value: inverse},
		"prism.hadamard.sign_widths":          {Kind: "array", Value: widths},
		"prism.hadamard.sign_values":          {Kind: "array", Value: signs},
		"prism.hadamard.gdn_v_grouped":        {Kind: "bool", Value: m.Grouped},
	} {
		meta[key] = value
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

func (p *hybridPlanner) packedBonsai(src, dst string, rows, cols int, order gdnRowOrder) error {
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
