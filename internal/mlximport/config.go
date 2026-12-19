package mlximport

import (
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/hfconfig"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/hftokenizer"
)

type modelConfig struct {
	Architectures   []string             `json:"architectures"`
	LayerTypes      []string             `json:"layer_types"`
	LocalTheta      float32              `json:"rope_local_base_freq"`
	TextConfig      *modelConfig         `json:"text_config"`
	Window          int                  `json:"sliding_window"`
	ModelType       string               `json:"model_type"`
	Hidden          int                  `json:"hidden_size"`
	Intermediate    int                  `json:"intermediate_size"`
	Layers          int                  `json:"num_hidden_layers"`
	Heads           int                  `json:"num_attention_heads"`
	KVHeads         int                  `json:"num_key_value_heads"`
	HeadDim         int                  `json:"head_dim"`
	Vocab           int                  `json:"vocab_size"`
	Context         int                  `json:"max_position_embeddings"`
	Epsilon         float32              `json:"rms_norm_eps"`
	RopeTheta       float64              `json:"rope_theta"`
	RopeScaling     *hfconfig.RoPE       `json:"rope_scaling"`
	RopeParameters  *ropeParameters      `json:"rope_parameters"`
	PartialRoPE     float64              `json:"partial_rotary_factor"`
	HiddenAct       string               `json:"hidden_act"`
	SlidingWindow   bool                 `json:"use_sliding_window"`
	AttentionBias   bool                 `json:"attention_bias"`
	MLPBias         bool                 `json:"mlp_bias"`
	TieEmbeddings   bool                 `json:"tie_word_embeddings"`
	BOS             *uint32              `json:"bos_token_id"`
	EOS             hftokenizer.TokenIDs `json:"eos_token_id"`
	Pad             *uint32              `json:"pad_token_id"`
	Quantization    *quantization        `json:"quantization"`
	QuantizationCfg *quantization        `json:"quantization_config"`
}

// Devstral stores its rotary schedule inside the text decoder config.
type ropeParameters struct {
	hfconfig.RoPE
	BetaFast    float32 `json:"beta_fast"`
	BetaSlow    float32 `json:"beta_slow"`
	Temperature float32 `json:"llama_4_scaling_beta"`
	MScale      float32 `json:"mscale"`
	MScaleAll   float32 `json:"mscale_all_dim"`
}

type quantization struct {
	Bits  int
	Group int
	Mode  string
}

func (q *quantization) UnmarshalJSON(b []byte) error {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(b, &fields); err != nil {
		return err
	}
	for key, value := range fields {
		var dst any
		switch key {
		case "bits":
			dst = &q.Bits
		case "group_size":
			dst = &q.Group
		case "mode":
			dst = &q.Mode
		default:
			return fmt.Errorf("unsupported MLX quantization field %q (per-module overrides are unsupported)", key)
		}
		if err := json.Unmarshal(value, dst); err != nil {
			return fmt.Errorf("quantization %s: %w", key, err)
		}
	}
	if q.Mode == "" {
		q.Mode = "affine"
	}
	if q.Mode != "affine" || (q.Bits != 4 && q.Bits != 8) || (q.Group != 32 && q.Group != 64 && q.Group != 128) {
		return fmt.Errorf("unsupported MLX quantization: mode %q, %d bits, group %d (expected affine 4- or 8-bit, group 32, 64 or 128)", q.Mode, q.Bits, q.Group)
	}
	return nil
}

func readModelConfig(raw []byte) (modelConfig, error) {
	var cfg modelConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("config.json: %w", err)
	}
	switch cfg.ModelType {
	case "qwen2", "qwen3", "llama", "mistral":
	case "mistral3":
		if cfg.TextConfig == nil || cfg.TextConfig.ModelType != "ministral3" {
			return cfg, fmt.Errorf("expected a ministral3 text decoder")
		}
		text := *cfg.TextConfig
		if text.Quantization != nil || text.QuantizationCfg != nil || cfg.TieEmbeddings || text.TieEmbeddings {
			return cfg, fmt.Errorf("expected top-level quantization and untied mistral3 embeddings")
		}
		text.ModelType, text.Quantization, text.QuantizationCfg = cfg.ModelType, cfg.Quantization, cfg.QuantizationCfg
		if cfg.BOS != nil {
			text.BOS = cfg.BOS
		}
		if cfg.EOS != nil {
			text.EOS = cfg.EOS
		}
		if cfg.Pad != nil {
			text.Pad = cfg.Pad
		}
		cfg = text
		r := cfg.RopeParameters
		if cfg.RopeScaling != nil || r == nil || r.Type != "yarn" || (r.OldType != "" && r.OldType != r.Type) ||
			r.Factor < 1 || r.Factor > math.MaxFloat32 ||
			r.OldLength <= 0 || r.OldLength > cfg.Context || r.BetaFast <= r.BetaSlow || r.BetaSlow <= 0 ||
			r.MScale != 1 || r.MScaleAll != 1 || r.Temperature < 0 {
			return cfg, fmt.Errorf("unsupported mistral3 YaRN parameters")
		}
	default:
		return cfg, fmt.Errorf("unsupported MLX model_type %q", cfg.ModelType)
	}
	if cfg.Quantization == nil {
		cfg.Quantization = cfg.QuantizationCfg
	} else if cfg.QuantizationCfg != nil && *cfg.Quantization != *cfg.QuantizationCfg {
		return cfg, fmt.Errorf("quantization and quantization_config disagree")
	}
	if cfg.Quantization == nil {
		return cfg, fmt.Errorf("config.json does not specify MLX affine quantization")
	}
	// Relic declares qwen3 for its tensors, but uses an explicit hybrid
	// schedule and distinct local rotary frequencies.
	relic := cfg.ModelType == "qwen3" && len(cfg.Architectures) == 1 && cfg.Architectures[0] == "Y2kSwaForCausalLM"
	if relic {
		if !cfg.SlidingWindow || cfg.Window <= 0 || cfg.Window > cfg.Context || cfg.LocalTheta <= 0 || len(cfg.LayerTypes) != cfg.Layers {
			return cfg, fmt.Errorf("invalid Relic sliding attention configuration")
		}
		for _, kind := range cfg.LayerTypes {
			if kind != "sliding_attention" && kind != "full_attention" {
				return cfg, fmt.Errorf("unsupported Relic layer type %q", kind)
			}
		}
	}
	mistral := cfg.ModelType == "mistral" || cfg.ModelType == "mistral3"
	if (cfg.SlidingWindow && !relic) || (mistral && cfg.Window != 0) || (cfg.AttentionBias && cfg.ModelType != "qwen2") || cfg.MLPBias ||
		(cfg.HiddenAct != "" && cfg.HiddenAct != "silu" && cfg.HiddenAct != "swish") ||
		(cfg.PartialRoPE != 0 && cfg.PartialRoPE != 1) {
		return cfg, fmt.Errorf("expected full attention, full rotary dimensions, bias-free projections and SiLU")
	}
	if cfg.ModelType == "qwen3" && (cfg.RopeScaling != nil || cfg.RopeParameters != nil) {
		return cfg, fmt.Errorf("expected unscaled RoPE for qwen3")
	}
	if cfg.RopeParameters != nil {
		cfg.RopeScaling = &cfg.RopeParameters.RoPE
	}
	if rope := cfg.RopeScaling; rope != nil {
		if rope.PartialFactor != 0 && rope.PartialFactor != 1 {
			return cfg, fmt.Errorf("partial RoPE is unsupported")
		}
		if rope.Theta != 0 {
			cfg.RopeTheta = rope.Theta
		}
	}
	if cfg.HeadDim == 0 && cfg.Heads > 0 && cfg.Hidden%cfg.Heads == 0 {
		cfg.HeadDim = cfg.Hidden / cfg.Heads
	}
	if cfg.KVHeads == 0 {
		cfg.KVHeads = cfg.Heads
	}
	for _, value := range []int{cfg.Hidden, cfg.Intermediate, cfg.Layers, cfg.Vocab, cfg.Context, cfg.Heads, cfg.KVHeads, cfg.HeadDim} {
		if value <= 0 || uint64(value) > math.MaxUint32 {
			return cfg, fmt.Errorf("missing or invalid model dimensions")
		}
	}
	if cfg.Heads%cfg.KVHeads != 0 || cfg.HeadDim%2 != 0 || cfg.Heads > math.MaxInt/cfg.HeadDim ||
		uint64(cfg.Heads)*uint64(cfg.HeadDim) > math.MaxUint32 {
		return cfg, fmt.Errorf("invalid model attention dimensions")
	}
	if cfg.RopeTheta <= 0 || cfg.RopeTheta > math.MaxFloat32 || float32(cfg.RopeTheta) == 0 ||
		cfg.Epsilon <= 0 || math.IsInf(float64(cfg.Epsilon), 0) {
		return cfg, fmt.Errorf("missing or invalid RoPE frequency base or RMSNorm epsilon")
	}
	return cfg, nil
}

func (cfg modelConfig) ropeFactors() ([]byte, error) {
	if cfg.ModelType == "mistral3" {
		return nil, nil // GopherLLM derives YaRN frequencies from GGUF metadata.
	}
	return cfg.RopeScaling.FrequencyFactors(cfg.HeadDim, cfg.RopeTheta)
}

func (cfg modelConfig) metadata(dir string) (map[string]gguf.MetaValue, error) {
	if cfg.ModelType == "qwen3" && cfg.SlidingWindow {
		cfg.ModelType = "aion"
	}
	meta := map[string]gguf.MetaValue{
		"general.architecture": {Kind: "str", Value: cfg.ModelType},
		"general.name":         {Kind: "str", Value: filepath.Base(filepath.Clean(dir))},
		cfg.ModelType + ".attention.layer_norm_rms_epsilon": {Kind: "f32", Value: cfg.Epsilon},
		cfg.ModelType + ".rope.freq_base":                   {Kind: "f32", Value: float32(cfg.RopeTheta)},
	}
	for key, value := range map[string]int{
		"context_length": cfg.Context, "embedding_length": cfg.Hidden, "feed_forward_length": cfg.Intermediate,
		"block_count": cfg.Layers, "vocab_size": cfg.Vocab,
		"attention.head_count": cfg.Heads, "attention.head_count_kv": cfg.KVHeads,
		"attention.key_length": cfg.HeadDim, "attention.value_length": cfg.HeadDim, "rope.dimension_count": cfg.HeadDim,
	} {
		meta[cfg.ModelType+"."+key] = gguf.MetaValue{Kind: "u32", Value: uint32(value)}
	}
	if cfg.ModelType == "mistral3" {
		r := cfg.RopeParameters
		meta["mistral3.rope.scaling.type"] = gguf.MetaValue{Kind: "str", Value: "yarn"}
		meta["mistral3.rope.scaling.factor"] = gguf.MetaValue{Kind: "f32", Value: float32(r.Factor)}
		meta["mistral3.rope.scaling.original_context_length"] = gguf.MetaValue{Kind: "u32", Value: uint32(r.OldLength)}
		meta["mistral3.rope.scaling.yarn_beta_fast"] = gguf.MetaValue{Kind: "f32", Value: r.BetaFast}
		meta["mistral3.rope.scaling.yarn_beta_slow"] = gguf.MetaValue{Kind: "f32", Value: r.BetaSlow}
		meta["mistral3.attention.temperature_scale"] = gguf.MetaValue{Kind: "f32", Value: r.Temperature}
	}
	if cfg.ModelType == "aion" {
		local := make([]bool, cfg.Layers)
		for i, kind := range cfg.LayerTypes {
			local[i] = kind == "sliding_attention"
		}
		meta["aion.attention.sliding_window"] = gguf.MetaValue{Kind: "u32", Value: uint32(cfg.Window)}
		meta["aion.attention.sliding_window_pattern"] = gguf.MetaValue{Kind: "array", Value: local}
		meta["aion.rope.freq_base_swa"] = gguf.MetaValue{Kind: "f32", Value: cfg.LocalTheta}
	}
	if err := writeTokenizer(dir, cfg.Vocab, cfg.BOS, cfg.EOS, cfg.Pad, meta); err != nil {
		return nil, err
	}
	return meta, nil
}
