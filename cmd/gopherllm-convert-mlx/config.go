package main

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
	RopeParameters  *hfconfig.RoPE       `json:"rope_parameters"`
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
	if q.Mode != "affine" || q.Bits != 4 || (q.Group != 32 && q.Group != 64 && q.Group != 128) {
		return fmt.Errorf("unsupported MLX quantization: mode %q, %d bits, group %d (expected affine 4-bit, group 32, 64 or 128)", q.Mode, q.Bits, q.Group)
	}
	return nil
}

func readModelConfig(raw []byte) (modelConfig, error) {
	var cfg modelConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("config.json: %w", err)
	}
	if cfg.ModelType != "qwen3" && cfg.ModelType != "llama" {
		return cfg, fmt.Errorf("unsupported MLX model_type %q (expected dense qwen3 or llama)", cfg.ModelType)
	}
	if cfg.Quantization == nil {
		cfg.Quantization = cfg.QuantizationCfg
	} else if cfg.QuantizationCfg != nil && *cfg.Quantization != *cfg.QuantizationCfg {
		return cfg, fmt.Errorf("quantization and quantization_config disagree")
	}
	if cfg.Quantization == nil {
		return cfg, fmt.Errorf("config.json does not specify MLX affine quantization")
	}
	if cfg.SlidingWindow || cfg.AttentionBias || cfg.MLPBias ||
		(cfg.HiddenAct != "" && cfg.HiddenAct != "silu" && cfg.HiddenAct != "swish") ||
		(cfg.PartialRoPE != 0 && cfg.PartialRoPE != 1) {
		return cfg, fmt.Errorf("expected full attention, full rotary dimensions, bias-free projections and SiLU")
	}
	if cfg.ModelType == "qwen3" && (cfg.RopeScaling != nil || cfg.RopeParameters != nil) {
		return cfg, fmt.Errorf("expected unscaled RoPE for qwen3")
	}
	if cfg.RopeParameters != nil {
		cfg.RopeScaling = cfg.RopeParameters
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
	return cfg.RopeScaling.FrequencyFactors(cfg.HeadDim, cfg.RopeTheta)
}

func (cfg modelConfig) metadata(dir string) (map[string]gguf.MetaValue, error) {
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
	if err := writeTokenizer(dir, cfg.Vocab, cfg.BOS, cfg.EOS, cfg.Pad, meta); err != nil {
		return nil, err
	}
	return meta, nil
}
