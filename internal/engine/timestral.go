package engine

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
)

// TimestralRequest forecasts the rows of one series jointly. Context and
// past covariates have T values per row. Known covariates extend through the
// forecast horizon. NaN marks a missing value in any numeric input row.
type TimestralRequest struct {
	Context                    [][]float32 `json:"context"`
	PredictionLength           int         `json:"prediction_length"`
	ObservationMask            [][]bool    `json:"observation_mask,omitempty"`
	PastCovariates             [][]float32 `json:"past_covariates,omitempty"`
	KnownCovariates            [][]float32 `json:"known_covariates,omitempty"`
	CategoricalPastCovariates  [][]float64 `json:"categorical_past_covariates,omitempty"`
	CategoricalKnownCovariates [][]float64 `json:"categorical_known_covariates,omitempty"`
}

// TimestralForecast contains target rows, time steps, and quantiles in that order.
type TimestralForecast struct {
	QuantileLevels []float64     `json:"quantile_levels"`
	Quantiles      [][][]float32 `json:"quantiles"`
	Median         [][]float32   `json:"median"`
}

// TimestralModel owns the weights of a native CPU time-series forecaster.
// A loaded model can be reused by independent forecast calls.
type TimestralModel struct {
	config      timestralConfig
	patch, head timestralResidual
	query, norm []float32
	layers      []timestralLayer
	median      int
}

type timestralConfig struct {
	PatchSize      int       `json:"patch_size"`
	Dim            int       `json:"d_model"`
	Heads          int       `json:"num_heads"`
	Hidden         int       `json:"mlp_hidden_dim"`
	Schedule       []string  `json:"block_schedule"`
	Quantiles      []float64 `json:"quantile_knots"`
	BlockSize      int       `json:"block_size"`
	ContextLength  int       `json:"context_length"`
	RopeTheta      float64   `json:"rope_theta"`
	RopeFraction   float64   `json:"rope_partial_factor"`
	Epsilon        float32   `json:"norm_eps"`
	AttentionBias  bool      `json:"attn_bias"`
	MLPBias        bool      `json:"mlp_bias"`
	TimeGate       string    `json:"time_attn_gate"`
	VariateGate    string    `json:"variate_attn_gate"`
	MinimumScale   float32   `json:"minimum_scale"`
	Asinh          bool      `json:"use_asinh"`
	GlobalScale    bool      `json:"stabilize_with_global"`
	Covariates     bool      `json:"covariate_enabled"`
	SplitAttention bool      `json:"split_context_horizon_attn"`
	AttendMissing  bool      `json:"attend_missing_patches"`
	QuantileWidth  float32   `json:"quantile_width_factor"`
}

func (c timestralConfig) validate() error {
	if c.PatchSize < 1 || c.PatchSize > 256 || c.Dim < 2 || c.Dim > 8192 ||
		c.Heads < 1 || c.Dim%c.Heads != 0 || c.Hidden < 1 || c.Hidden > 32768 ||
		len(c.Schedule) == 0 || len(c.Schedule) > 128 || c.BlockSize < 1 || c.BlockSize > 256 ||
		c.ContextLength < c.PatchSize || c.ContextLength > 32768 || c.ContextLength%c.PatchSize != 0 {
		return fmt.Errorf("timestral: invalid checkpoint dimensions")
	}
	head := c.Dim / c.Heads
	rope := int(float64(head) * c.RopeFraction)
	if head%2 != 0 || rope < 2 || rope > head || rope%2 != 0 || c.RopeTheta <= 0 ||
		c.Epsilon <= 0 || c.MinimumScale <= 0 || c.QuantileWidth <= 0 || c.GlobalScale {
		return fmt.Errorf("timestral: invalid or unsupported RoPE or normalization configuration")
	}
	for i, kind := range c.Schedule {
		if len(timestralAxes(kind)) == 0 {
			return fmt.Errorf("timestral: layer %d has unknown schedule %q", i, kind)
		}
	}
	for _, gate := range []string{c.TimeGate, c.VariateGate} {
		if gate != "none" && gate != "sdpa_sigmoid" {
			return fmt.Errorf("timestral: unsupported attention gate %q", gate)
		}
	}
	if len(c.Quantiles) == 0 || len(c.Quantiles) > 101 || !slices.Contains(c.Quantiles, 0.5) {
		return fmt.Errorf("timestral: invalid quantile knots")
	}
	for i, p := range c.Quantiles {
		if p <= 0 || p >= 1 || (i > 0 && p <= c.Quantiles[i-1]) || math.Abs(p+c.Quantiles[len(c.Quantiles)-1-i]-1) > 1e-9 {
			return fmt.Errorf("timestral: quantile knots must be increasing and symmetric about 0.5")
		}
	}
	return nil
}

func timestralAxes(kind string) []bool {
	switch kind {
	case "time":
		return []bool{true}
	case "variate":
		return []bool{false}
	case "time_variate":
		return []bool{true, false}
	case "variate_time":
		return []bool{false, true}
	}
	return nil
}

func (c timestralConfig) supportsKnownCovariates() bool {
	var timeCount int
	var variateAfterTime bool
	for _, kind := range c.Schedule {
		for _, time := range timestralAxes(kind) {
			if time {
				timeCount++
			} else if timeCount > 0 {
				variateAfterTime = true
			}
		}
	}
	return timeCount >= 2 && variateAfterTime
}

// OpenTimestral loads Mistral's config.json and model.safetensors from dir.
func OpenTimestral(dir string) (*TimestralModel, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("timestral: opening config: %w", err)
	}
	cfg := timestralConfig{
		RopeTheta: 10000, RopeFraction: 0.5, Epsilon: 1e-6,
		TimeGate: "sdpa_sigmoid", VariateGate: "sdpa_sigmoid", MinimumScale: 1e-6,
		Asinh: true, Covariates: true, SplitAttention: true, AttendMissing: true, QuantileWidth: 2,
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("timestral: parsing config: %w", err)
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	mapped, err := OpenMmap(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("timestral: opening weights: %w", err)
	}
	defer mapped.Close()
	tensors, err := ParseSafetensors(mapped.Bytes())
	if err != nil {
		return nil, fmt.Errorf("timestral: parsing weights: %w", err)
	}
	return loadTimestral(cfg, tensors)
}

type timestralLinear struct {
	weight []float32
	bias   []float32
	rows   int
}

type timestralResidual struct {
	hidden, output, skip timestralLinear
}

type timestralAttention struct {
	time           bool
	norm           []float32
	qkv, out, gate timestralLinear
}

type timestralLayer struct {
	attentions []timestralAttention
	norm       []float32
	up, down   timestralLinear
}

type timestralTensorLoader struct {
	tensors *SafetensorsFile
	err     error
}

func (l *timestralTensorLoader) tensor(name string, shape ...int) []float32 {
	if l.err != nil {
		return nil
	}
	info, ok := l.tensors.Tensors[name]
	if !ok {
		l.err = fmt.Errorf("timestral: missing tensor %s", name)
		return nil
	}
	if !slices.Equal(info.Shape, shape) {
		l.err = fmt.Errorf("timestral: tensor %s shape %v, want %v", name, info.Shape, shape)
		return nil
	}
	v, err := l.tensors.F32(name)
	if err != nil {
		l.err = fmt.Errorf("timestral: %w", err)
	}
	return v
}

func (l *timestralTensorLoader) linear(name string, in, out int, bias bool) timestralLinear {
	result := timestralLinear{weight: l.tensor(name+".weight", out, in), rows: out}
	if bias {
		result.bias = l.tensor(name+".bias", out)
	}
	return result
}

func (l *timestralTensorLoader) residual(name string, in, hidden, out int, bias bool) timestralResidual {
	return timestralResidual{
		hidden: l.linear(name+".hidden_layer", in, hidden, bias),
		output: l.linear(name+".output_layer", hidden, out, bias),
		skip:   l.linear(name+".residual_layer", in, out, bias),
	}
}

func loadTimestral(c timestralConfig, tensors *SafetensorsFile) (*TimestralModel, error) {
	l := timestralTensorLoader{tensors: tensors}
	d, hidden := c.Dim, c.Hidden
	m := &TimestralModel{
		config: c,
		patch:  l.residual("representation.patch_proj", 2*c.PatchSize, 4*d, d, true),
		head:   l.residual("head.projection", d, 4*d, c.PatchSize*len(c.Quantiles), false),
		query:  l.tensor("representation.forecast_query", d),
		norm:   l.tensor("transformer.out_norm.scale", d),
		median: slices.Index(c.Quantiles, 0.5),
		layers: make([]timestralLayer, len(c.Schedule)),
	}
	for i, kind := range c.Schedule {
		name := fmt.Sprintf("transformer.layers.%d", i)
		layer := &m.layers[i]
		layer.norm = l.tensor(name+".mlp_norm.scale", d)
		layer.up = l.linear(name+".mlp.w12", d, 2*hidden, c.MLPBias)
		layer.down = l.linear(name+".mlp.w3", hidden, d, c.MLPBias)
		for j, time := range timestralAxes(kind) {
			prefix := fmt.Sprintf("%s.attns.%d", name, j)
			a := timestralAttention{
				time: time,
				norm: l.tensor(fmt.Sprintf("%s.attn_norms.%d.scale", name, j), d),
				qkv:  l.linear(prefix+".wQKV", d, 3*d, c.AttentionBias),
				out:  l.linear(prefix+".wO", d, d, c.AttentionBias),
			}
			gate := c.VariateGate
			if time {
				gate = c.TimeGate
			}
			if gate == "sdpa_sigmoid" {
				a.gate = l.linear(prefix+"._gate", d, d, c.AttentionBias)
			}
			if l.err == nil {
				a.qkv.packHeads(d, c.Heads)
			}
			layer.attentions = append(layer.attentions, a)
		}
	}
	if l.err != nil {
		return nil, l.err
	}
	return m, nil
}
