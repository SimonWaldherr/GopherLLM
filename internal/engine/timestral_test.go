package engine

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestTimestralForecastMasksAndLongHorizon(t *testing.T) {
	cfg := timestralConfig{
		PatchSize: 2, Dim: 4, Heads: 1, Hidden: 8, ContextLength: 4, BlockSize: 2,
		Schedule: []string{"time_variate", "time"}, Quantiles: []float64{0.1, 0.5, 0.9},
		RopeTheta: 10000, RopeFraction: .5, Epsilon: 1e-6,
		TimeGate: "none", VariateGate: "none", MinimumScale: 1e-6,
		Covariates: true, AttendMissing: true, QuantileWidth: 2,
	}
	dir := writeTimestralFixture(t, cfg)
	m, err := OpenTimestral(dir)
	if err != nil {
		t.Fatal(err)
	}
	request := TimestralRequest{
		Context:          [][]float32{{-500, 7, float32(math.NaN()), 7, 42}, {-3, -3, -3, -3, -3}},
		PredictionLength: 9,
		ObservationMask:  [][]bool{{true, true, true, true, false}, {true, true, true, true, true}},
		PastCovariates:   [][]float32{{0, 1, 2, 3, 4}},
		KnownCovariates:  [][]float32{{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1}},
	}
	result, err := m.Forecast(context.Background(), request)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(result.QuantileLevels, cfg.Quantiles) || len(result.Quantiles) != 2 {
		t.Fatalf("unexpected result shape: %+v", result)
	}
	for i, median := range []float32{7, -3} {
		if len(result.Quantiles[i]) != 9 || len(result.Median[i]) != 9 {
			t.Fatalf("wrong horizon for row %d", i)
		}
		for step, q := range result.Quantiles[i] {
			if len(q) != 3 || !(q[0] < q[1] && q[1] < q[2]) || q[1] != median || result.Median[i][step] != median {
				t.Fatalf("row %d step %d: quantiles %v, median %v, want %v", i, step, q, result.Median[i][step], median)
			}
		}
	}
	request.ObservationMask[0] = nil
	if _, err := m.Forecast(context.Background(), request); err == nil {
		t.Fatal("wrong observation mask shape accepted")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.Forecast(ctx, request); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled forecast returned %v", err)
	}

	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte{2, 0, 0, 0, 0, 0, 0, 0, '{', '}'}, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenTimestral(dir); err == nil {
		t.Fatal("weights without required tensors accepted")
	}
}

func writeTimestralFixture(t *testing.T, cfg timestralConfig) string {
	t.Helper()
	header := make(map[string]any)
	var at int
	tensor := func(name string, shape ...int) {
		n := 4
		for _, d := range shape {
			n *= d
		}
		header[name] = map[string]any{"dtype": "F32", "shape": shape, "data_offsets": []int{at, at + n}}
		at += n
	}
	linear := func(name string, in, out int, bias bool) {
		tensor(name+".weight", out, in)
		if bias {
			tensor(name+".bias", out)
		}
	}
	residual := func(name string, in, hidden, out int, bias bool) {
		linear(name+".hidden_layer", in, hidden, bias)
		linear(name+".output_layer", hidden, out, bias)
		linear(name+".residual_layer", in, out, bias)
	}
	residual("representation.patch_proj", 4, 16, 4, true)
	residual("head.projection", 4, 16, 6, false)
	tensor("representation.forecast_query", 4)
	tensor("transformer.out_norm.scale", 4)
	for i, name := range []string{"transformer.layers.0", "transformer.layers.1"} {
		tensor(name+".mlp_norm.scale", 4)
		linear(name+".mlp.w12", 4, 16, false)
		linear(name+".mlp.w3", 8, 4, false)
		tensor(name+".attn_norms.0.scale", 4)
		linear(name+".attns.0.wQKV", 4, 12, false)
		linear(name+".attns.0.wO", 4, 4, false)
		if i == 0 {
			tensor(name+".attn_norms.1.scale", 4)
			linear(name+".attns.1.wQKV", 4, 12, false)
			linear(name+".attns.1.wO", 4, 4, false)
		}
	}
	encoded, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	file := make([]byte, 8+len(encoded)+at)
	binary.LittleEndian.PutUint64(file, uint64(len(encoded)))
	copy(file[8:], encoded)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), file, 0600); err != nil {
		t.Fatal(err)
	}
	conf, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), conf, 0600); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestTimestralAttentionFirewalls(t *testing.T) {
	l := timestralLayout{
		context: 2, encoder: 3, slots: 4,
		roles: []timestralRole{timestralTarget, timestralPast, timestralKnown},
		valid: [][]bool{{false, true, true}, {true, true, true}, {true, true, true}},
	}
	for _, tc := range []struct {
		got, want bool
		kind      string
	}{
		{l.timeKey(0, 0, 0), true, "missing encoder self"},
		{l.timeKey(0, 1, 0), false, "missing encoder key"},
		{l.timeKey(2, 0, 2), true, "known covariate lookahead"},
		{l.timeKey(1, 0, 2), false, "past covariate lookahead"},
		{l.timeKey(0, 0, 3), false, "encoder reads decoder"},
		{l.timeKey(0, 3, 2), false, "decoder reads horizon"},
		{l.timeKey(0, 3, 1), true, "decoder reads history"},
		{l.variateKey(2, 0, 2), true, "target reads known covariate"},
		{l.variateKey(2, 1, 0), false, "past covariate reads target"},
		{l.variateKey(2, 2, 1), false, "known covariate reads past covariate"},
	} {
		if tc.got != tc.want {
			t.Errorf("%s: got %v, want %v", tc.kind, tc.got, tc.want)
		}
	}
}

func TestTimestralQKVPacksWeightsAndBiases(t *testing.T) {
	const dim, heads = 12, 3
	w := timestralLinear{
		weight: make([]float32, 3*dim*dim),
		bias:   make([]float32, 3*dim),
		rows:   3 * dim,
	}
	for row := range w.rows {
		w.bias[row] = float32(row)
		for col := range dim {
			w.weight[row*dim+col] = float32(row*dim + col)
		}
	}
	w.packHeads(dim, heads)
	for part := range 3 {
		for head := range heads {
			for channel := range dim / heads {
				dst := part*dim + head*(dim/heads) + channel
				src := part*dim + channel*heads + head
				if got := w.bias[dst]; got != float32(src) {
					t.Fatalf("packed bias row %d = %g, source row %d", dst, got, src)
				}
				for col := range dim {
					if got := w.weight[dst*dim+col]; got != float32(src*dim+col) {
						t.Fatalf("packed weight row %d column %d = %g, source row %d", dst, col, got, src)
					}
				}
			}
		}
	}
}

// GOPHERLLM_TIMESTRAL_MODEL points to an official model directory and
// GOPHERLLM_TIMESTRAL_REFERENCE to the forecasts produced by upstream PyTorch.
func TestTimestralOfficialCheckpoint(t *testing.T) {
	modelDir := os.Getenv("GOPHERLLM_TIMESTRAL_MODEL")
	refDir := os.Getenv("GOPHERLLM_TIMESTRAL_REFERENCE")
	size := os.Getenv("GOPHERLLM_TIMESTRAL_SIZE")
	if modelDir == "" || refDir == "" || size == "" {
		t.Skip("set GOPHERLLM_TIMESTRAL_MODEL, GOPHERLLM_TIMESTRAL_REFERENCE and GOPHERLLM_TIMESTRAL_SIZE")
	}
	m, err := OpenTimestral(modelDir)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"base", "numeric", "category", "long", "long-numeric"} {
		t.Run(name, func(t *testing.T) {
			ref, err := os.ReadFile(filepath.Join(refDir, "reference-"+size+"-"+name+".json"))
			if (name == "long" || name == "long-numeric") && errors.Is(err, os.ErrNotExist) {
				t.Skip("optional long-horizon reference is absent")
			}
			if err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(filepath.Join(refDir, "request-"+name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			var want TimestralForecast
			if err := json.Unmarshal(ref, &want); err != nil {
				t.Fatal(err)
			}
			got, err := m.Forecast(context.Background(), readTimestralReferenceRequest(t, raw))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got.QuantileLevels, want.QuantileLevels) || len(got.Quantiles) != len(want.Quantiles) {
				t.Fatal("unexpected quantile levels or target count")
			}
			var maxError float64
			for i, series := range got.Quantiles {
				if len(series) != len(want.Quantiles[i]) {
					t.Fatalf("row %d: different horizon", i)
				}
				for j, step := range series {
					for k, value := range step {
						expected := float64(want.Quantiles[i][j][k])
						delta := math.Abs(float64(value) - expected)
						maxError = max(maxError, delta)
						if delta > 5e-4+1e-4*math.Abs(expected) || (k > 0 && value < step[k-1]) {
							t.Fatalf("row %d step %d quantile %d: got %.9f, want %.9f (delta %.9f)", i, j, k, value, expected, delta)
						}
					}
				}
			}
			t.Logf("%s %s maximum absolute quantile error %.9g", size, name, maxError)
		})
	}
}

func readTimestralReferenceRequest(t *testing.T, raw []byte) TimestralRequest {
	t.Helper()
	var in struct {
		Context          [][]*float64 `json:"context"`
		Past             [][]*float64 `json:"past_covariates"`
		Known            [][]*float64 `json:"known_covariates"`
		CategoricalPast  [][]*float64 `json:"categorical_past_covariates"`
		CategoricalKnown [][]*float64 `json:"categorical_known_covariates"`
		ObservationMask  [][]bool     `json:"observation_mask"`
		PredictionLength int          `json:"prediction_length"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		t.Fatal(err)
	}
	return TimestralRequest{
		Context: timestralReferenceRows[float32](in.Context), PastCovariates: timestralReferenceRows[float32](in.Past),
		KnownCovariates: timestralReferenceRows[float32](in.Known), ObservationMask: in.ObservationMask,
		PredictionLength:           in.PredictionLength,
		CategoricalPastCovariates:  timestralReferenceRows[float64](in.CategoricalPast),
		CategoricalKnownCovariates: timestralReferenceRows[float64](in.CategoricalKnown),
	}
}

func timestralReferenceRows[T float32 | float64](data [][]*float64) [][]T {
	out := make([][]T, len(data))
	for i, row := range data {
		out[i] = make([]T, len(row))
		for j, v := range row {
			if v == nil {
				out[i][j] = T(math.NaN())
			} else {
				out[i][j] = T(*v)
			}
		}
	}
	return out
}
