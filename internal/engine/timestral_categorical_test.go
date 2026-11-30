package engine

import (
	"math"
	"slices"
	"testing"
)

func TestTimestralCategoricalTargetEncoding(t *testing.T) {
	model := TimestralModel{config: timestralConfig{ContextLength: 4}}
	const first, second = 16777216, 16777217
	req := TimestralRequest{
		Context:                    [][]float32{{float32(math.NaN()), 10, 20, 30, 40, 50}},
		ObservationMask:            [][]bool{{false, true, true, false, true, true}},
		PastCovariates:             [][]float32{{1, 2, 3, 4, 5, 6}},
		CategoricalPastCovariates:  [][]float64{{math.NaN(), 4, first, second, math.NaN(), second}},
		CategoricalKnownCovariates: [][]float64{{math.NaN(), 4, first, second, math.NaN(), second, 100, math.NaN(), first, second}},
	}
	out := model.encodeCategorical(req)
	if !slices.Equal(out.PastCovariates[0], req.PastCovariates[0]) {
		t.Fatal("numeric covariate changed")
	}
	want := []float32{float32(math.NaN()), 32.5, 26.25, 102.5 / 3, 36.25, 102.5 / 3, 32.5, 36.25, 26.25, 102.5 / 3}
	check := func(got, expected []float32) {
		t.Helper()
		if !slices.EqualFunc(got, expected, func(a, b float32) bool {
			return a == b || math.IsNaN(float64(a)) && math.IsNaN(float64(b))
		}) {
			t.Errorf("encoded categories = %v, want %v", got, expected)
		}
	}
	check(out.PastCovariates[1], want[:6])
	check(out.KnownCovariates[0], want)
}

func TestTimestralCategoricalMultipleTargetsUseRawCodes(t *testing.T) {
	model := TimestralModel{config: timestralConfig{ContextLength: 4}}
	out := model.encodeCategorical(TimestralRequest{
		Context:                   [][]float32{{12, 14}, {100, 110}},
		CategoricalPastCovariates: [][]float64{{2, math.NaN()}},
	})
	got := out.PastCovariates[0]
	if got[0] != 2 || !math.IsNaN(float64(got[1])) {
		t.Fatalf("got %v, want [2 NaN]", got)
	}
}
