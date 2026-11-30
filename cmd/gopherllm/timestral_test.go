package main

import (
	"math"
	"strings"
	"testing"
)

func TestDecodeTimestralRequest(t *testing.T) {
	request, err := decodeTimestralRequest(strings.NewReader(`{
		"context":[[0,null,2],[4,5,6]],
		"observation_mask":[[true,false,true],[true,true,false]],
		"prediction_length":2,
		"past_covariates":[[3,null,8]],
		"known_covariates":[[1,2,3,4,5]],
		"categorical_past_covariates":[[16777217,null,16777216]]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if request.PredictionLength != 2 || len(request.Context) != 2 ||
		request.Context[0][0] != 0 || !math.IsNaN(float64(request.Context[0][1])) ||
		request.ObservationMask[1][2] || !math.IsNaN(float64(request.PastCovariates[0][1])) ||
		request.KnownCovariates[0][4] != 5 || request.CategoricalPastCovariates[0][0] != 16777217 ||
		!math.IsNaN(request.CategoricalPastCovariates[0][1]) {
		t.Fatalf("unexpected Timestral request %+v", request)
	}
}

func TestDecodeTimestralRequestRejectsInvalidJSON(t *testing.T) {
	for _, input := range []string{
		`{"context":[[1]],"prediction_length":0}`,
		`{"context":[[1]],"prediction_length":1,"unexpected":true}`,
		`{"context":[[1]],"prediction_length":1} {}`,
	} {
		if _, err := decodeTimestralRequest(strings.NewReader(input)); err == nil {
			t.Errorf("accepted invalid Timestral request %s", input)
		}
	}
}
