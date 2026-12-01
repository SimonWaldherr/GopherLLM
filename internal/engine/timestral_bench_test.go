package engine

import (
	"context"
	"math"
	"os"
	"testing"
)

func BenchmarkTimestralForecast(b *testing.B) {
	dir := os.Getenv("GOPHERLLM_TIMESTRAL_MODEL")
	if dir == "" {
		b.Skip("set GOPHERLLM_TIMESTRAL_MODEL to an official Timestral checkpoint directory")
	}
	model, err := OpenTimestral(dir)
	if err != nil {
		b.Fatal(err)
	}
	for _, workload := range []struct {
		name       string
		history    int
		horizon    int
		covariates bool
	}{
		{name: "univariate-256", history: 256, horizon: 48},
		{name: "covariates-8192", history: 8192, horizon: 96, covariates: true},
	} {
		b.Run(workload.name, func(b *testing.B) {
			series := func(length int, period float64) []float32 {
				row := make([]float32, length)
				for i := range row {
					row[i] = float32(math.Sin(float64(i)/period) + 2)
				}
				return row
			}
			req := TimestralRequest{
				Context:          [][]float32{series(workload.history, 12)},
				PredictionLength: workload.horizon,
			}
			if workload.covariates {
				req.PastCovariates = [][]float32{series(workload.history, 9)}
				req.KnownCovariates = [][]float32{series(workload.history+workload.horizon, 8)}
			}
			ctx := context.Background()
			b.ReportAllocs()
			for b.Loop() {
				if _, err := model.Forecast(ctx, req); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
