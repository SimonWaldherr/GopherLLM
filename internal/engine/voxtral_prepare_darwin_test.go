//go:build darwin && cgo

package engine

import (
	"math/rand"
	"slices"
	"testing"
)

func TestVoxtralWeightExpansionMatchesSerialRows(t *testing.T) {
	setPerformanceThreads(t, 3)
	const rows, cols = 97, 512
	for _, quant := range []GGMLType{GGMLTypeQ4_K, GGMLTypeQ6_K} {
		t.Run(quant.String(), func(t *testing.T) {
			rng := rand.New(rand.NewSource(11))
			w := Weight{Rows: rows, Cols: cols, Type: quant}
			for range rows {
				if quant == GGMLTypeQ4_K {
					w.Raw = append(w.Raw, randomQ4KRow(rng, cols)...)
				} else {
					w.Raw = append(w.Raw, randomQ6KRow(rng, cols)...)
				}
			}
			output := make([]float32, rows*cols)
			task := voxtralWeightExpansion{ctx: t.Context(), weight: w, output: output}
			parallelRowsBatchedTask(rows, &task)
			var want []float32
			for row := range rows {
				w.RowInto(row, cols, &want)
				if !slices.Equal(output[row*cols:(row+1)*cols], want) {
					t.Fatalf("expanded row %d differs from serial conversion", row)
				}
			}
		})
	}
}
