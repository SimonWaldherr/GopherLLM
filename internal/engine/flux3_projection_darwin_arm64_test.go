//go:build darwin && arm64 && cgo

package engine

import (
	"context"
	"fmt"
	"math"
	"testing"
)

func TestFlux3PackedProjection(t *testing.T) {
	for _, shape := range [][3]int{{80, 259, 256}, {336, 259, 9216}} {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			tokens, rows, cols := shape[0], shape[1], shape[2]
			w := prefillBLASTestWeight(GGMLTypeQ8_0, rows, cols)
			input := benchFloatSlice(tokens * cols)
			output := make([]float32, tokens*rows+2)
			output[0], output[len(output)-1] = 123, 456
			got := output[1 : len(output)-1]
			for i := range got {
				got[i] = float32(math.NaN())
			}
			want := make([]float32, len(got))
			if err := qi21Project(t.Context(), w, input, want); err != nil {
				t.Fatal(err)
			}
			if ok, err := flux3PackedProject(t.Context(), w, input, got); !ok || err != nil {
				t.Fatalf("packed projection: used=%t err=%v", ok, err)
			}
			checkPrefillBLASOutput(t, [][]float32{got}, [][]float32{want})
			if output[0] != 123 || output[len(output)-1] != 456 {
				t.Fatal("projection wrote outside the output slab")
			}
			aliased := make([]float32, max(len(input), len(got)))
			if ok, err := flux3PackedProject(t.Context(), w, aliased[:len(input)], aliased[:len(got)]); ok || err != nil {
				t.Fatalf("overlapping inputs accepted: used=%t err=%v", ok, err)
			}
		})
	}
}

func BenchmarkFlux3PackedProjection(b *testing.B) {
	for _, shape := range [][3]int{{336, 18432, 3072}, {336, 3072, 9216}} {
		tokens, rows, cols := shape[0], shape[1], shape[2]
		weight := prefillBLASTestWeight(GGMLTypeQ8_0, rows, cols)
		input := benchFloatSlice(tokens * cols)
		output := make([]float32, tokens*rows)
		for _, path := range []struct {
			name string
			run  func(context.Context, Weight, []float32, []float32) error
		}{{"packed", qi21Project}, {"direct", flux3Project}} {
			b.Run(fmt.Sprintf("%dx%d/%s", rows, cols, path.name), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if err := path.run(b.Context(), weight, input, output); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
