//go:build darwin && cgo && metal

package engine

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func qwen4HCMetalFixture(tb testing.TB, dim int, downType, upType GGMLType, inject bool) (qwen4HC, *metalbackend.Qwen4HC, []float32, []float32) {
	tb.Helper()
	if !MetalAvailable() {
		tb.Skipf("Metal unavailable: %s", MetalError())
	}
	const streams, rank = 4, 256
	wide := dim * streams
	rng := rand.New(rand.NewSource(44173))
	packed := func(rows, cols int, typ GGMLType) Weight {
		var quantize func([]float32, int) []byte
		switch typ {
		case GGMLTypeQ8_0:
			quantize = QuantizeRowQ8_0
		case GGMLTypeQ4_K:
			quantize = QuantizeRowQ4K
		case GGMLTypeQ6_K:
			quantize = QuantizeRowQ6K
		default:
			tb.Fatalf("unexpected test quantization %s", typ)
		}
		rowBytes, _ := typ.DataSize(cols)
		raw := make([]byte, 0, rows*rowBytes)
		row := make([]float32, cols)
		for range rows {
			for i := range row {
				row[i] = (rng.Float32() - 0.5) * 0.14
			}
			raw = append(raw, quantize(row, cols)...)
		}
		return Weight{Raw: raw, Rows: rows, Cols: cols, Type: typ, fp32Input: true}
	}
	downRows := rank
	if inject {
		downRows += streams
	}
	down, up := packed(downRows, wide, downType), packed(wide, rank, upType)
	norm, residual, update := make([]float32, wide), make([]float32, wide), make([]float32, dim)
	for i := range norm {
		norm[i] = 0.65 + float32(i/dim)*0.2 + 0.03*rng.Float32()
		residual[i] = (rng.Float32() - 0.5) * float32(1+i/dim)
	}
	for i := range update {
		update[i] = (rng.Float32() - 0.5) * 0.5
	}
	prepare := func(w Weight) metalbackend.Qwen4GraphWeight {
		var gpu *metalbackend.Weight
		switch w.Type {
		case GGMLTypeQ4_K:
			gpu = metalbackend.PrepareQ4K(w.Raw, w.Rows, w.Cols, false)
		case GGMLTypeQ6_K:
			gpu = metalbackend.PrepareQ6K(w.Raw, w.Rows, w.Cols, false)
		case GGMLTypeQ8_0:
			gpu = metalbackend.PrepareQ8_0(w.Raw, w.Rows, w.Cols, false)
		}
		if gpu == nil {
			tb.Fatalf("prepare %s projection: %s", w.Type, MetalError())
		}
		tb.Cleanup(func() { metalbackend.Release(gpu) })
		return metalbackend.Qwen4GraphWeight{Weight: gpu, Type: uint32(w.Type)}
	}
	hc := metalbackend.NewQwen4HC(dim, streams, 1e-6, norm, prepare(down), prepare(up))
	if hc == nil {
		tb.Fatalf("prepare Qwen4 HC: %s", MetalError())
	}
	tb.Cleanup(hc.Close)
	cpu := qwen4HC{up: up, norm: norm}
	if inject {
		cpu.cat = down
	} else {
		cpu.down = down
		update = nil
	}
	return cpu, hc, residual, update
}

func TestQwen4MetalHC(t *testing.T) {
	tests := []struct {
		name     string
		down, up GGMLType
		inject   bool
		dim      int
	}{
		{name: "Q8 down and Q6 up", down: GGMLTypeQ8_0, up: GGMLTypeQ6_K, inject: true},
		{name: "Q8 mixer", down: GGMLTypeQ8_0, up: GGMLTypeQ8_0},
		{name: "Q4 attention and FFN", down: GGMLTypeQ4_K, up: GGMLTypeQ4_K, inject: true},
		{name: "Q4 output mixer", down: GGMLTypeQ4_K, up: GGMLTypeQ4_K},
		{name: "Q6 down and Q4 up", down: GGMLTypeQ6_K, up: GGMLTypeQ4_K, inject: true},
		// At model width each SIMD group visits 32 K-quant blocks per row.
		{name: "Q4 full width", down: GGMLTypeQ4_K, up: GGMLTypeQ4_K, inject: true, dim: 2048},
		{name: "Q6 full width", down: GGMLTypeQ6_K, up: GGMLTypeQ4_K, inject: true, dim: 2048},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			const streams, rank = 4, 256
			dim := max(tc.dim, 128)
			cpu, metal, input, update := qwen4HCMetalFixture(t, dim, tc.down, tc.up, tc.inject)
			s := qwen4Scratch{residual: slices.Clone(input)}
			qwen4HCMix(&cpu, Config{Dim: dim, RMSNormEps: 1e-6}, streams, rank, &s)
			if tc.inject {
				qwen4HCScatter(s.residual, update, s.inject)
			}
			gotResidual, gotMixed := slices.Clone(input), make([]float32, dim)
			if _, ok := metal.Step(gotResidual, gotMixed, update); !ok {
				t.Fatalf("Metal HC failed: %s", MetalError())
			}
			check := func(name string, got, want []float32) {
				t.Helper()
				for i, v := range got {
					diff := math.Abs(float64(v - want[i]))
					if math.IsNaN(diff) || diff > 4e-5*max(1, math.Abs(float64(want[i]))) {
						t.Fatalf("%s[%d]: Metal %g CPU %g (diff %g)", name, i, v, want[i], diff)
					}
				}
			}
			check("mixed", gotMixed, s.mixed)
			check("residual", gotResidual, s.residual)
			if !tc.inject && !slices.Equal(gotResidual, input) {
				t.Fatal("output mixer changed its input")
			}
		})
	}
}

func BenchmarkQwen4MetalHC(b *testing.B) {
	b.Run("Q8 down and Q6 up", func(b *testing.B) {
		benchmarkQwen4MetalHC(b, GGMLTypeQ8_0, GGMLTypeQ6_K)
	})
	b.Run("Q4 down and Q4 up", func(b *testing.B) {
		benchmarkQwen4MetalHC(b, GGMLTypeQ4_K, GGMLTypeQ4_K)
	})
}

func benchmarkQwen4MetalHC(b *testing.B, down, up GGMLType) {
	const dim, streams, rank = 2048, 4, 256
	cpu, metal, input, update := qwen4HCMetalFixture(b, dim, down, up, true)
	c := Config{Dim: dim, RMSNormEps: 1e-6}
	b.Run("CPU", func(b *testing.B) {
		s := qwen4Scratch{residual: slices.Clone(input)}
		qwen4HCMix(&cpu, c, streams, rank, &s)
		b.ReportAllocs()
		for b.Loop() {
			copy(s.residual, input)
			qwen4HCMix(&cpu, c, streams, rank, &s)
			qwen4HCScatter(s.residual, update, s.inject)
		}
	})
	b.Run("Metal", func(b *testing.B) {
		residual, mixed := slices.Clone(input), make([]float32, dim)
		if _, ok := metal.Step(residual, mixed, update); !ok {
			b.Fatalf("warm-up Metal HC: %s", MetalError())
		}
		var gpuSeconds float64
		b.ReportAllocs()
		for b.Loop() {
			copy(residual, input)
			seconds, ok := metal.Step(residual, mixed, update)
			if !ok {
				b.Fatalf("Metal HC: %s", MetalError())
			}
			gpuSeconds += seconds
		}
		if gpuSeconds > 0 {
			b.ReportMetric(1e9*gpuSeconds/float64(b.N), "gpu-ns/op")
		}
	})
}
