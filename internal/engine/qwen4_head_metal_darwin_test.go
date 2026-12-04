//go:build darwin && cgo && metal

package engine

import (
	"math"
	"math/rand"
	"os"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

const qwen4HeadWidth = 2048

func qwen4HeadFixture(t testing.TB, real bool) (*metalbackend.Weight, int) {
	t.Helper()
	if !MetalAvailable() {
		t.Skipf("Metal is unavailable: %s", MetalError())
	}
	if !real {
		// Avoid repeating rows so the final partial workgroup is exercised
		// with different data from the earlier workgroups.
		const rows = 517
		rowBytes, _ := GGMLTypeQ6_K.DataSize(qwen4HeadWidth)
		raw := make([]byte, 0, rows*rowBytes)
		rng := rand.New(rand.NewSource(27621))
		for range rows {
			raw = append(raw, randomQ6KRow(rng, qwen4HeadWidth)...)
		}
		w := metalbackend.PrepareQ6K(raw, rows, qwen4HeadWidth, false)
		if w == nil {
			t.Fatalf("prepare Q6_K head: %s", MetalError())
		}
		t.Cleanup(func() { metalbackend.Release(w) })
		return w, rows
	}
	path := os.Getenv("GOPHERLLM_QWEN4_HEAD_GGUF")
	if path == "" {
		t.Skip("set GOPHERLLM_QWEN4_HEAD_GGUF to the complete first Qwen4 GGUF shard")
	}
	mapped, err := mmapfile.OpenMapped(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mapped.Close() })
	gguf, err := ParseGGUFQuiet(mapped.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	info, ok := indexTensors(gguf)["output.weight"]
	if !ok || info.DType != GGMLTypeQ6_K || len(info.Dims) != 2 || info.Dims[0] != qwen4HeadWidth ||
		info.Dims[1] != 248320 {
		t.Fatalf("expected the Qwen4 Q6_K head, found %s %v", info.DType, info.Dims)
	}
	size, err := compressionTensorSize(info)
	if err != nil {
		t.Fatal(err)
	}
	raw, offset := tensorContainer(mapped.Bytes(), gguf.DataOffset, info)
	if !compressionRangeValid(raw, offset, 0, size) {
		t.Fatal("Qwen4 Q6_K head is incomplete")
	}
	rows := int(info.Dims[1])
	w := metalbackend.PrepareQ6K(raw[offset:offset+size], rows, qwen4HeadWidth, true)
	if w == nil {
		t.Fatalf("prepare mapped Qwen4 Q6_K head: %s", MetalError())
	}
	t.Cleanup(func() { metalbackend.Release(w) })
	return w, rows
}

func TestQwen4MetalHeadProjection(t *testing.T) {
	for _, tc := range []struct {
		name string
		real bool
	}{{"partial workgroup", false}, {"published Q6_K", true}} {
		t.Run(tc.name, func(t *testing.T) {
			w, rows := qwen4HeadFixture(t, tc.real)
			want, got := make([]float32, rows), make([]float32, rows)
			for seed := range 3 {
				x := metalQ6ProjectionInputs(1, qwen4HeadWidth, seed+3)
				if _, ok := metalbackend.Qwen4HeadProject(w, x, want, false); !ok {
					t.Fatalf("baseline projection: %s", MetalError())
				}
				if _, ok := metalbackend.Qwen4HeadProject(w, x, got, true); !ok {
					t.Fatalf("candidate projection: %s", MetalError())
				}
				var maxAbs float64
				wantWinner, gotWinner := 0, 0
				for i, v := range got {
					diff := math.Abs(float64(v - want[i]))
					maxAbs = max(maxAbs, diff)
					if !finite32(v) || diff > 2e-4*max(1, math.Abs(float64(want[i]))) {
						t.Fatalf("input %d logit %d: candidate=%g baseline=%g diff=%g", seed, i, v, want[i], diff)
					}
					if want[i] > want[wantWinner] {
						wantWinner = i
					}
					if v > got[gotWinner] {
						gotWinner = i
					}
				}
				if gotWinner != wantWinner {
					t.Fatalf("input %d: candidate chose %d, baseline chose %d", seed, gotWinner, wantWinner)
				}
				t.Logf("input %d argmax %d, max absolute difference %.6g", seed, gotWinner, maxAbs)
			}
		})
	}
}

func BenchmarkQwen4MetalHeadProjection(b *testing.B) {
	w, rows := qwen4HeadFixture(b, true)
	x := metalQ6ProjectionInputs(1, qwen4HeadWidth, 13)
	out := make([]float32, rows)
	for _, tc := range []struct {
		name      string
		candidate bool
	}{{"Baseline", false}, {"Contiguous", true}} {
		b.Run(tc.name, func(b *testing.B) {
			for range 3 {
				if _, ok := metalbackend.Qwen4HeadProject(w, x, out, tc.candidate); !ok {
					b.Fatalf("warm-up vocabulary projection: %s", MetalError())
				}
			}
			var gpuSeconds float64
			for b.Loop() {
				seconds, ok := metalbackend.Qwen4HeadProject(w, x, out, tc.candidate)
				if !ok {
					b.Fatalf("vocabulary projection: %s", MetalError())
				}
				gpuSeconds += seconds
			}
			if gpuSeconds > 0 {
				b.ReportMetric(1e9*gpuSeconds/float64(b.N), "gpu-ns/op")
			}
		})
	}
}
