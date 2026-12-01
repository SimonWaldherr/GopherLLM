//go:build darwin && cgo && metal

package metal

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/numeric"
)

func TestQ2_0HadamardSwiGLU(t *testing.T) {
	if !Available() {
		t.Skip(LastError())
	}
	for _, block := range []int{512, 1024, 2048, 4096} {
		t.Run(fmt.Sprint(block), func(t *testing.T) {
			rng := rand.New(rand.NewSource(int64(block)))
			dim, hidden := block, block
			if block == 1024 {
				dim *= 2 // Cover multiple blocks, with different signs in each.
			}
			const rows = 19
			makeSigns := func(width int) ([]float32, *HadamardSigns) {
				t.Helper()
				s := make([]float32, width)
				for i := range s {
					s[i] = float32(2*rng.Intn(2) - 1)
				}
				h := PrepareHadamardSigns(s, block)
				if h == nil {
					t.Fatal("prepare signs:", LastError())
				}
				t.Cleanup(func() { ReleaseHadamardSigns(h) })
				return s, h
			}
			makeWeight := func(rows, cols int) ([]byte, *Weight) {
				t.Helper()
				raw := make([]byte, rows*(cols/64*18))
				_, _ = rng.Read(raw)
				for i := 0; i < len(raw); i += 18 {
					binary.LittleEndian.PutUint16(raw[i:], 0x2400|uint16(i/18%2)<<15)
				}
				w := PrepareQ2_0(raw, rows, cols, false)
				if w == nil {
					t.Fatal("prepare Q2_0:", LastError())
				}
				t.Cleanup(func() { Release(w) })
				return raw, w
			}
			inputSigns, inputGPU := makeSigns(dim)
			hiddenSigns, hiddenGPU := makeSigns(hidden)
			gateRaw, gate := makeWeight(hidden, dim)
			upRaw, up := makeWeight(hidden, dim)
			downRaw, down := makeWeight(rows, hidden)
			batches := []int{1}
			if block == 1024 {
				batches = append(batches, 5)
			}
			for _, batch := range batches {
				x, out := make([]float32, batch*dim), make([]float32, batch*rows)
				for i := range x {
					x[i] = float32(rng.Intn(33)-16) / 16
				}
				if !MatvecQ2_0SwiGLU(gate, up, down, inputGPU, hiddenGPU, x, out, batch) {
					t.Fatal("Hadamard SwiGLU declined:", LastError())
				}
				for pos := range batch {
					rotatedInput := referenceHadamard(x[pos*dim:(pos+1)*dim], inputSigns, block)
					a := referenceQ2_0(gateRaw, rotatedInput, hidden)
					b := referenceQ2_0(upRaw, rotatedInput, hidden)
					for i, g := range a {
						a[i] = (g / float32(1+math.Exp(-float64(g)))) * b[i]
					}
					ref := referenceQ2_0(downRaw, referenceHadamard(a, hiddenSigns, block), rows)
					for i, want := range ref {
						got := out[pos*rows+i]
						err := math.Abs(float64(got - want))
						if math.IsNaN(err) || err > 1e-4*math.Max(1, math.Abs(float64(want))) {
							t.Fatalf("batch %d position %d output %d: Metal=%g, reference=%g", batch, pos, i, got, want)
						}
					}
				}
			}
			if MatvecQ2_0SwiGLU(gate, up, down, nil, hiddenGPU, nil, nil, 1) {
				t.Fatal("accepted a missing input transform")
			}
		})
	}
}

func referenceHadamard(input, signs []float32, block int) []float32 {
	out := make([]float32, len(input))
	for i := range out {
		out[i] = input[i] * signs[i]
	}
	for offset := 0; offset < len(out); offset += block {
		for stride := 1; stride < block; stride *= 2 {
			for j := 0; j < block; j += 2 * stride {
				for k := 0; k < stride; k++ {
					left := offset + j + k
					a, b := out[left], out[left+stride]
					out[left], out[left+stride] = a+b, a-b
				}
			}
		}
	}
	scale := float32(1 / math.Sqrt(float64(block)))
	for i := range out {
		out[i] *= scale
	}
	return out
}

func referenceQ2_0(data []byte, x []float32, rows int) []float32 {
	numBlocks := len(x) / 64
	out := make([]float32, rows)
	for row := range out {
		for block := range numBlocks {
			offset := (row*numBlocks + block) * 18
			d := numeric.F16ToF32(binary.LittleEndian.Uint16(data[offset:]))
			var sum float32
			for i := range 64 {
				b := data[offset+2+i/4]
				code := (b >> (2 * (i % 4))) & 3
				sum += float32(int(code)-1) * x[block*64+i]
			}
			out[row] += d * sum
		}
	}
	return out
}
