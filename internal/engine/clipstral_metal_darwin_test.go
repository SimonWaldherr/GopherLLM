//go:build darwin && cgo && metal

package engine

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

func TestClipstralMetalSegmentedAttention(t *testing.T) {
	if !MetalAvailable() {
		t.Skip("Metal unavailable")
	}
	c := clipstralTowerConfig{dim: 256, heads: 2, headDim: 128, hidden: 256, layers: 2, eps: 1e-5, theta: 10000}
	for _, kind := range []GGMLType{GGMLTypeBF16, GGMLTypeQ8_0} {
		t.Run(kind.String(), func(t *testing.T) {
			var raw []byte
			row := make([]float32, c.dim)
			for i := range c.dim {
				for j := range row {
					row[j] = 0.001 * float32((3*i+7*j)%17-8)
				}
				row[i] += 0.4
				if kind == GGMLTypeQ8_0 {
					raw = append(raw, QuantizeRowQ8_0(row, c.dim)...)
				} else {
					for _, value := range row {
						raw = binary.LittleEndian.AppendUint16(raw, uint16(math.Float32bits(value)>>16))
					}
				}
			}
			path := filepath.Join(t.TempDir(), "matrix")
			if err := os.WriteFile(path, raw, 0o600); err != nil {
				t.Fatal(err)
			}
			mapping, err := mmapfile.OpenMapped(path)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = mapping.Close() })
			matrix := Weight{Raw: mapping.Bytes(), Type: kind, Rows: c.dim, Cols: c.dim}
			norm := make([]float32, c.dim)
			for i := range norm {
				norm[i] = 0.8 + 0.002*float32(i)
			}
			b := clipstralBlock{norm: norm, ffnNorm: norm, q: matrix, k: matrix, v: matrix, o: matrix, gate: matrix, up: matrix, down: matrix}
			cpu := clipstralTower{config: c, blocks: []clipstralBlock{b, b}}
			gpu, err := newClipstralMetal(c, false, func(int) ([7]Weight, []float32) {
				return [7]Weight{b.q, b.k, b.v, b.o, b.gate, b.up, b.down}, flattenClipstralVectors(b.norm, b.ffnNorm)
			})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(gpu.close)
			const n = 136 // Complete query tiles plus a partial key tile.
			s := new(clipstralScratch)
			var input clipstralBatch
			input.resize(2*n, c.dim)
			for i := range input.rows {
				for j := range input.rows[i] {
					input.rows[i][j] = float32((j*(i+3)+i*i)%71-35)*0.07 + float32(i)/9
				}
			}
			original := append([]float32(nil), input.flat...)
			want := append([]float32(nil), original...)
			rope := s.prepareRoPE(n, c.headDim, c.theta, 4)
			for i := range 2 {
				var local clipstralBatch
				local.resize(n, c.dim)
				copy(local.flat, want[i*n*c.dim:(i+1)*n*c.dim])
				if err := cpu.forward(t.Context(), s, &local, rope, false); err != nil {
					t.Fatal(err)
				}
				copy(want[i*n*c.dim:(i+1)*n*c.dim], local.flat)
			}
			if ok, err := gpu.forwardSegmented(t.Context(), c, &input, rope, n, false); err != nil || !ok {
				t.Fatalf("Metal segmented forward used %v: %v", ok, err)
			}
			for i, v := range input.flat {
				if !finite32(v) || abs32(v-want[i]) > 5e-5 {
					t.Fatalf("position %d channel %d: Metal %.8f CPU %.8f", i/c.dim, i%c.dim, v, want[i])
				}
			}
			t.Setenv("GOPHERLLM_METAL_ENCODER_FFN_CHUNK", "37")
			for _, variant := range []struct{ registers, headMajor string }{{"0", "0"}, {"1", "0"}, {"0", "1"}, {"1", "1"}} {
				t.Setenv("GOPHERLLM_METAL_ENCODER_QUERY_REGISTERS", variant.registers)
				t.Setenv("GOPHERLLM_METAL_ENCODER_HEAD_MAJOR", variant.headMajor)
				copy(input.flat, original)
				if ok, err := gpu.forwardSegmented(t.Context(), c, &input, rope, n, false); err != nil || !ok {
					t.Fatalf("chunked segmented forward with %+v = %v, %v", variant, ok, err)
				}
				for i, v := range input.flat {
					if !finite32(v) || abs32(v-want[i]) > 5e-5 {
						t.Fatalf("%+v, chunked position %d channel %d: Metal %.8f CPU %.8f", variant, i/c.dim, i%c.dim, v, want[i])
					}
				}
			}
			copy(input.flat, original)
			copy(want, original)
			ends := []uint32{1, 29, 2 * n}
			first := 0
			for _, end := range ends {
				n := int(end) - first
				var local clipstralBatch
				local.resize(n, c.dim)
				copy(local.flat, want[first*c.dim:int(end)*c.dim])
				if err := cpu.forward(t.Context(), s, &local, s.prepareRoPE(n, c.headDim, c.theta, 0), true); err != nil {
					t.Fatal(err)
				}
				copy(want[(int(end)-1)*c.dim:int(end)*c.dim], local.rows[n-1])
				first = int(end)
			}
			rope = s.prepareRoPE(2*n-int(ends[1]), c.headDim, c.theta, 0)
			if ok, err := gpu.forwardPacked(t.Context(), c, &input, rope, ends); !ok || err != nil {
				t.Fatalf("Metal packed forward used %v: %v", ok, err)
			}
			for i, v := range input.flat {
				if !finite32(v) || abs32(v-want[i]) > 5e-5 {
					t.Fatalf("packed position %d channel %d: Metal %.8f CPU %.8f", i/c.dim, i%c.dim, v, want[i])
				}
			}

			// Reuse the same graph with a long single sequence and a
			// partial query tile after writing the packed position map.
			lastStart := int(ends[1])
			var single clipstralBatch
			single.resize(2*n-lastStart, c.dim)
			copy(single.flat, original[lastStart*c.dim:])
			if ok, err := gpu.forward(t.Context(), c, &single, rope, true); !ok || err != nil {
				t.Fatalf("Metal single forward used %v: %v", ok, err)
			}
			for i, v := range single.flat {
				expected := want[lastStart*c.dim+i]
				if !finite32(v) || abs32(v-expected) > 5e-5 {
					t.Fatalf("single position %d channel %d: Metal %.8f CPU %.8f", i/c.dim, i%c.dim, v, expected)
				}
			}
		})
	}
}

func TestClipstralMetalTemporalChunked(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	const dim, width, height, count = 256, 7, 7, 3
	const rows = width * height * count
	c := clipstralTowerConfig{dim: dim, hidden: dim, heads: 2, headDim: 128, layers: 2, eps: 1e-5, theta: 10000}
	for _, kind := range []GGMLType{GGMLTypeBF16, GGMLTypeQ8_0} {
		t.Run(kind.String(), func(t *testing.T) {
			var raw []byte
			row := make([]float32, dim)
			for i := range dim {
				for j := range row {
					row[j] = 0.003 * float32((7*i+11*j)%19-9)
				}
				row[i] += 0.23
				if kind == GGMLTypeQ8_0 {
					raw = append(raw, QuantizeRowQ8_0(row, dim)...)
				} else {
					for _, value := range row {
						raw = binary.LittleEndian.AppendUint16(raw, uint16(math.Float32bits(value)>>16))
					}
				}
			}
			path := filepath.Join(t.TempDir(), "temporal-matrix")
			if err := os.WriteFile(path, raw, 0o600); err != nil {
				t.Fatal(err)
			}
			mapping, err := mmapfile.OpenMapped(path)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = mapping.Close() })
			w := Weight{Raw: mapping.Bytes(), Type: kind, Rows: dim, Cols: dim}
			norm, bias := make([]float32, dim), make([]float32, dim)
			for i := range norm {
				norm[i] = 0.75 + 0.004*float32(i)
				bias[i] = 0.01 * float32(i%7-3)
			}
			a := clipstralAffine{w: w, bias: bias}
			block := clipstralTemporalBlock{norm1: norm, bias1: bias, norm2: norm, bias2: bias, q: a, k: a, v: a, o: a, up: a, down: a}
			cpu := clipstralTemporal{config: c, blocks: []clipstralTemporalBlock{block, block}, norm: norm, bias: bias}
			gpu := cpu
			gpu.metal, err = newClipstralMetal(c, true, func(int) ([7]Weight, []float32) {
				return [7]Weight{w, w, w, w, {}, w, w}, flattenClipstralVectors(norm, bias, norm, bias, bias, bias, bias, bias, bias, bias)
			})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(gpu.metal.close)
			if got := gpu.metal.maxRows(c, true); got < 21904 {
				t.Fatalf("affine row capacity %d does not cover a 16-frame 1036-pixel clip", got)
			}
			var input, want clipstralBatch
			input.resize(rows, dim)
			want.resize(rows, dim)
			original := make([]float32, len(input.flat))
			for i := range original {
				original[i] = 0.025 * float32((i*3+i/129*7)%89-42)
			}
			copy(want.flat, original)
			if err := cpu.forward(t.Context(), new(clipstralScratch), &want, height, width); err != nil {
				t.Fatal(err)
			}
			for _, variant := range []struct{ chunk, registers, headMajor string }{
				{"0", "0", "0"}, {"37", "0", "0"}, {"0", "1", "0"}, {"37", "1", "0"}, {"37", "0", "1"}, {"37", "1", "1"},
			} {
				t.Setenv("GOPHERLLM_METAL_ENCODER_FFN_CHUNK", variant.chunk)
				t.Setenv("GOPHERLLM_METAL_ENCODER_QUERY_REGISTERS", variant.registers)
				t.Setenv("GOPHERLLM_METAL_ENCODER_HEAD_MAJOR", variant.headMajor)
				copy(input.flat, original)
				s := new(clipstralScratch)
				rope := s.temporalRoPE(rows, height, width, c)
				ok, err := gpu.metal.forward(t.Context(), c, &input, rope, false)
				if !ok || err != nil {
					t.Fatalf("%+v: Metal forward = %v, %v", variant, ok, err)
				}
				gpu.normalize(&input)
				for i, value := range input.flat {
					if !finite32(value) || abs32(value-want.flat[i]) > 1e-4 {
						t.Fatalf("%+v, row %d channel %d: Metal %.8f CPU %.8f", variant, i/dim, i%dim, value, want.flat[i])
					}
				}
			}
		})
	}
}
