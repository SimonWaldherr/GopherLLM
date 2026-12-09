//go:build darwin && cgo && metal

package engine

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

func TestQwen4PLEMetal(t *testing.T) {
	if !MetalAvailable() {
		t.Skipf("Metal unavailable: %s", MetalError())
	}
	for _, typ := range []GGMLType{GGMLTypeBF16, GGMLTypeQ4_K} {
		t.Run(typ.String(), func(t *testing.T) { testQwen4PLEMetal(t, typ) })
	}
}

func testQwen4PLEMetal(t *testing.T, typ GGMLType) {
	const dim, streams, heads = 512, 4, 16
	const wide, kernel, dilation, epsilon = dim * streams, 4, 3, 1e-5
	const steps, prefixLen = 22, 11
	rng := rand.New(rand.NewSource(22761))
	norm := func() []float32 {
		values := randomVec(rng, wide)
		for i := range values {
			values[i] = 1 + .25*values[i]
		}
		return values
	}
	p := qwen4PLEWeights{
		modelDim: dim, streams: streams, headsPerNGram: heads / 2,
		kernel: kernel, rowDim: dim / heads, rowBytes: 4 * (dim / heads),
		eos: 51, imageToken: 52, multipliers: []uint64{13, 7, 3},
		scale: .75, decodeRow: compressRowDecoder(GGMLTypeF32),
		normKey: norm(), normQuery: norm(), normConv: norm(), conv: randomVec(rng, wide*kernel),
	}
	for i := range heads {
		p.heads = append(p.heads, qwen4PLEHead{offset: uint64(i * 7), size: 7})
	}
	p.table = make([]byte, 0, heads*7*p.rowBytes)
	for _, value := range randomVec(rng, heads*7*p.rowDim) {
		p.table = binary.LittleEndian.AppendUint32(p.table, math.Float32bits(value))
	}
	rowBytes, _ := typ.DataSize(dim)
	keyBytes := wide * rowBytes
	weights := make([]byte, 0, (wide+dim)*rowBytes)
	for range wide + dim {
		row := randomVec(rng, dim)
		ScaleF32(row, .125)
		if typ == GGMLTypeQ4_K {
			weights = append(weights, QuantizeRowQ4K(row, dim)...)
		} else {
			for _, v := range row {
				weights = binary.LittleEndian.AppendUint16(weights, uint16(math.Float32bits(v)>>16))
			}
		}
	}
	path := filepath.Join(t.TempDir(), "projections.bin")
	if err := os.WriteFile(path, weights, 0600); err != nil {
		t.Fatal(err)
	}
	file, err := mmapfile.OpenMapped(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = file.Close() })
	data := file.Bytes()
	p.key = Weight{Raw: data[:keyBytes], Rows: wide, Cols: dim, Type: typ, fp32Input: true}
	p.value = Weight{Raw: data[keyBytes:], Rows: dim, Cols: dim, Type: typ, fp32Input: true}
	graph := new(qwen4ResidentGraph)
	key, value := graph.matrix(p.key), graph.matrix(p.value)
	t.Cleanup(func() {
		graph.close()
	})
	device := metalbackend.NewQwen4PLE(dim, streams, kernel, dilation, epsilon, p.normKey, p.normQuery, p.normConv, p.conv, key, value)
	if device == nil {
		t.Fatalf("could not prepare Metal Engram: %s", MetalError())
	}
	t.Cleanup(device.Close)

	residual := randomVec(rng, steps*wide)
	clear(residual[wide : 2*wide]) // Exactly zero query yields a gate of 1/2.
	embeddings, want := make([]float32, steps*dim), slices.Clone(residual)
	cpu := p.newCache(0)
	var scratch qwen4PLEScratch
	var prefix []float32
	for i := range steps {
		if i == prefixLen {
			prefix = slices.Clone(cpu.conv)
		}
		// Reset n-gram history once while keeping the convolution history.
		token := uint32(i + 100)
		if i == 7 {
			token = p.eos
		}
		p.step(want[i*wide:(i+1)*wide], token, &cpu, &scratch, epsilon)
		copy(embeddings[i*dim:], scratch.embedding)
	}
	for _, start := range []int{0, prefixLen} {
		var uploaded []float32
		if start != 0 {
			uploaded = prefix
		}
		got := slices.Clone(residual[start*wide:])
		if !device.Run(embeddings[start*dim:], got, start, uploaded) {
			t.Fatalf("Metal Engram failed at start %d: %s", start, MetalError())
		}
		for i, v := range got {
			j := start*wide + i
			expected := want[j]
			if diff := math.Abs(float64(v - expected)); math.IsNaN(diff) || diff > 2e-5*max(1, math.Abs(float64(expected))) {
				t.Fatalf("start %d, position %d, channel %d: Metal=%g CPU=%g (diff %g)", start, j/wide, j%wide, v, expected, diff)
			}
		}
	}
}
