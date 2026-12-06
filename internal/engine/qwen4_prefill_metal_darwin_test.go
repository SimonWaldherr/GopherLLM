//go:build darwin && cgo && metal

package engine

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

func qwen4PrefillMetalFixture(t testing.TB) ([3]Weight, [3]metalbackend.Qwen4GraphWeight) {
	t.Helper()
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	const cols = 256
	var cpu [3]Weight
	var gpu [3]metalbackend.Qwen4GraphWeight
	rng := rand.New(rand.NewSource(425318))
	storage := make([]byte, 32)
	var ends [4]int
	ends[0] = len(storage)
	for i, rows := range [...]int{768, 8, 256} {
		typ, quantize := GGMLTypeQ8_0, QuantizeRowQ8_0
		if i == 0 {
			typ, quantize = GGMLTypeQ5_K, QuantizeRowQ5K
		}
		row := make([]float32, cols)
		for range rows {
			for j := range row {
				row[j] = .15 * (rng.Float32() - .5)
			}
			storage = append(storage, quantize(row, cols)...)
		}
		ends[i+1] = len(storage)
		cpu[i] = Weight{Rows: rows, Cols: cols, Type: typ, fp32Input: true}
	}
	path := filepath.Join(t.TempDir(), "projections")
	if err := os.WriteFile(path, storage, 0600); err != nil {
		t.Fatal(err)
	}
	mapping, err := mmapfile.OpenMapped(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mapping.Close() })
	for i := range cpu {
		w := &cpu[i]
		w.Raw = mapping.Bytes()[ends[i]:ends[i+1]]
		var handle *metalbackend.Weight
		if w.Type == GGMLTypeQ5_K {
			handle = metalbackend.PrepareQ5K(w.Raw, w.Rows, w.Cols, true)
		} else {
			handle = metalbackend.PrepareQ8_0(w.Raw, w.Rows, w.Cols, true)
		}
		if handle == nil {
			t.Fatal("prepare borrowed prefill projection:", MetalError())
		}
		t.Cleanup(func() { metalbackend.Release(handle) })
		gpu[i] = metalbackend.Qwen4GraphWeight{Weight: handle, Type: uint32(w.Type)}
	}
	return cpu, gpu
}

func TestQwen4MetalPrefillProjectionGroups(t *testing.T) {
	cpu, gpu := qwen4PrefillMetalFixture(t)
	check := func(got, want []float32) {
		t.Helper()
		for i, value := range got {
			if !finite32(value) || math.Abs(float64(value-want[i])) > 4e-5*max(1, math.Abs(float64(want[i]))) {
				t.Fatalf("projection[%d]: GPU=%g CPU=%g", i, value, want[i])
			}
		}
	}
	for _, batch := range []int{2, 4, 5, 16} {
		input := randomExpertInput(batch*256, int64(82954+batch))
		qkv, beta := make([]float32, batch*768), make([]float32, batch*8)
		if !metalbackend.Qwen4PrefillInputs(gpu[0], gpu[1], input, qkv, beta, batch) {
			t.Fatal("input projection group:", MetalError())
		}
		for row := range batch {
			var want []float32
			cpu[0].MatvecInto(input[row*256:(row+1)*256], &want)
			check(qkv[row*768:(row+1)*768], want)
			cpu[1].MatvecInto(input[row*256:(row+1)*256], &want)
			check(beta[row*8:(row+1)*8], want)
		}
		// Only the prefix of each consumed QKV row contains DeltaNet output.
		// NaNs in the remainder detect incorrect contiguous-slab assumptions.
		for row := range batch {
			copy(qkv[row*768:row*768+256], input[row*256:(row+1)*256])
			for i := row*768 + 256; i < (row+1)*768; i++ {
				qkv[i] = float32(math.NaN())
			}
		}
		out := make([]float32, batch*256)
		if !metalbackend.Qwen4PrefillOutput(gpu[2], qkv, 768, out, batch) {
			t.Fatal("strided output projection:", MetalError())
		}
		for row := range batch {
			var want []float32
			cpu[2].MatvecInto(input[row*256:(row+1)*256], &want)
			check(out[row*256:(row+1)*256], want)
		}
	}
}

func TestQwen4MetalPrefillRejectsInvalidBuffers(t *testing.T) {
	_, gpu := qwen4PrefillMetalFixture(t)
	input := make([]float32, 4*256)
	qkv, beta, out := slices.Repeat([]float32{91}, 4*768), slices.Repeat([]float32{92}, 4*8), slices.Repeat([]float32{93}, 4*256)
	for _, batch := range []int{0, 1, 17} {
		if metalbackend.Qwen4PrefillInputs(gpu[0], gpu[1], input, qkv, beta, batch) ||
			metalbackend.Qwen4PrefillOutput(gpu[2], input, 256, out, batch) {
			t.Fatal("invalid batch was accepted")
		}
	}
	if metalbackend.Qwen4PrefillInputs(gpu[0], gpu[1], input, qkv[:len(qkv)-1], beta, 4) ||
		metalbackend.Qwen4PrefillOutput(gpu[2], input[:len(input)-1], 256, out, 4) ||
		metalbackend.Qwen4PrefillOutput(gpu[2], input, 255, out, 4) {
		t.Fatal("invalid input/output shape was accepted")
	}
	wrong := gpu[0]
	wrong.Type = uint32(GGMLTypeQ8_0)
	if metalbackend.Qwen4PrefillInputs(wrong, gpu[1], input, qkv, beta, 4) {
		t.Fatal("mismatched quantized row layout was accepted")
	}
	for _, values := range []struct {
		data []float32
		want float32
	}{{qkv, 91}, {beta, 92}, {out, 93}} {
		for _, v := range values.data {
			if v != values.want {
				t.Fatal("rejected submission modified output")
			}
		}
	}
}
