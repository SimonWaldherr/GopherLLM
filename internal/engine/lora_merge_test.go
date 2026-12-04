package engine

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

const loraTestWeight = "blk.0.attn_output.weight"

func TestMergeLoRAFloatTensors(t *testing.T) {
	for _, dtype := range []GGMLType{GGMLTypeF32, GGMLTypeF16, GGMLTypeBF16} {
		t.Run(dtype.String(), func(t *testing.T) {
			dir := t.TempDir()
			base, adapter, out := loraFixturePaths(dir)
			baseWeights := []float32{2, 5, -2, 1, 4, 0}
			raw := loraFixtureFloatData(t, dtype, baseWeights)
			writeLoRAMergeBase(t, base, dtype, 3, 2, raw)
			writeLoRAMergeAdapter(t, adapter, 3, 2, 2, 1,
				[]float32{1, 0, 2, -1, 3, 1},
				[]float32{2, -1, 0, 0},
			)
			if err := MergeLoRA(t.Context(), base, adapter, out); err != nil {
				t.Fatal(err)
			}
			before, oldData := readLoRAMergeFixture(t, base)
			after, newData := readLoRAMergeFixture(t, out)
			if !reflect.DeepEqual(before.Metadata, after.Metadata) {
				t.Fatal("model metadata changed")
			}
			for i, old := range before.Tensors {
				now := after.Tensors[i]
				if old.Name != now.Name || old.DType != now.DType || !slices.Equal(old.Dims, now.Dims) {
					t.Fatalf("tensor descriptor changed: old=%+v new=%+v", old, now)
				}
			}
			want := loraFixtureFloatData(t, dtype, []float32{3.5, 3.5, -.5, 1, 4, 0})
			if got := loraFixtureTensor(t, after, newData, loraTestWeight); !bytes.Equal(got, want) {
				t.Fatalf("merged weight = %x, want %x", got, want)
			}
			if !bytes.Equal(loraFixtureTensor(t, before, oldData, "output_norm.weight"),
				loraFixtureTensor(t, after, newData, "output_norm.weight")) {
				t.Fatal("unmodified tensor bytes changed")
			}
			if !bytes.Equal(loraFixtureTensor(t, before, oldData, loraTestWeight), raw) {
				t.Fatal("base tensor bytes changed")
			}
		})
	}
}

func TestMergeLoRAQuantizedPreservesUntouchedBlocks(t *testing.T) {
	for _, dtype := range []GGMLType{GGMLTypeQ4_K, GGMLTypeQ6_K} {
		t.Run(dtype.String(), func(t *testing.T) {
			dir := t.TempDir()
			base, adapter, out := loraFixturePaths(dir)
			const cols = 512
			w := make([]float32, cols)
			for i := range w {
				w[i] = float32(i%17-8) / 16
			}
			encoded := quantizeRowFor(dtype)(w, cols)
			raw := append(bytes.Clone(encoded), encoded...)
			writeLoRAMergeBase(t, base, dtype, cols, 2, raw)
			delta := make([]float32, cols)
			delta[0] = 1
			writeLoRAMergeAdapter(t, adapter, cols, 2, 1, 1, delta, []float32{1, 0})
			if err := MergeLoRA(t.Context(), base, adapter, out); err != nil {
				t.Fatal(err)
			}
			g, data := readLoRAMergeFixture(t, out)
			got := loraFixtureTensor(t, g, data, loraTestWeight)
			blockSize, _ := dtype.DataSize(dtype.BlockSize())
			if !bytes.Equal(got[blockSize:], raw[blockSize:]) {
				t.Fatal("untouched block or row was requantized")
			}
			block := make([]float32, dtype.BlockSize())
			compressRowDecoder(dtype)(raw[:blockSize], block)
			block[0]++
			want := quantizeRowFor(dtype)(block, len(block))
			if !bytes.Equal(got[:blockSize], want) {
				t.Fatal("updated block does not match the row encoder's reference")
			}
		})
	}
}

func TestMergeLoRARejectsQuantizationBlocksAcrossRows(t *testing.T) {
	base, adapter, out := loraFixturePaths(t.TempDir())
	const cols, rows = 128, 2
	// The total tensor fits one Q4_K block, but neither row does.
	size, _ := GGMLTypeQ4_K.DataSize(cols * rows)
	writeLoRAMergeBase(t, base, GGMLTypeQ4_K, cols, rows, make([]byte, size))
	a := make([]float32, cols)
	a[0] = 1
	writeLoRAMergeAdapter(t, adapter, cols, rows, 1, 1, a, []float32{1, 1})
	if err := MergeLoRA(t.Context(), base, adapter, out); err == nil || !strings.Contains(err.Error(), "invalid row length") {
		t.Fatalf("expected a row alignment error, got %v", err)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatalf("invalid input published an output, stat error %v", err)
	}
}

func TestMergeLoRARejectsUnknownBaseVersion(t *testing.T) {
	base, adapter, out := loraFixturePaths(t.TempDir())
	writeLoRAMergeBase(t, base, GGMLTypeF32, 1, 1, []byte{0, 0, 0, 0})
	writeLoRAMergeAdapter(t, adapter, 1, 1, 1, 1, []float32{1}, []float32{1})
	_, data := readLoRAMergeFixture(t, base)
	binary.LittleEndian.PutUint32(data[4:8], 99)
	if err := os.WriteFile(base, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := MergeLoRA(t.Context(), base, adapter, out); err == nil || !strings.Contains(err.Error(), "base GGUF version 99") {
		t.Fatalf("expected a base version error, got %v", err)
	}
	if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected no new output, got %v", err)
	}
}

func TestMergeLoRAFailurePreservesFiles(t *testing.T) {
	dir := t.TempDir()
	base, adapter, out := loraFixturePaths(dir)
	raw := loraFixtureFloatData(t, GGMLTypeF16, []float32{65504})
	writeLoRAMergeBase(t, base, GGMLTypeF16, 1, 1, raw)
	writeLoRAMergeAdapter(t, adapter, 1, 1, 1, 1, []float32{4096}, []float32{1})
	for _, collision := range []string{base, adapter} {
		if err := MergeLoRA(t.Context(), base, adapter, collision); err == nil || !strings.Contains(err.Error(), "already exists") {
			t.Fatalf("expected destination collision for %s, got %v", collision, err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := MergeLoRA(ctx, base, adapter, out); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation, got %v", err)
	}
	if err := MergeLoRA(t.Context(), base, adapter, out); err == nil || !strings.Contains(err.Error(), "overflow") {
		t.Fatalf("expected FP16 overflow, got %v", err)
	}
	files, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 2 {
		t.Fatalf("failed merge left output or temporary files: %v", files)
	}
	g, data := readLoRAMergeFixture(t, base)
	if !bytes.Equal(loraFixtureTensor(t, g, data, loraTestWeight), raw) {
		t.Fatal("base changed after failed merge")
	}
}

func loraFixturePaths(dir string) (string, string, string) {
	return filepath.Join(dir, "base.gguf"), filepath.Join(dir, "adapter.gguf"), filepath.Join(dir, "merged.gguf")
}

func writeLoRAMergeBase(t *testing.T, path string, dtype GGMLType, cols, rows uint64, raw []byte) {
	t.Helper()
	meta := map[string]MetaValue{
		"general.architecture":    {Kind: "str", Value: "ministral"},
		"general.type":            {Kind: "str", Value: "model"},
		"tokenizer.chat_template": {Kind: "str", Value: "test {{ messages }}"},
	}
	planned := []PlannedTensor{
		{Name: loraTestWeight, Dims: []uint64{cols, rows}, DType: dtype},
		{Name: "output_norm.weight", Dims: []uint64{1}, DType: GGMLTypeF32},
	}
	writeLoRAMergeFixture(t, path, meta, planned, raw, loraFixtureFloatData(t, GGMLTypeF32, []float32{1.125}))
}

func writeLoRAMergeAdapter(t *testing.T, path string, cols, rows, rank uint64, alpha float32, a, b []float32) {
	t.Helper()
	meta := map[string]MetaValue{
		"general.architecture": {Kind: "str", Value: "ministral"},
		"general.type":         {Kind: "str", Value: "adapter"},
		"adapter.type":         {Kind: "str", Value: "lora"},
		"adapter.lora.alpha":   {Kind: "f32", Value: alpha},
	}
	planned := []PlannedTensor{
		{Name: loraTestWeight + ".lora_a", Dims: []uint64{cols, rank}, DType: GGMLTypeF32},
		{Name: loraTestWeight + ".lora_b", Dims: []uint64{rank, rows}, DType: GGMLTypeF32},
	}
	writeLoRAMergeFixture(t, path, meta, planned,
		loraFixtureFloatData(t, GGMLTypeF32, a),
		loraFixtureFloatData(t, GGMLTypeF32, b),
	)
}

func writeLoRAMergeFixture(t *testing.T, path string, meta map[string]MetaValue, planned []PlannedTensor, tensors ...[]byte) {
	t.Helper()
	var data bytes.Buffer
	writer, err := NewGGUFWriter(&data, meta, planned, 32)
	if err != nil {
		t.Fatal(err)
	}
	for _, tensor := range tensors {
		if err := writer.WriteTensor(tensor); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
}

func readLoRAMergeFixture(t *testing.T, path string) (*GGUFFile, []byte) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	g, err := ParseGGUFQuiet(raw)
	if err != nil {
		t.Fatal(err)
	}
	return g, raw
}

func loraFixtureTensor(t *testing.T, g *GGUFFile, raw []byte, name string) []byte {
	t.Helper()
	for _, desc := range g.Tensors {
		if desc.Name == name {
			size, err := compressionTensorSize(desc)
			if err != nil {
				t.Fatal(err)
			}
			start := g.DataOffset + int(desc.Offset)
			return raw[start : start+size]
		}
	}
	t.Fatalf("tensor %q is missing", name)
	return nil
}

func loraFixtureFloatData(t *testing.T, dtype GGMLType, weights []float32) []byte {
	t.Helper()
	size, ok := dtype.DataSize(len(weights))
	if !ok {
		t.Fatalf("invalid fixture type: %s", dtype)
	}
	raw := make([]byte, size)
	for i, w := range weights {
		switch dtype {
		case GGMLTypeF32:
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(w))
		case GGMLTypeF16:
			binary.LittleEndian.PutUint16(raw[i*2:], F32ToF16(w))
		case GGMLTypeBF16:
			binary.LittleEndian.PutUint16(raw[i*2:], uint16(math.Float32bits(w)>>16))
		default:
			t.Fatalf("non-scalar fixture type: %s", dtype)
		}
	}
	return raw
}
