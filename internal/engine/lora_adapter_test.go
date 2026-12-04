package engine

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

const loraParserTarget = "blk.0.attn_q.weight"

func loraParserMetadata() map[string]MetaValue {
	return map[string]MetaValue{
		"general.type":         {Kind: "str", Value: "adapter"},
		"general.architecture": {Kind: "str", Value: "mistral3"},
		"adapter.type":         {Kind: "str", Value: "lora"},
		"adapter.lora.alpha":   {Kind: "f32", Value: float32(6)},
	}
}

func loraParserBase() *GGUFFile {
	return &GGUFFile{
		Metadata: map[string]MetaValue{"general.architecture": {Kind: "str", Value: "mistral3"}},
		Tensors:  []TensorInfo{{Name: loraParserTarget, Dims: []uint64{3, 4}, DType: GGMLTypeF16}},
	}
}

func writeLoRAParserFixture(t *testing.T, metadata map[string]MetaValue, plan []PlannedTensor) []byte {
	t.Helper()
	var buf bytes.Buffer
	w, err := NewGGUFWriter(&buf, metadata, plan, 32)
	if err != nil {
		t.Fatal(err)
	}
	for _, tensor := range plan {
		size, err := compressionTensorSize(TensorInfo{Name: tensor.Name, Dims: tensor.Dims, DType: tensor.DType})
		if err != nil {
			t.Fatal(err)
		}
		if err := w.WriteTensor(make([]byte, size)); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestParseLoRAAdapterReadsFactors(t *testing.T) {
	plan := []PlannedTensor{
		{Name: loraParserTarget + ".lora_b", Dims: []uint64{2, 4}, DType: GGMLTypeBF16},
		{Name: loraParserTarget + ".lora_a", Dims: []uint64{3, 2}, DType: GGMLTypeF16},
	}
	for _, test := range []struct {
		name      string
		alpha     float32
		omitAlpha bool
		scale     float32
	}{
		{"alpha per rank", 6, false, 3},
		{"zero alpha", 0, false, 1},
		{"omitted alpha", 0, true, 1},
	} {
		t.Run(test.name, func(t *testing.T) {
			meta := loraParserMetadata()
			if test.omitAlpha {
				delete(meta, "adapter.lora.alpha")
			} else {
				meta["adapter.lora.alpha"] = MetaValue{Kind: "f32", Value: test.alpha}
			}
			raw := writeLoRAParserFixture(t, meta, plan)
			g, err := ParseGGUFQuiet(raw)
			if err != nil {
				t.Fatal(err)
			}
			bStart := g.DataOffset + int(g.Tensors[0].Offset)
			for i, v := range []float32{1, 2, 3, 4, 5, 6, 7, 8} {
				binary.LittleEndian.PutUint16(raw[bStart+i*2:], uint16(math.Float32bits(v)>>16))
			}
			aStart := g.DataOffset + int(g.Tensors[1].Offset)
			for i, v := range []float32{10, 20, 30, 40, 50, 60} {
				binary.LittleEndian.PutUint16(raw[aStart+i*2:], F32ToF16(v))
			}
			pairs, err := parseLoRAAdapter(t.Context(), raw, loraParserBase())
			if err != nil {
				t.Fatal(err)
			}
			pair, exists := pairs[loraParserTarget]
			if len(pairs) != 1 || !exists || pair.rank != 2 || pair.scale != test.scale {
				t.Fatalf("got %d pairs, rank %d and scale %v", len(pairs), pair.rank, pair.scale)
			}
			a := make([]float32, 3)
			b := make([]float32, 2)
			pair.a.decodeRow(1, a)
			pair.b.decodeRow(2, b)
			if !slices.Equal(a, []float32{40, 50, 60}) || !slices.Equal(b, []float32{5, 6}) {
				t.Fatalf("read A row %v, B row %v", a, b)
			}
		})
	}
}

func TestParseLoRAAdapterRejectsInvalidInputs(t *testing.T) {
	valid := []PlannedTensor{
		{Name: loraParserTarget + ".lora_a", Dims: []uint64{3, 2}, DType: GGMLTypeF32},
		{Name: loraParserTarget + ".lora_b", Dims: []uint64{2, 4}, DType: GGMLTypeF32},
	}
	for _, test := range []struct {
		name   string
		mutate func(map[string]MetaValue, []PlannedTensor) []PlannedTensor
		want   string
	}{
		{"wrong type", func(meta map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			meta["general.type"] = MetaValue{Kind: "str", Value: "model"}
			return plan
		}, "expected a GGUF LoRA adapter"},
		{"wrong architecture", func(meta map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			meta["general.architecture"] = MetaValue{Kind: "str", Value: "qwen3"}
			return plan
		}, "does not match base"},
		{"conditional adapter", func(meta map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			meta["adapter.alora.invocation_tokens"] = MetaValue{Kind: "array", Value: []MetaValue{{Kind: "u32", Value: uint32(1)}}}
			return plan
		}, "activated LoRA"},
		{"non-finite alpha", func(meta map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			meta["adapter.lora.alpha"] = MetaValue{Kind: "f32", Value: float32(math.Inf(1))}
			return plan
		}, "finite float32"},
		{"missing factor", func(_ map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			return plan[:1]
		}, "missing an A or B factor"},
		{"duplicate factor", func(_ map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			return append(plan, plan[0])
		}, "duplicate LoRA tensor"},
		{"unknown target", func(_ map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			plan[0].Name = "missing.weight.lora_a"
			return plan
		}, "is missing from base GGUF"},
		{"transposed factor", func(_ map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			plan[0].Dims = []uint64{2, 3}
			return plan
		}, "does not match base shape"},
		{"rank mismatch", func(_ map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			plan[1].Dims = []uint64{3, 4}
			return plan
		}, "mismatched ranks"},
		{"quantized factor", func(_ map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			plan[0].DType, plan[0].Dims = GGMLTypeQ8_0, []uint64{32, 2}
			return plan
		}, "unsupported encoding"},
		{"extra tensors", func(_ map[string]MetaValue, plan []PlannedTensor) []PlannedTensor {
			return append(plan, PlannedTensor{Name: "output_norm.weight", Dims: []uint64{3}, DType: GGMLTypeF32})
		}, "unsupported LoRA tensor"},
	} {
		t.Run(test.name, func(t *testing.T) {
			meta := loraParserMetadata()
			plan := test.mutate(meta, slices.Clone(valid))
			raw := writeLoRAParserFixture(t, meta, plan)
			if _, err := parseLoRAAdapter(t.Context(), raw, loraParserBase()); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("got %v, want %q", err, test.want)
			}
		})
	}

	raw := writeLoRAParserFixture(t, loraParserMetadata(), valid)
	g, err := ParseGGUFQuiet(raw)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := parseLoRAAdapter(t.Context(), raw[:g.DataOffset+int(g.Tensors[1].Offset)+1], loraParserBase()); err == nil || !strings.Contains(err.Error(), "end of the adapter") {
		t.Fatalf("truncated factor got %v", err)
	}
	binary.LittleEndian.PutUint32(raw[g.DataOffset+int(g.Tensors[0].Offset):], math.Float32bits(float32(math.Inf(1))))
	if _, err := parseLoRAAdapter(t.Context(), raw, loraParserBase()); err == nil || !strings.Contains(err.Error(), "non-finite factor") {
		t.Fatalf("non-finite factor got %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := parseLoRAAdapter(ctx, raw, loraParserBase()); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled factor read got %v", err)
	}
}
