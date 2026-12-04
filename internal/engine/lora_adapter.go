package engine

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/SimonWaldherr/GopherLLM/internal/numeric"
)

type loraFactor struct {
	data       []byte
	cols, rows int
	rowBytes   int
	decode     func([]byte, []float32)
}

func (f loraFactor) decodeRow(row int, dst []float32) {
	start := row * f.rowBytes
	f.decode(f.data[start:start+f.rowBytes], dst)
}

type loraPair struct {
	// GGUF stores the contiguous dimension first: A [inputs, rank],
	// B [rank, outputs]. A base weight row is updated by one row of B
	// times the rows of A.
	a, b  loraFactor
	rank  int
	scale float32
}

// parseLoRAAdapter validates a standard GGUF LoRA against the base architecture
// and tensor layout. The returned factor slices borrow raw until export ends.
func parseLoRAAdapter(ctx context.Context, raw []byte, base *GGUFFile) (map[string]loraPair, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	adapter, err := ParseGGUFQuiet(raw)
	if err != nil {
		return nil, fmt.Errorf("parse LoRA GGUF: %w", err)
	}
	if adapter.Version != 2 && adapter.Version != 3 {
		return nil, fmt.Errorf("unsupported LoRA GGUF version %d", adapter.Version)
	}
	typ, _ := adapter.GetString("general.type")
	adapterType, _ := adapter.GetString("adapter.type")
	if typ != "adapter" || adapterType != "lora" {
		return nil, fmt.Errorf("expected a GGUF LoRA adapter (general.type=adapter, adapter.type=lora)")
	}
	arch, _ := adapter.GetString("general.architecture")
	baseArch, _ := base.GetString("general.architecture")
	if arch == "" || arch != baseArch {
		return nil, fmt.Errorf("adapter architecture %q does not match base %q", arch, baseArch)
	}
	if _, exists := adapter.Metadata["adapter.alora.invocation_tokens"]; exists {
		return nil, fmt.Errorf("activated LoRA cannot be merged offline")
	}
	if _, _, split := splitInfo(adapter); split {
		return nil, fmt.Errorf("split LoRA adapters are unsupported")
	}
	var alpha float32
	if meta, present := adapter.Metadata["adapter.lora.alpha"]; present {
		value, ok := meta.Value.(float32)
		if !ok || !finite32(value) {
			return nil, fmt.Errorf("adapter.lora.alpha must be a finite float32")
		}
		alpha = value
	}
	if len(adapter.Tensors) == 0 {
		return nil, fmt.Errorf("LoRA adapter has no tensors")
	}

	baseTensors := indexTensors(base)
	if len(baseTensors) != len(base.Tensors) {
		return nil, fmt.Errorf("base GGUF contains duplicate tensor names")
	}
	pairs := make(map[string]loraPair, len(adapter.Tensors)/2)
	// Descriptors can appear in arbitrary order. Validate nonoverlapping data
	// ranges without changing how factors are grouped by name.
	tensors := slices.Clone(adapter.Tensors)
	slices.SortFunc(tensors, func(a, b TensorInfo) int { return cmp.Compare(a.Offset, b.Offset) })
	var end uint64
	for _, tensor := range tensors {
		name, isA := strings.CutSuffix(tensor.Name, ".lora_a")
		if !isA {
			var isB bool
			name, isB = strings.CutSuffix(tensor.Name, ".lora_b")
			if !isB {
				return nil, fmt.Errorf("unsupported LoRA tensor %q: expected .lora_a or .lora_b", tensor.Name)
			}
		}
		if name == "token_embd.weight" {
			return nil, fmt.Errorf("LoRA tensor %q uses the embedding layout, which is unsupported", name)
		}
		target, ok := baseTensors[name]
		if !ok {
			return nil, fmt.Errorf("LoRA target %q is missing from base GGUF", name)
		}
		if len(target.Dims) != 2 || !strings.HasSuffix(name, ".weight") {
			return nil, fmt.Errorf("LoRA target %q must be a dense weight matrix", name)
		}
		pair := pairs[name]
		factorSlot := &pair.b
		if isA {
			factorSlot = &pair.a
		}
		if factorSlot.data != nil {
			return nil, fmt.Errorf("duplicate LoRA tensor %q", tensor.Name)
		}
		factor, err := readLoRAFactor(raw, adapter.DataOffset, tensor)
		if err != nil {
			return nil, err
		}
		if tensor.Offset < end {
			return nil, fmt.Errorf("LoRA tensor %q has an overlapping byte range", tensor.Name)
		}
		end = tensor.Offset + uint64(len(factor.data))
		if (isA && tensor.Dims[0] != target.Dims[0]) || (!isA && tensor.Dims[1] != target.Dims[1]) {
			return nil, fmt.Errorf("LoRA tensor %q shape %v does not match base shape %v", tensor.Name, tensor.Dims, target.Dims)
		}
		if err := factor.checkFinite(ctx); err != nil {
			return nil, fmt.Errorf("LoRA tensor %q: %w", tensor.Name, err)
		}
		*factorSlot = factor
		pairs[name] = pair
	}
	for name, pair := range pairs {
		if pair.a.data == nil || pair.b.data == nil {
			return nil, fmt.Errorf("LoRA target %q is missing an A or B factor", name)
		}
		if pair.a.rows != pair.b.cols {
			return nil, fmt.Errorf("LoRA target %q has mismatched ranks %d and %d", name, pair.a.rows, pair.b.cols)
		}
		pair.rank = pair.a.rows
		// GGUF treats zero or absent alpha as pre-scaled factors.
		pair.scale = 1
		if alpha != 0 {
			pair.scale = alpha / float32(pair.rank)
		}
		pairs[name] = pair
	}
	return pairs, nil
}

func readLoRAFactor(raw []byte, dataOffset int, t TensorInfo) (loraFactor, error) {
	if len(t.Dims) != 2 {
		return loraFactor{}, fmt.Errorf("LoRA tensor %q must be a matrix", t.Name)
	}
	switch t.DType {
	case GGMLTypeF32, GGMLTypeF16, GGMLTypeBF16:
	default:
		return loraFactor{}, fmt.Errorf("LoRA tensor %q has unsupported encoding %s (need F32, F16 or BF16)", t.Name, t.DType)
	}
	size, err := compressionTensorSize(t)
	if err != nil {
		return loraFactor{}, err
	}
	if !compressionRangeValid(raw, dataOffset, t.Offset, size) {
		return loraFactor{}, fmt.Errorf("LoRA tensor %q data runs past the end of the adapter", t.Name)
	}
	start := dataOffset + int(t.Offset)
	end := start + size
	cols, rows := int(t.Dims[0]), int(t.Dims[1])
	return loraFactor{data: raw[start:end:end], cols: cols, rows: rows,
		rowBytes: size / rows, decode: compressRowDecoder(t.DType)}, nil
}

func (f loraFactor) checkFinite(ctx context.Context) error {
	var scratch [1024]float32
	elemBytes := f.rowBytes / f.cols
	for remaining := f.data; len(remaining) > 0; {
		if err := ctx.Err(); err != nil {
			return err
		}
		n := min(len(scratch), len(remaining)/elemBytes)
		limit := n * elemBytes
		f.decode(remaining[:limit], scratch[:n])
		if !numeric.AllFiniteF32(scratch[:n]) {
			return fmt.Errorf("non-finite factor value")
		}
		remaining = remaining[limit:]
	}
	return nil
}
