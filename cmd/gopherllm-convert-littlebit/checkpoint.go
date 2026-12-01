package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
	"github.com/SimonWaldherr/GopherLLM/internal/outputfile"
)

type hfTensor struct {
	dtype safetensors.DType
	shape []int
	raw   []byte
}

func readJSON(dir, name string, dest any) error {
	raw, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, dest); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

type tensorIndex map[string]hfTensor

func openCheckpoint(dir string) (tensorIndex, func(), error) {
	source, closeAll, err := safetensors.OpenCheckpoint(dir)
	if err != nil {
		return nil, nil, err
	}
	tensors := make(tensorIndex, len(source))
	for name, tensor := range source {
		tensors[name] = hfTensor{tensor.DType, tensor.Shape, tensor.Raw}
	}
	return tensors, closeAll, nil
}

type exportTensor struct {
	gguf.PlannedTensor
	raw []byte
	// Nonzero for Llama Q/K output axes that need a RoPE permutation.
	headDim int
	pack    int // unpacked factor columns; 0 means bytes are ready to stream
	source  safetensors.DType
}

func convert(dir, out string, variant uint32) error {
	if err := outputfile.CheckNew(out); err != nil {
		return err
	}
	cfg, variant, err := loadConfig(dir, variant)
	if err != nil {
		return err
	}
	index, closeAll, err := openCheckpoint(dir)
	if err != nil {
		return err
	}
	defer closeAll()
	meta, err := cfg.metadata(dir)
	if err != nil {
		return err
	}
	tensors, params, factorBytes, err := planTensors(index, cfg)
	if err != nil {
		return err
	}
	const prefix = "gopherllm.littlebit."
	meta[prefix+"version"] = gguf.MetaValue{Kind: "u32", Value: uint32(1)}
	meta[prefix+"variant"] = gguf.MetaValue{Kind: "u32", Value: variant}
	meta[prefix+"original_parameters"] = gguf.MetaValue{Kind: "u64", Value: params}
	meta[prefix+"effective_bpw"] = gguf.MetaValue{Kind: "f64", Value: 8 * float64(factorBytes) / float64(params)}
	plan := make([]gguf.PlannedTensor, len(tensors))
	for i, tensor := range tensors {
		plan[i] = tensor.PlannedTensor
	}
	return outputfile.Write(out, func(w io.Writer) error {
		writer, err := gguf.NewGGUFWriter(w, meta, plan, 32)
		if err != nil {
			return err
		}
		for _, tensor := range tensors {
			if err := writer.WriteTensorStream(tensor.write); err != nil {
				return fmt.Errorf("%s: %w", tensor.Name, err)
			}
		}
		return writer.Close()
	})
}

func (t exportTensor) write(w io.Writer) error {
	if t.headDim == 0 && t.pack == 0 {
		_, err := w.Write(t.raw)
		return err
	}
	rows := int(t.Dims[len(t.Dims)-1])
	stride := len(t.raw) / rows
	var packed []byte
	if t.pack > 0 {
		packed = make([]byte, wordCount(t.pack)*4)
	}
	for i := range rows {
		rowIndex := i
		if t.headDim > 0 {
			// HF RoPE uses consecutive coordinate halves per head. GGUF
			// Llama expects each corresponding pair to be adjacent.
			pos := i % t.headDim
			rowIndex = i - pos + pos/2 + (pos%2)*(t.headDim/2)
		}
		row := t.raw[rowIndex*stride : (rowIndex+1)*stride]
		if t.pack > 0 {
			clear(packed)
			if err := packRow(packed, row, t.source); err != nil {
				return err
			}
			row = packed
		}
		if _, err := w.Write(row); err != nil {
			return err
		}
	}
	return nil
}

func wordCount(cols int) int { return (cols-1)/32 + 1 }

func packRow(dst, src []byte, dtype safetensors.DType) error {
	width, sign, magnitude, inf := 0, uint32(0), uint32(0), uint32(0)
	switch dtype {
	case "I8":
		for i, b := range src {
			switch int8(b) {
			case -1:
				dst[i/8] |= 1 << (i % 8)
			case 1:
			default:
				return fmt.Errorf("unpacked I8 factor must contain only -1 and +1")
			}
		}
		return nil
	case safetensors.F32:
		width, sign, magnitude, inf = 4, 0x80000000, 0x7fffffff, 0x7f800000
	case safetensors.F16:
		width, sign, magnitude, inf = 2, 0x8000, 0x7fff, 0x7c00
	case safetensors.BF16:
		width, sign, magnitude, inf = 2, 0x8000, 0x7fff, 0x7f80
	default:
		return fmt.Errorf("unsupported unpacked factor dtype %s", dtype)
	}
	for i := range len(src) / width {
		b := src[i*width:]
		value := uint32(binary.LittleEndian.Uint16(b))
		if width == 4 {
			value = binary.LittleEndian.Uint32(b)
		}
		if value&magnitude >= inf {
			return fmt.Errorf("non-finite value in unpacked factor")
		}
		if value&sign != 0 && value&magnitude != 0 {
			dst[i/8] |= 1 << (i % 8)
		}
	}
	return nil
}
