package engine

import (
	"context"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
	"github.com/SimonWaldherr/GopherLLM/internal/outputfile"
)

const (
	clipstralVersionKey   = "gopherllm.clipstral.version"
	clipstralConfigKey    = "gopherllm.clipstral.config_json"
	clipstralTokenizerKey = "gopherllm.clipstral.tokenizer_json"
)

func clipstralGGMLType(t safetensors.DType) (GGMLType, bool) {
	switch t {
	case safetensors.F32:
		return GGMLTypeF32, true
	case safetensors.F16:
		return GGMLTypeF16, true
	case safetensors.BF16:
		return GGMLTypeBF16, true
	default:
		return 0, false
	}
}

func clipstralGGUFDims(shape []int) []uint64 {
	dims := make([]uint64, len(shape))
	for i, d := range shape {
		dims[len(dims)-i-1] = uint64(d)
	}
	return dims
}

func openClipstralSource(path string) (config, tok []byte, file *mmapfile.File, weights clipstralWeights, err error) {
	info, err := os.Stat(path)
	if err != nil {
		return
	}
	if info.IsDir() {
		config, err = os.ReadFile(filepath.Join(path, "config.json"))
		if err != nil {
			return
		}
		tok, err = os.ReadFile(filepath.Join(path, "tokenizer.json"))
		if err != nil {
			return
		}
		file, err = mmapfile.OpenMapped(filepath.Join(path, "model.safetensors"))
		if err == nil {
			weights.file, err = safetensors.Parse(file.Bytes())
		}
	} else {
		file, err = mmapfile.OpenMapped(path)
		if err != nil {
			return
		}
		weights, config, tok, err = parseClipstralGGUF(file.Bytes())
	}
	if err != nil && file != nil {
		_ = file.Close()
		file = nil
	}
	return
}

func parseClipstralGGUF(raw []byte) (clipstralWeights, []byte, []byte, error) {
	g, err := ParseGGUFQuiet(raw)
	if err != nil {
		return clipstralWeights{}, nil, nil, err
	}
	arch, _ := g.Metadata["general.architecture"].AsString()
	version, _ := g.Metadata[clipstralVersionKey].AsU32()
	config, hasConfig := g.Metadata[clipstralConfigKey].AsString()
	tok, hasTok := g.Metadata[clipstralTokenizerKey].AsString()
	if arch != "mistral_contrastive" || version != 1 || !hasConfig || !hasTok {
		return clipstralWeights{}, nil, nil, fmt.Errorf("clipstral: unsupported GGUF schema")
	}
	for _, key := range splitKeys {
		if _, ok := g.Metadata[key]; ok {
			return clipstralWeights{}, nil, nil, fmt.Errorf("clipstral: split GGUF is unsupported")
		}
	}
	tensors := indexTensors(g)
	if len(tensors) != len(g.Tensors) {
		return clipstralWeights{}, nil, nil, fmt.Errorf("clipstral: duplicate GGUF tensor name")
	}
	sizes := inferTensorSizes(raw, g)
	for _, t := range g.Tensors {
		n, err := compressionTensorSize(t)
		if err != nil || n > sizes[t.Name] || !compressionRangeValid(raw, g.DataOffset, t.Offset, n) {
			return clipstralWeights{}, nil, nil, fmt.Errorf("clipstral: invalid GGUF tensor span for %s", t.Name)
		}
	}
	return clipstralWeights{gguf: g, raw: raw, tensors: tensors}, []byte(config), []byte(tok), nil
}

// ConvertClipstralQ8 streams a standalone Q8_0 GGUF from an official
// Safetensors checkpoint directory. Norms, biases, and incompatible shapes
// retain their original format. The destination must not already exist.
func ConvertClipstralQ8(ctx context.Context, dir, dst string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := outputfile.CheckNew(dst); err != nil {
		return err
	}
	config, tok, file, weights, err := openClipstralSource(dir)
	if err != nil {
		return err
	}
	defer file.Close()
	if weights.file == nil {
		return fmt.Errorf("clipstral: expected a Safetensors checkpoint directory")
	}
	if _, err := loadClipstral(ctx, config, tok, file, weights, ClipstralOptions{}); err != nil {
		return err
	}
	names := slices.Sorted(maps.Keys(weights.file.Tensors))
	in := make([]TensorInfo, len(names))
	planned := make([]PlannedTensor, len(names))
	for i, name := range names {
		info := weights.file.Tensors[name]
		kind, ok := clipstralGGMLType(info.DType)
		if !ok {
			return fmt.Errorf("clipstral: unsupported conversion dtype %s for %s", info.DType, name)
		}
		if _, err := weights.file.Bytes(name); err != nil {
			return err
		}
		dims := clipstralGGUFDims(info.Shape)
		in[i] = TensorInfo{Name: name, Dims: dims, DType: kind}
		out := kind
		if len(dims) == 2 && dims[0]%32 == 0 {
			out = GGMLTypeQ8_0
		}
		planned[i] = PlannedTensor{Name: name, Dims: dims, DType: out}
	}
	metadata := map[string]MetaValue{
		"general.architecture":         {Kind: "str", Value: "mistral_contrastive"},
		"general.file_type":            {Kind: "u32", Value: uint32(7)},
		"general.quantization_version": {Kind: "u32", Value: uint32(2)},
		clipstralVersionKey:            {Kind: "u32", Value: uint32(1)},
		clipstralConfigKey:             {Kind: "str", Value: string(config)},
		clipstralTokenizerKey:          {Kind: "str", Value: string(tok)},
	}
	return outputfile.Write(dst, func(out io.Writer) error {
		w, err := NewGGUFWriter(out, metadata, planned, 32)
		if err != nil {
			return err
		}
		for i, t := range in {
			if err := ctx.Err(); err != nil {
				return err
			}
			raw, err := weights.file.Bytes(t.Name)
			if err != nil {
				return err
			}
			if t.DType != planned[i].DType {
				err = w.WriteTensorStream(func(dst io.Writer) error {
					return writeCompressedTensor(ctx, dst, t, raw, GGMLTypeQ8_0)
				})
			} else {
				err = w.WriteTensor(raw)
			}
			if err != nil {
				return err
			}
		}
		return w.Close()
	})
}
