package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/mlx"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
	"github.com/SimonWaldherr/GopherLLM/internal/numeric"
	"github.com/SimonWaldherr/GopherLLM/internal/outputfile"
)

type exportTensor struct {
	gguf.PlannedTensor
	weights, scales, biases []byte
	sourceType              safetensors.DType
	group                   int
	interleaveHead          int
	gdnOrder                bonsaiRowOrder
}

func convert(dir, out string) error {
	if err := outputfile.CheckNew(out); err != nil {
		return err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return err
	}
	var kind struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &kind); err != nil {
		return fmt.Errorf("config.json: %w", err)
	}
	isBonsai := kind.ModelType == "prism_hadamard_qwen35"
	var cfg modelConfig
	if !isBonsai {
		cfg, err = readModelConfig(raw)
		if err != nil {
			return err
		}
	}
	tensors, closeCheckpoint, err := safetensors.OpenCheckpoint(dir)
	if err != nil {
		return err
	}
	defer closeCheckpoint()
	var tensorPlan []exportTensor
	var metadata map[string]gguf.MetaValue
	if isBonsai {
		tensorPlan, metadata, err = planBonsai(dir, raw, tensors)
	} else {
		tensorPlan, err = planModel(cfg, tensors)
		if err == nil {
			metadata, err = cfg.metadata(dir)
		}
	}
	if err != nil {
		return err
	}
	plan := make([]gguf.PlannedTensor, len(tensorPlan))
	for i, tensor := range tensorPlan {
		plan[i] = tensor.PlannedTensor
	}
	return outputfile.Write(out, func(w io.Writer) error {
		writer, err := gguf.NewGGUFWriter(w, metadata, plan, 32)
		if err != nil {
			return err
		}
		for _, tensor := range tensorPlan {
			if err := writer.WriteTensorStream(tensor.write); err != nil {
				return fmt.Errorf("%s: %w", tensor.Name, err)
			}
		}
		return writer.Close()
	})
}

type planner struct {
	source map[string]safetensors.Tensor
	output []exportTensor
	group  int
}

func planModel(cfg modelConfig, tensors map[string]safetensors.Tensor) ([]exportTensor, error) {
	p := planner{source: tensors, group: cfg.Quantization.Group}
	if err := p.add("model.embed_tokens", "token_embd", cfg.Vocab, cfg.Hidden); err != nil {
		return nil, err
	}
	if err := p.add("model.norm", "output_norm", cfg.Hidden); err != nil {
		return nil, err
	}
	query, kv := cfg.Heads*cfg.HeadDim, cfg.KVHeads*cfg.HeadDim
	for layer := range cfg.Layers {
		src, dst := fmt.Sprintf("model.layers.%d.", layer), fmt.Sprintf("blk.%d.", layer)
		for _, spec := range []struct {
			src, dst string
			width    int
		}{
			{"input_layernorm", "attn_norm", cfg.Hidden},
			{"post_attention_layernorm", "ffn_norm", cfg.Hidden},
			{"self_attn.q_norm", "attn_q_norm", cfg.HeadDim},
			{"self_attn.k_norm", "attn_k_norm", cfg.HeadDim},
		} {
			if cfg.ModelType == "llama" && (spec.dst == "attn_q_norm" || spec.dst == "attn_k_norm") {
				continue
			}
			if err := p.add(src+spec.src, dst+spec.dst, spec.width); err != nil {
				return nil, err
			}
		}
		for _, spec := range []struct {
			src, dst   string
			rows, cols int
		}{
			{"self_attn.q_proj", "attn_q", query, cfg.Hidden},
			{"self_attn.k_proj", "attn_k", kv, cfg.Hidden},
			{"self_attn.v_proj", "attn_v", kv, cfg.Hidden},
			{"self_attn.o_proj", "attn_output", cfg.Hidden, query},
			{"mlp.gate_proj", "ffn_gate", cfg.Intermediate, cfg.Hidden},
			{"mlp.up_proj", "ffn_up", cfg.Intermediate, cfg.Hidden},
			{"mlp.down_proj", "ffn_down", cfg.Hidden, cfg.Intermediate},
		} {
			if err := p.add(src+spec.src, dst+spec.dst, spec.rows, spec.cols); err != nil {
				return nil, err
			}
			if cfg.ModelType == "llama" && (spec.dst == "attn_q" || spec.dst == "attn_k") {
				p.output[len(p.output)-1].interleaveHead = cfg.HeadDim
			}
		}
	}
	if !cfg.TieEmbeddings {
		if err := p.add("lm_head", "output", cfg.Vocab, cfg.Hidden); err != nil {
			return nil, err
		}
	}
	if len(p.source) != 0 {
		names := make([]string, 0, len(p.source))
		for name := range p.source {
			names = append(names, name)
		}
		slices.Sort(names)
		return nil, fmt.Errorf("unrecognized or unused checkpoint tensor %q", names[0])
	}
	if raw, err := cfg.ropeFactors(); err != nil {
		return nil, err
	} else if len(raw) != 0 {
		p.output = append(p.output, exportTensor{
			PlannedTensor: gguf.PlannedTensor{Name: "rope_freqs.weight", Dims: []uint64{uint64(len(raw) / 4)}, DType: gguf.GGMLTypeF32},
			weights:       raw,
		})
	}
	return p.output, nil
}

func (p *planner) take(name string, shape ...int) (safetensors.Tensor, error) {
	t, ok := p.source[name]
	if !ok {
		return t, fmt.Errorf("missing checkpoint tensor %q", name)
	}
	if !slices.Equal(t.Shape, shape) {
		return t, fmt.Errorf("%s: shape %v, want %v", name, t.Shape, shape)
	}
	delete(p.source, name)
	return t, nil
}

func (p *planner) add(src, dst string, shape ...int) error {
	name := src + ".weight"
	weight := p.source[name]
	dims := []uint64{uint64(shape[len(shape)-1])}
	if len(shape) == 2 {
		dims = append(dims, uint64(shape[0]))
	}
	t := exportTensor{PlannedTensor: gguf.PlannedTensor{Name: dst + ".weight", Dims: dims}}
	if weight.DType == safetensors.U32 {
		if len(shape) != 2 || shape[1]%p.group != 0 {
			return fmt.Errorf("%s: packed affine weights require matrix columns divisible by %d", name, p.group)
		}
		rows, cols := shape[0], shape[1]
		weight, err := p.take(name, rows, cols/8)
		if err != nil {
			return err
		}
		scales, err := p.take(src+".scales", rows, cols/p.group)
		if err != nil {
			return err
		}
		biases, err := p.take(src+".biases", rows, cols/p.group)
		if err != nil {
			return err
		}
		if scales.DType != biases.DType ||
			(scales.DType != safetensors.F16 && scales.DType != safetensors.BF16 && scales.DType != safetensors.F32) {
			return fmt.Errorf("%s: scales and biases must have the same floating-point type", name)
		}
		t.DType, t.group, t.sourceType = gguf.GGMLTypeQ4_1, p.group, scales.DType
		t.weights, t.scales, t.biases = weight.Raw, scales.Raw, biases.Raw
	} else {
		weight, err := p.take(name, shape...)
		if err != nil {
			return err
		}
		switch weight.DType {
		case safetensors.F32:
			t.DType = gguf.GGMLTypeF32
		case safetensors.F16:
			t.DType = gguf.GGMLTypeF16
		case safetensors.BF16:
			t.DType = gguf.GGMLTypeBF16
		default:
			return fmt.Errorf("%s: unsupported weight dtype %s", name, weight.DType)
		}
		if len(shape) == 1 && weight.DType != safetensors.F32 {
			// Store norm vectors as F32 for GGUF backends that require
			// F32 normalization parameters. This widening is exact.
			t.DType, t.sourceType = gguf.GGMLTypeF32, weight.DType
		}
		t.weights = weight.Raw
	}
	p.output = append(p.output, t)
	return nil
}

func (t exportTensor) write(w io.Writer) error {
	if len(t.Dims) == 1 && t.sourceType != "" {
		raw := make([]byte, len(t.weights)*2)
		for i := range len(t.weights) / 2 {
			half := binary.LittleEndian.Uint16(t.weights[i*2:])
			bits := uint32(half) << 16
			if t.sourceType == safetensors.F16 {
				bits = math.Float32bits(numeric.F16ToF32(half))
			}
			binary.LittleEndian.PutUint32(raw[i*4:], bits)
		}
		_, err := w.Write(raw)
		return err
	}
	if t.group == 0 && t.interleaveHead == 0 && t.gdnOrder.groups == 0 {
		_, err := w.Write(t.weights)
		return err
	}
	cols, rows := int(t.Dims[0]), int(t.Dims[1])
	weightStride, coeffStride := len(t.weights)/rows, len(t.scales)/rows
	var packed []byte
	if t.group != 0 {
		size, ok := t.DType.DataSize(cols)
		if !ok {
			return fmt.Errorf("invalid %s row width %d", t.DType, cols)
		}
		packed = make([]byte, size)
	}
	for row := range rows {
		src := t.gdnOrder.sourceRow(row)
		if t.interleaveHead != 0 {
			// MLX uses split-half RoPE. The GGUF Llama layout interleaves
			// the pair coordinates, so move the entire row and coefficients.
			pos := row % t.interleaveHead
			src = row - pos + pos/2 + (pos%2)*(t.interleaveHead/2)
		}
		data := t.weights[src*weightStride : (src+1)*weightStride]
		if t.group != 0 {
			start, end := src*coeffStride, (src+1)*coeffStride
			var err error
			if t.DType == gguf.GGMLTypeQ2_0 {
				err = packBonsaiRow(packed, data, t.scales[start:end], t.biases[start:end])
			} else {
				err = mlx.PackQ4_1(packed, data, t.scales[start:end], t.biases[start:end], cols, t.group, t.sourceType)
			}
			if err != nil {
				return fmt.Errorf("row %d: %w", src, err)
			}
			data = packed
		}
		if _, err := w.Write(data); err != nil {
			return err
		}
	}
	return nil
}
