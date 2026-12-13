package mlximport

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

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
	group, bits             int
	columnOrder             gdnRowOrder
	interleaveHead          int
	gdnOrder                gdnRowOrder
}

// withPlan keeps the source shards mapped only while the consumer reads them.
func withPlan(dir string, consume func([]exportTensor, map[string]gguf.MetaValue) error) error {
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
	isHybrid := isHybridQwen(kind.ModelType)
	if !isBonsai && !isHybrid {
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
	if isHybrid {
		tensorPlan, metadata, err = planHybridQwen(dir, raw, tensors)
	} else if isBonsai {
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
	return consume(tensorPlan, metadata)
}

// Convert writes an interoperable GGUF to a new file.
func Convert(dir, out string) error {
	if err := outputfile.CheckNew(out); err != nil {
		return err
	}
	return withPlan(dir, func(tensorPlan []exportTensor, metadata map[string]gguf.MetaValue) error {
		plan := make([]gguf.PlannedTensor, len(tensorPlan))
		for i := range tensorPlan {
			tensor := &tensorPlan[i]
			// Portable GGUF has no 8-bit encoding with an independent affine bias.
			if tensor.DType == gguf.MLXAffine8 {
				tensor.DType = gguf.GGMLTypeF32
			}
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
	})
}

type planner struct {
	source      map[string]safetensors.Tensor
	output      []exportTensor
	group, bits int
}

func planModel(cfg modelConfig, tensors map[string]safetensors.Tensor) ([]exportTensor, error) {
	if cfg.ModelType == "mistral3" {
		text := make(map[string]safetensors.Tensor)
		for name, tensor := range tensors {
			if key, ok := strings.CutPrefix(name, "language_model."); ok {
				text[key] = tensor
			} else if !strings.HasPrefix(name, "vision_tower.") && !strings.HasPrefix(name, "multi_modal_projector.") {
				return nil, fmt.Errorf("unexpected mistral3 tensor %q", name)
			}
		}
		tensors = text
	}
	p := planner{source: tensors, bits: cfg.Quantization.Bits, group: cfg.Quantization.Group}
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
			if cfg.ModelType != "qwen3" && (spec.dst == "attn_q_norm" || spec.dst == "attn_k_norm") {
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
			if cfg.ModelType == "qwen2" && spec.dst != "attn_output" && strings.HasPrefix(spec.src, "self_attn.") {
				if err := p.addBias(src+spec.src+".bias", dst+spec.dst+".bias", spec.rows); err != nil {
					return nil, err
				}
			}
			if cfg.ModelType != "qwen3" && cfg.ModelType != "qwen2" && (spec.dst == "attn_q" || spec.dst == "attn_k") {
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
		weight, err := p.take(name, rows, cols/(32/p.bits))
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
		t.bits = p.bits
		if p.bits == 8 {
			t.DType = gguf.MLXAffine8
		}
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

// MLX assigns tiny placeholder scales to unused groups. With
// zero codes the bias alone determines every value. Canonicalize only
// those scales in one scratch row, leaving the mmap and all biases intact.
func canonicalScales(out, weights, scales []byte, group int) []byte {
	var zeros [64]byte
	copy(out, scales)
	for i := 0; i < len(scales); i += 2 {
		magnitude := binary.LittleEndian.Uint16(scales[i:]) & 0x7fff
		if magnitude == 0 || magnitude >= 0x3880 { // 2^-14 in BF16
			continue
		}
		offset := (i / 2) * (group / 2)
		if slices.Equal(weights[offset:offset+group/2], zeros[:group/2]) {
			binary.LittleEndian.PutUint16(out[i:], 0)
		}
	}
	return out
}

func (t exportTensor) write(w io.Writer) error {
	if len(t.Dims) == 1 && t.sourceType != "" {
		_, err := w.Write(widen(t.weights, t.sourceType))
		return err
	}
	if t.group == 0 && t.interleaveHead == 0 && t.gdnOrder.groups == 0 && t.columnOrder.groups == 0 {
		_, err := w.Write(t.weights)
		return err
	}
	cols, rows := int(t.Dims[0]), int(t.Dims[1])
	weightStride, coeffStride := len(t.weights)/rows, len(t.scales)/rows
	var packed, scaleRow []byte
	if t.group != 0 {
		size, ok := t.DType.DataSize(cols)
		if !ok {
			return fmt.Errorf("invalid %s row width %d", t.DType, cols)
		}
		packed = make([]byte, size)
	}
	var ordered []byte
	if t.columnOrder.groups != 0 {
		if t.columnOrder.unit%t.DType.BlockSize() != 0 {
			return fmt.Errorf("GDN value head splits a quantization block")
		}
		size, _ := t.DType.DataSize(cols)
		ordered = make([]byte, size)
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
			if t.bits == 8 {
				err = t.packAffine8(packed, data, t.scales[start:end], t.biases[start:end])
			} else if t.DType == gguf.GGMLTypeQ2_0 {
				err = packBonsaiRow(packed, data, t.scales[start:end], t.biases[start:end])
			} else {
				scales := t.scales[start:end]
				err = mlx.PackQ4_1(packed, data, scales, t.biases[start:end], cols, t.group, t.sourceType)
				if err != nil && t.sourceType == safetensors.BF16 {
					if scaleRow == nil {
						scaleRow = make([]byte, coeffStride)
					}
					scales = canonicalScales(scaleRow, data, scales, t.group)
					err = mlx.PackQ4_1(packed, data, scales, t.biases[start:end], cols, t.group, t.sourceType)
				}
			}
			if err != nil {
				return fmt.Errorf("row %d: %w", src, err)
			}
			data = packed
		}
		if ordered != nil {
			// Match the GDN value-head permutation on the input side of out_proj.
			unit := t.columnOrder.unit
			stride := len(data) / (cols / unit)
			for i := range cols / unit {
				j := t.columnOrder.sourceRow(i*unit) / unit
				copy(ordered[i*stride:(i+1)*stride], data[j*stride:(j+1)*stride])
			}
			data = ordered
		}
		if _, err := w.Write(data); err != nil {
			return err
		}
	}
	return nil
}

func (p *planner) addBias(src, dst string, rows int) error {
	t, err := p.take(src, rows)
	if err != nil {
		return err
	}
	if t.DType != safetensors.F32 && t.DType != safetensors.F16 && t.DType != safetensors.BF16 {
		return fmt.Errorf("%s: expected floating point bias", src)
	}
	v := exportTensor{PlannedTensor: gguf.PlannedTensor{Name: dst, Dims: []uint64{uint64(rows)}, DType: gguf.GGMLTypeF32}, weights: t.Raw}
	if t.DType != safetensors.F32 {
		v.sourceType = t.DType
	}
	p.output = append(p.output, v)
	return nil
}

func floatValue(raw []byte, typ safetensors.DType, i int) float32 {
	switch typ {
	case safetensors.F16:
		return numeric.F16ToF32(binary.LittleEndian.Uint16(raw[i*2:]))
	case safetensors.BF16:
		return math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16)
	default:
		return math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
}

func (t exportTensor) packAffine8(dst, codes, scales, biases []byte) error {
	for i := 0; i < len(codes); i += t.group {
		d := floatValue(scales, t.sourceType, i/t.group)
		m := floatValue(biases, t.sourceType, i/t.group)
		if !(finiteCoefficient(d) && finiteCoefficient(m)) {
			return fmt.Errorf("non-finite affine coefficients at column %d", i)
		}
		if t.DType == gguf.MLXAffine8 {
			for j := i; j < i+t.group; j += 32 {
				binary.LittleEndian.PutUint32(dst, math.Float32bits(d))
				binary.LittleEndian.PutUint32(dst[4:], math.Float32bits(m))
				copy(dst[8:40], codes[j:j+32])
				dst = dst[40:]
			}
		} else {
			for _, q := range codes[i : i+t.group] {
				binary.LittleEndian.PutUint32(dst, math.Float32bits(d*float32(q)+m))
				dst = dst[4:]
			}
		}
	}
	return nil
}

func finiteCoefficient(x float32) bool { return math.Float32bits(x)&0x7f800000 != 0x7f800000 }

func widen(src []byte, typ safetensors.DType) []byte {
	raw := make([]byte, len(src)*2)
	for i := range len(src) / 2 {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(floatValue(src, typ, i)))
	}
	return raw
}
