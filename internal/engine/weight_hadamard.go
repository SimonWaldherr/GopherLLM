package engine

import (
	"fmt"
	"math"
	"strings"
	"sync"
)

const prismHadamardPrefix = "prism.hadamard."

// weightHadamard describes the input basis of a packed projection. For token
// lookup the inverse maps the packed embedding row back to the model basis.
type weightHadamard struct {
	signs []float32
	block int
	scale float32
	metal *metalHadamardSigns
}

func hasWeightHadamard(gguf *GGUFFile) bool {
	for key := range gguf.Metadata {
		if strings.HasPrefix(key, prismHadamardPrefix) {
			return true
		}
	}
	return false
}

func parseWeightHadamard(gguf *GGUFFile) (map[string]*weightHadamard, error) {
	if !hasWeightHadamard(gguf) {
		return nil, nil
	}
	meta := gguf.Metadata
	version, _ := meta[prismHadamardPrefix+"version"].Value.(uint32)
	block, _ := meta[prismHadamardPrefix+"block_size"].Value.(uint32)
	if version != 1 || block < 2 || block&(block-1) != 0 {
		return nil, fmt.Errorf("Prism Hadamard: unsupported version %d or block size %d", version, block)
	}
	for key, want := range map[string]string{
		"transform": "normalized-sylvester-walsh-hadamard",
		"axis":      "input-last-dimension",
		"sign_mode": "explicit",
	} {
		if got, _ := gguf.GetString(prismHadamardPrefix + key); got != want {
			return nil, fmt.Errorf("Prism Hadamard: unsupported %s %q", key, got)
		}
	}
	widths, widthsOK := gguf.GetU32Array(prismHadamardPrefix + "sign_widths")
	signs, signsOK := meta[prismHadamardPrefix+"sign_values"].Value.([]MetaValue)
	if !widthsOK || !signsOK || len(widths) == 0 {
		return nil, fmt.Errorf("Prism Hadamard: missing sign widths or values")
	}
	byWidth := make(map[uint64]*weightHadamard, len(widths))
	scale := float32(1 / math.Sqrt(float64(block)))
	for _, width := range widths {
		if width == 0 || width > math.MaxInt32 || width%block != 0 || uint64(width) > uint64(len(signs)) || byWidth[uint64(width)] != nil {
			return nil, fmt.Errorf("Prism Hadamard: invalid or duplicate sign width %d", width)
		}
		segment := make([]float32, width)
		for i, value := range signs[:width] {
			sign, ok := value.Value.(int32)
			if !ok || (sign != -1 && sign != 1) {
				return nil, fmt.Errorf("Prism Hadamard: invalid sign %v at width %d", value.Value, width)
			}
			segment[i] = float32(sign)
		}
		byWidth[uint64(width)] = &weightHadamard{signs: segment, block: int(block), scale: scale}
		signs = signs[width:]
	}
	if len(signs) != 0 {
		return nil, fmt.Errorf("Prism Hadamard: excess sign values")
	}

	tensors := make(map[string]TensorInfo, len(gguf.Tensors))
	for _, tensor := range gguf.Tensors {
		if _, exists := tensors[tensor.Name]; exists {
			return nil, fmt.Errorf("Prism Hadamard: duplicate tensor %q", tensor.Name)
		}
		tensors[tensor.Name] = tensor
	}
	transforms := make(map[string]*weightHadamard)
	for _, key := range []string{"weight_names", "inverse_weight_names"} {
		inverse := key == "inverse_weight_names"
		value, present := meta[prismHadamardPrefix+key]
		if !present && inverse {
			continue
		}
		names, ok := value.AsStringArray()
		if !ok || (!inverse && len(names) == 0) {
			return nil, fmt.Errorf("Prism Hadamard: invalid %s", key)
		}
		for _, name := range names {
			tensor, present := tensors[name]
			if !present || len(tensor.Dims) != 2 || tensor.Dims[1] == 0 || tensor.DType != GGMLTypeQ2_0 ||
				inverse != (name == "token_embd.weight") || transforms[name] != nil {
				return nil, fmt.Errorf("Prism Hadamard: invalid %s entry %q", key, name)
			}
			transform := byWidth[tensor.Dims[0]]
			if transform == nil {
				return nil, fmt.Errorf("Prism Hadamard: missing signs for %q width %d", name, tensor.Dims[0])
			}
			transforms[name] = transform
		}
	}
	return transforms, nil
}

// apply rotates one activation (forward) or embedding row (inverse). src and
// dst may be the same row. The same signs may be reused across many weights.
func (h *weightHadamard) apply(dst, src []float32, inverse bool) {
	if len(src) != len(h.signs) || len(dst) != len(src) {
		panic("Prism Hadamard: mismatched activation width")
	}
	if inverse {
		copy(dst, src)
	} else {
		for i, sign := range h.signs {
			dst[i] = src[i] * sign
		}
	}
	for blockStart := 0; blockStart < len(dst); blockStart += h.block {
		block := dst[blockStart : blockStart+h.block]
		for half := 1; half < h.block; half *= 2 {
			for start := 0; start < h.block; start += 2 * half {
				left := block[start : start+half]
				right := block[start+half : start+2*half]
				for i, a := range left {
					b := right[i]
					left[i], right[i] = a+b, a-b
				}
			}
		}
	}
	if inverse {
		for i, sign := range h.signs {
			dst[i] *= h.scale * sign
		}
	} else {
		ScaleF32(dst, h.scale)
	}
}

var hadamardScratchPool = sync.Pool{New: func() any { return new([]float32) }}

func (h *weightHadamard) rotate(x []float32) *[]float32 {
	xr := hadamardScratchPool.Get().(*[]float32)
	ensureLenNoClear(xr, len(x))
	h.apply(*xr, x, false)
	return xr
}

type hadamardBatchScratch struct {
	flat []float32
	rows [][]float32
}

var hadamardBatchPool = sync.Pool{New: func() any { return new(hadamardBatchScratch) }}

func (h *weightHadamard) rotateBatch(xs [][]float32) *hadamardBatchScratch {
	scratch := hadamardBatchPool.Get().(*hadamardBatchScratch)
	rows := reuseBatchViews(&scratch.flat, &scratch.rows, len(xs), len(h.signs))
	for i, x := range xs {
		h.apply(rows[i], x, false)
	}
	return scratch
}

func (w Weight) matvecBatchHadamard(xs, outs [][]float32, useQ8 bool, output []float32) {
	scratch := w.hadamard.rotateBatch(xs)
	w.hadamard = nil
	matvecBatchWithQ8AndSlabs(w, scratch.rows, outs, useQ8, scratch.flat, output)
	hadamardBatchPool.Put(scratch)
}
