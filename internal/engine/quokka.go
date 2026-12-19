package engine

import (
	"fmt"
	"math"
)

const quokkaArch = "quokka"

// Quokka replaces the residual stream once, after the designated block's FFN.
type quokkaRelay struct {
	weight Weight
	bias   []float32
}

func loadQuokkaRelay(dim int, tensors map[string]TensorInfo, load func(string) (Weight, error), vector func(string) ([]float32, error)) (*quokkaRelay, error) {
	w, b := tensors["relay.weight"].Dims, tensors["relay.bias"].Dims
	if len(w) != 2 || w[0] != uint64(dim) || w[1] != uint64(dim) || len(b) != 1 || b[0] != uint64(dim) {
		return nil, fmt.Errorf("quokka: expected %dx%d relay.weight and %d-element relay.bias", dim, dim, dim)
	}
	bias, err := vector("relay.bias")
	if err != nil {
		return nil, err
	}
	weight, err := load("relay.weight")
	if err != nil {
		return nil, err
	}
	return &quokkaRelay{weight, bias}, nil
}

func (r *quokkaRelay) apply(x []float32, scratch *[]float32) {
	r.weight.MatvecInto(x, scratch)
	copy(x, *scratch)
	addInPlace(x, r.bias)
}

// Recent llama.cpp exports concatenate whole row banks. Give the existing
// DeltaNet kernels separate views of the packed data, including on split mmaps.
func splitQwen35Projections(c Config, tensors map[string]TensorInfo, sizes map[string]int) error {
	split := func(name, a, b string, rowsA, rowsB int) error {
		info, ok := tensors[name]
		if !ok {
			return nil
		}
		_, hasA := tensors[a]
		_, hasB := tensors[b]
		if hasA || hasB || len(info.Dims) != 2 || info.Dims[0] != uint64(c.Dim) || rowsA <= 0 || rowsB <= 0 ||
			rowsA > math.MaxInt/c.Dim-rowsB || info.Dims[1] != uint64(rowsA+rowsB) || c.Dim%info.DType.BlockSize() != 0 {
			return fmt.Errorf("invalid fused projection %s: %v", name, info.Dims)
		}
		n, ok := info.DType.DataSize(c.Dim * (rowsA + rowsB))
		first, valid := info.DType.DataSize(c.Dim * rowsA)
		if !ok || !valid || n <= first || first <= 0 || sizes[name] < n || info.Offset > uint64(math.MaxInt-n) {
			return fmt.Errorf("invalid fused projection byte range for %s", name)
		}
		info.Name, info.Dims = a, []uint64{uint64(c.Dim), uint64(rowsA)}
		tensors[a], sizes[a] = info, first
		info.Name, info.Dims = b, []uint64{uint64(c.Dim), uint64(rowsB)}
		info.Offset += uint64(first)
		tensors[b], sizes[b] = info, n-first
		return nil
	}
	for i := range c.NLayers {
		p := fmt.Sprintf("blk.%d.", i)
		if err := split(p+"attn_qkv_gate.weight", p+"attn_qkv.weight", p+"attn_gate.weight", c.SSMInner+2*c.SSMGroups*c.SSMState, c.SSMInner); err != nil {
			return err
		}
		if err := split(p+"ssm_beta_alpha.weight", p+"ssm_beta.weight", p+"ssm_alpha.weight", c.SSMHeads, c.SSMHeads); err != nil {
			return err
		}
	}
	return nil
}
