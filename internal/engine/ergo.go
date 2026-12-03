package engine

import "fmt"

const ergoArch = "ergo"

type ergoResidualScales struct {
	attention, ffn []float32
}

type ergoExpertNorms struct {
	routed Weight
	shared []float32
	eps    float32
}

func validateErgoConfig(c Config, tensors int) error {
	if c.NLayers > tensors/10 || c.SlidingWindow <= 0 || len(c.SWAPattern) != c.NLayers ||
		c.NKVHeads <= 0 || c.NHeads%c.NKVHeads != 0 || c.HeadDim != c.ValueDim ||
		c.HeadDim <= 0 || c.HeadDim%2 != 0 || c.RopeDimensionCount != c.HeadDim ||
		c.ParallelResidual || c.LeadingDenseBlockCount > c.NLayers ||
		!finite32(c.RMSNormEps) || c.RMSNormEps <= 0 {
		return fmt.Errorf("ergo: invalid attention, residual or layer geometry")
	}
	if c.LeadingDenseBlockCount < c.NLayers && (c.ExpertCount <= 0 ||
		c.ExpertUsedCount <= 0 || c.ExpertUsedCount > c.ExpertCount ||
		(c.ExpertGatingFunc != 0 && c.ExpertGatingFunc != deepSeekExpertGatingSigmoid)) {
		return fmt.Errorf("ergo: invalid sigmoid expert routing")
	}
	return nil
}

func loadErgoResiduals(data []byte, offset, index int, c Config, tensors map[string]TensorInfo, sizes map[string]int, layer *LayerWeights) error {
	prefix := fmt.Sprintf("blk.%d.", index)
	if (index < c.LeadingDenseBlockCount) != (layer.MoE == nil) {
		return fmt.Errorf("ergo: %sFFN layout disagrees with leading_dense_block_count", prefix)
	}
	if len(layer.AttnNorm) != c.Dim || len(layer.FFNNorm) != c.Dim ||
		len(layer.PostAttnNorm) != c.Dim || len(layer.PostFFNNorm) != c.Dim ||
		len(layer.AttnQNorm) != c.HeadDim || len(layer.AttnKNorm) != c.HeadDim {
		return fmt.Errorf("ergo: %smissing or invalid attention or FFN norm", prefix)
	}
	attention, err := loadErgoVector(data, offset, prefix+"attn_resid_scale.weight", c.Dim, tensors, sizes)
	if err != nil {
		return err
	}
	ffn, err := loadErgoVector(data, offset, prefix+"ffn_resid_scale.weight", c.Dim, tensors, sizes)
	if err != nil {
		return err
	}
	if layer.MoE == nil && (!ergoMatrixShape(tensors[prefix+"ffn_up.weight"], c.Dim, c.HiddenDim) || !ergoMatrixShape(tensors[prefix+"ffn_down.weight"], c.HiddenDim, c.Dim)) {
		return fmt.Errorf("ergo: %sinvalid dense FFN dimensions", prefix)
	}
	if !ergoMatrixShape(tensors[prefix+"attn_output.weight"], c.NHeads*c.ValueDim, c.Dim) {
		return fmt.Errorf("ergo: %sinvalid attention output projection", prefix)
	}
	qRows, kvRows := c.NHeads*c.HeadDim, c.NKVHeads*c.HeadDim
	if layer.HasQKV {
		if !ergoMatrixShape(tensors[prefix+"attn_qkv.weight"], c.Dim, qRows+2*kvRows) {
			return fmt.Errorf("ergo: %sinvalid fused QKV projection", prefix)
		}
	} else if !ergoMatrixShape(tensors[prefix+"attn_q.weight"], c.Dim, qRows) ||
		!ergoMatrixShape(tensors[prefix+"attn_k.weight"], c.Dim, kvRows) || !ergoMatrixShape(tensors[prefix+"attn_v.weight"], c.Dim, kvRows) {
		return fmt.Errorf("ergo: %sinvalid Q/K/V projections", prefix)
	}
	layer.ergoResidual = &ergoResidualScales{attention: attention, ffn: ffn}
	return nil
}

func ergoMatrixShape(t TensorInfo, cols, rows int) bool {
	return cols > 0 && rows > 0 && len(t.Dims) == 2 && t.Dims[0] == uint64(cols) && t.Dims[1] == uint64(rows)
}

func loadErgoVector(data []byte, offset int, name string, length int, tensors map[string]TensorInfo, sizes map[string]int) ([]float32, error) {
	v, err := loadF32Vec(data, offset, name, tensors, sizes)
	if err != nil {
		return nil, err
	}
	if len(v) != length {
		return nil, fmt.Errorf("ergo: %s has %d values, expected %d", name, len(v), length)
	}
	return v, nil
}

func loadErgoExperts(data []byte, offset int, prefix string, c Config, tensors map[string]TensorInfo, sizes map[string]int, borrow, lazy bool, load func(string) (Weight, error)) (*SparseMoEWeights, error) {
	router, err := load(prefix + "ffn_gate_inp.weight")
	if err != nil {
		return nil, err
	}
	if !ergoMatrixShape(tensors[prefix+"ffn_gate_inp.weight"], c.Dim, c.ExpertCount) {
		return nil, fmt.Errorf("ergo: %sinvalid router dimensions", prefix)
	}
	correction, err := loadErgoVector(data, offset, prefix+"exp_probs_b.bias", c.ExpertCount, tensors, sizes)
	if err != nil {
		return nil, err
	}
	up, err := loadExpertWeight(data, offset, prefix+"ffn_up_exps.weight", tensors, sizes, borrow, lazy)
	if err != nil {
		return nil, err
	}
	down, err := loadExpertWeight(data, offset, prefix+"ffn_down_exps.weight", tensors, sizes, borrow, lazy)
	if err != nil {
		return nil, err
	}
	if err := validateExpertWeight(prefix+"ffn_up_exps.weight", up, c.Dim, up.Output, c.ExpertCount); err != nil {
		return nil, err
	}
	if err := validateExpertWeight(prefix+"ffn_down_exps.weight", down, up.Output, c.Dim, c.ExpertCount); err != nil {
		return nil, err
	}
	info := tensors[prefix+"ffn_post_exp_norm.weight"]
	if !ergoMatrixShape(info, c.Dim, c.ExpertCount) {
		return nil, fmt.Errorf("ergo: %sinvalid expert output norms", prefix)
	}
	routedNorm, err := loadWeight(data, offset, prefix+"ffn_post_exp_norm.weight", tensors, sizes, false, borrow, false, false, lazy)
	if err != nil {
		return nil, err
	}
	sharedNorm, err := loadErgoVector(data, offset, prefix+"ffn_post_shexp_norm.weight", c.Dim, tensors, sizes)
	if err != nil {
		return nil, err
	}
	sharedUp, err := load(prefix + "ffn_up_shexp.weight")
	if err != nil {
		return nil, err
	}
	sharedDown, err := load(prefix + "ffn_down_shexp.weight")
	if err != nil {
		return nil, err
	}
	sharedDims := tensors[prefix+"ffn_up_shexp.weight"].Dims
	if len(sharedDims) != 2 || !ergoMatrixShape(tensors[prefix+"ffn_up_shexp.weight"], c.Dim, int(sharedDims[1])) ||
		!ergoMatrixShape(tensors[prefix+"ffn_down_shexp.weight"], int(sharedDims[1]), c.Dim) {
		return nil, fmt.Errorf("ergo: %sinvalid shared expert dimensions", prefix)
	}
	return &SparseMoEWeights{
		Router: router, RouterCorrectionBias: correction,
		Up: up, Down: down, ExpertUsed: c.ExpertUsedCount,
		RoutingSigmoid: true, NormalizeTopK: c.ExpertWeightsNorm, Scale: c.ExpertWeightsScale,
		SharedUp: &sharedUp, SharedDown: &sharedDown,
		ergo: &ergoExpertNorms{routed: routedNorm, shared: sharedNorm, eps: c.RMSNormEps},
	}, nil
}

func ergoReluSquared(values []float32) {
	for i, value := range values {
		value = max(0, value)
		values[i] = value * value
	}
}

func ergoDenseFFN(up, down Weight, x []float32, hidden, out *[]float32) {
	up.MatvecInto(x, hidden)
	ergoReluSquared(*hidden)
	down.MatvecInto(*hidden, out)
}

func ergoExpertsForward(w *SparseMoEWeights, x []float32, selected []ExpertScore, routing []float32, buf *DecodeBuffer) {
	for i, choice := range selected {
		expert := choice.Index
		expertMatvecInto(w.Up, expert, x, &buf.Hidden, &buf.ExpertRow)
		ergoReluSquared(buf.Hidden)
		expertMatvecInto(w.Down, expert, buf.Hidden, &buf.MOE, &buf.ExpertRow)
		w.ergo.routed.RowInto(expert, w.Down.Output, &buf.ExpertRow)
		rmsNormInto(buf.MOE, buf.ExpertRow, w.ergo.eps, &buf.MOE)
		sparseMoEAccumulate(w, expert, routing[i], buf.Proj, buf.MOE)
	}
	ergoDenseFFN(*w.SharedUp, *w.SharedDown, x, &buf.Hidden, &buf.MOE)
	rmsNormInto(buf.MOE, w.ergo.shared, w.ergo.eps, &buf.MOE)
	addInPlace(buf.Proj, buf.MOE)
}
