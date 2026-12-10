package engine

import (
	"context"
	"fmt"
	"math"
	"sync"
)

// This file implements the FastConformer encoder's per-block forward pass
// -- see parakeet.go's doc comment, point 3. Full (non-causal) attention
// over the whole clip: this is an offline-transcription implementation
// (asr.encoder.att_context_style=="regular", asr.encoder.cache_supported
// ==false in the checkpoint inspected -- no streaming/chunked masking is
// implemented here).
//
// Every linear projection below batches all T timesteps into one
// blasMatvecBatch call instead of looping Weight.MatvecInto per row: on
// Darwin+cgo this reaches Accelerate's GEMM kernel (the same win
// prepareVoxtralStreamWeights/blasMatvecBatch already give Voxtral's
// encoder), and even on the portable fallback matvecBatch amortizes
// dispatch overhead and parallelizes across the weight's rows. See
// parakeet_bench_test.go for the before/after numbers.
//
// The relative-position attention (ESPnet/NeMo's RelPositionMultiHeadAttention,
// itself Transformer-XL's formulation) is implemented via a direct index
// derivation rather than PyTorch's pad/reshape/drop "rel_shift" trick:
// given query position q and key position k (0-indexed, T total positions),
// the positional-score row NeMo's rel_shift would select is
// rawPosScore[q][(T-1)-q+k] -- derived and boundary-checked (q=0,k=0 ->
// relative offset 0 -> the table's middle row; q=0,k=T-1 -> offset -(T-1);
// q=T-1,k=0 -> offset +(T-1), matching RelPositionalEncoding's own
// descending-from-(T-1)-to-(T-1) position ordering) rather than mechanically
// replicated, since an off-by-one here would misalign every attention score
// silently rather than error. The per-head dot products and weighted sums
// use DotF32/AxpyF32 (this codebase's SIMD kernels) instead of scalar Go
// loops over headDim.

// weightRows returns a Weight's output row count for a matvec over an input
// of length cols. Rows/Cols are only populated on raw (quantized or lazy
// scalar) weights; an owned F32 weight such as the Parakeet GGUF projections
// infers its row count from len(F32)/cols instead (see
// Weight's doc comment), so batched callers that need to pre-size an output
// buffer before calling blasMatvecBatch/matvecBatch must compute it the same
// way MatvecInto does internally rather than reading w.Rows directly.
func weightRows(w Weight, cols int) int {
	if cols == 0 {
		return 0
	}
	if w.F32 != nil {
		return len(w.F32) / cols
	}
	return w.Rows
}

// The largest Phonon encoder projection is 4096 × 1024. Expand only the
// current matrix into reusable scratch so the batched graph can still use
// the existing FP32 GEMM backend with packed or FP16 weights at rest.
const parakeetMaxProjectionElements = 4096 * 1024

type parakeetProjectionScratch struct{ values []float32 }

var parakeetProjectionPool = sync.Pool{New: func() any { return new(parakeetProjectionScratch) }}

func parakeetMatvecBatch(w Weight, xs, out [][]float32) {
	if len(xs) == 0 {
		return
	}
	if w.phononProjection == nil && (len(xs) < 2 || w.F32 != nil || w.Type != GGMLTypeF16 || w.Cols <= 0 || w.Rows <= 0 ||
		w.Rows > parakeetMaxProjectionElements/w.Cols || w.Rows > len(w.Raw)/2/w.Cols) {
		blasMatvecBatch(w, xs, out)
		return
	}
	n := w.Rows * w.Cols
	scratch := parakeetProjectionPool.Get().(*parakeetProjectionScratch)
	defer parakeetProjectionPool.Put(scratch)
	ensureLenNoClear(&scratch.values, n)
	if t := w.phononProjection; t != nil {
		parallelRowsBatched(w.Rows, func(start, end int) {
			t.DecodeFiveValueRows(scratch.values[start*w.Cols:end*w.Cols], start, end)
		})
	} else {
		for i, packed := range f16RowView(w.Raw, 0, n) {
			scratch.values[i] = F16ToF32(packed)
		}
	}
	blasMatvecBatch(Weight{F32: scratch.values}, xs, out)
}

// parakeetFeedForwardBatch runs one macaron half-step FFN module over all T
// timesteps at once: LayerNorm -> Linear -> Swish -> Linear, residual added
// with a 0.5 scale (the "half-step" in "Macaron-Net" -- Conformer's own term
// for this pattern).
func parakeetFeedForwardBatch(xs [][]float32, normW, normB []float32, lin1, lin2 Weight, eps float32) [][]float32 {
	t := len(xs)
	if t == 0 {
		return [][]float32{}
	}
	dModel := len(xs[0])
	normed := audioMatrixRows(t, dModel)
	for i := range xs {
		layerNormInto(xs[i], normW, normB, eps, &normed[i])
	}
	hiddenDim := weightRows(lin1, dModel)
	hidden := audioMatrixRows(t, hiddenDim)
	parakeetMatvecBatch(lin1, normed, hidden)
	// Rows are independent; keep the same Swish arithmetic in each element.
	// Small batches stay inline to avoid worker dispatch overhead.
	activate := func(start, end int) {
		for i := start; i < end; i++ {
			row := hidden[i]
			for j, v := range row {
				row[j] = siluExact(v)
			}
		}
	}
	if t >= 16 && hiddenDim >= 512 {
		parallelChunks(t, activate)
	} else {
		activate(0, t)
	}
	outDim := weightRows(lin2, hiddenDim)
	out := audioMatrixRows(t, outDim)
	parakeetMatvecBatch(lin2, hidden, out)
	for i := range out {
		row := out[i][:len(xs[i])]
		oi := out[i]
		for j := range row {
			row[j] = xs[i][j] + 0.5*oi[j]
		}
		out[i] = row
	}
	return out
}

// parakeetConvModule runs the Conformer convolution module over the full
// sequence [T][DModel]: LayerNorm -> pointwise_conv1 (DModel->2*DModel) ->
// GLU -> depthwise_conv (causal-free, same-padding, groups=DModel) ->
// batch_norm (eval-mode: running stats, no batch statistics) -> Swish ->
// pointwise_conv2 (DModel->DModel), residual added. The two pointwise convs
// are 1x1, i.e. per-timestep matvecs, so they batch across T the same way
// the FFN's linear layers do.
func parakeetConvModule(xs [][]float32, conv ParakeetEncoderConvLayer, normW, normB []float32, dModel, kernel int, eps float32) [][]float32 {
	t := len(xs)
	if t == 0 {
		return [][]float32{}
	}
	normed := audioMatrixRows(t, dModel)
	for i := range xs {
		layerNormInto(xs[i], normW, normB, eps, &normed[i])
	}

	expandedDim := weightRows(conv.PointwiseConv1, dModel)
	expanded := audioMatrixRows(t, expandedDim)
	parakeetMatvecBatch(conv.PointwiseConv1, normed, expanded)

	half := expandedDim / 2
	glu := audioMatrixRows(t, half)
	for i := range glu {
		row := glu[i]
		ex := expanded[i]
		for c := 0; c < half; c++ {
			gate := 1 / (1 + float32(math.Exp(float64(-ex[half+c]))))
			row[c] = ex[c] * gate
		}
		glu[i] = row
	}

	// Depthwise conv: same-padding (pad = (kernel-1)/2 on each side, kernel
	// is odd -- 9 for this checkpoint), one independent 1D kernel per
	// channel (groups==DModel), no bias (none shipped -- batch_norm
	// supplies the additive term instead).
	pad := (kernel - 1) / 2
	dwOut := audioMatrixRows(t, dModel)
	for c := 0; c < dModel; c++ {
		k := conv.DepthwiseConv[c*kernel : (c+1)*kernel]
		for ti := 0; ti < t; ti++ {
			var sum float32
			for ki := 0; ki < kernel; ki++ {
				si := ti - pad + ki
				if si < 0 || si >= t {
					continue
				}
				sum += glu[si][c] * k[ki]
			}
			dwOut[ti][c] = sum
		}
	}

	// Batch norm in eval mode: normalize with the checkpoint's running
	// mean/var (never batch statistics -- there is no "batch" at
	// inference), then affine scale/shift, then Swish.
	std := make([]float32, dModel)
	for c := range std {
		std[c] = float32(math.Sqrt(float64(conv.BatchNormVar[c]) + 1e-5))
	}
	for i := range dwOut {
		row := dwOut[i]
		for c := range row {
			normed := (row[c] - conv.BatchNormMean[c]) / std[c]
			row[c] = siluExact(normed*conv.BatchNormWeight[c] + conv.BatchNormBias[c])
		}
	}

	projDim := weightRows(conv.PointwiseConv2, dModel)
	proj := audioMatrixRows(t, projDim)
	parakeetMatvecBatch(conv.PointwiseConv2, dwOut, proj)

	for i := range proj {
		row := proj[i][:dModel]
		for c := range row {
			row[c] = xs[i][c] + row[c]
		}
		proj[i] = row
	}
	return proj
}

// parakeetRelPosSelfAttention runs one Conformer block's relative-position
// multi-head self-attention over the full sequence, full (non-causal)
// attention. posEnc is the encoder's whole precomputed table
// (ParakeetEncoderWeights.PosEnc, flat [PosEncMaxLen][DModel], row r =
// relative position (PosEncMaxLen/2)-r since the table's odd length
// 2*L-1 centers on L-1); this function extracts and projects only the
// 2*T-1 rows a sequence of length T actually needs.
func parakeetRelPosSelfAttention(xs [][]float32, attn ParakeetEncoderAttention, normW, normB []float32, nHeads, headDim int, posEnc []float32, posEncMaxLen int, eps float32) ([][]float32, error) {
	t := len(xs)
	center := posEncMaxLen / 2 // row index of relative position 0
	if t-1 > center {
		return nil, fmt.Errorf("parakeet attention: sequence length %d exceeds the positional encoding table's range (max relative position %d)", t, center)
	}
	dModel := nHeads * headDim
	if t == 0 {
		return [][]float32{}, nil
	}

	normed := audioMatrixRows(t, len(xs[0]))
	for i := range xs {
		layerNormInto(xs[i], normW, normB, eps, &normed[i])
	}

	q := audioMatrixRows(t, dModel)
	k := audioMatrixRows(t, dModel)
	v := audioMatrixRows(t, dModel)
	parakeetMatvecBatch(attn.LinearQ, normed, q)
	parakeetMatvecBatch(attn.LinearK, normed, k)
	parakeetMatvecBatch(attn.LinearV, normed, v)

	// Project the 2T-1 positional rows [center-(T-1) : center+(T-1)]
	// (inclusive), i.e. relative positions from +(T-1) down to -(T-1),
	// through linear_pos (no bias).
	posStart := center - (t - 1)
	posLen := 2*t - 1
	posRows := make([][]float32, posLen)
	for i := 0; i < posLen; i++ {
		posRows[i] = posEnc[(posStart+i)*dModel : (posStart+i+1)*dModel]
	}
	posProj := audioMatrixRows(posLen, dModel)
	parakeetMatvecBatch(attn.LinearPos, posRows, posProj)

	scale := float32(1 / math.Sqrt(float64(headDim)))
	out := audioMatrixRows(t, dModel)
	// Heads read the same projections and write disjoint output columns.
	attend := func(first, end int) {
		scratch := attnScoresPool.Get().(*[]float32)
		ensureLenNoClear(scratch, t+2*headDim)
		defer attnScoresPool.Put(scratch)
		scores := (*scratch)[:t]
		qu, qv := (*scratch)[t:t+headDim], (*scratch)[t+headDim:]
		for h := first; h < end; h++ {
			off := h * headDim
			uBias := attn.PosBiasU[off : off+headDim]
			vBias := attn.PosBiasV[off : off+headDim]
			for qi := 0; qi < t; qi++ {
				qh := q[qi][off : off+headDim]
				for d := 0; d < headDim; d++ {
					qu[d] = qh[d] + uBias[d]
					qv[d] = qh[d] + vBias[d]
				}
				maxScore := negMaxF32
				for ki := 0; ki < t; ki++ {
					kh := k[ki][off : off+headDim]
					ac := DotF32(qu, kh)
					// See this file's doc comment: rawPosScore index for
					// (qi,ki) is (t-1)-qi+ki within the posProj rows this
					// function already extracted (index 0 == relative
					// position +(T-1)).
					ph := posProj[(t-1)-qi+ki][off : off+headDim]
					bd := DotF32(qv, ph)
					s := (ac + bd) * scale
					scores[ki] = s
					if s > maxScore {
						maxScore = s
					}
				}
				var sum float32
				for ki := 0; ki < t; ki++ {
					e := fastExpF32(scores[ki] - maxScore)
					scores[ki] = e
					sum += e
				}
				inv := float32(1)
				if sum > 0 {
					inv = 1 / sum
				}
				ctx := out[qi][off : off+headDim]
				for ki := 0; ki < t; ki++ {
					wgt := scores[ki] * inv
					if wgt == 0 {
						continue
					}
					AxpyF32(ctx, wgt, v[ki][off:off+headDim])
				}
			}
		}
	}
	if t >= 32 && nHeads > 1 {
		parallelChunks(nHeads, attend)
	} else {
		attend(0, nHeads)
	}

	proj := audioMatrixRows(t, dModel)
	parakeetMatvecBatch(attn.LinearOut, out, proj)
	for i, row := range proj {
		for c := range row {
			row[c] = xs[i][c] + row[c]
		}
	}
	return proj, nil
}

// ParakeetEncode runs the full FastConformer encoder: the mel frontend,
// dw_striding subsampling, then every Conformer block, returning one
// DModel-wide embedding per output frame (row-major [T][DModel]).
func ParakeetEncode(cfg ParakeetConfig, w ParakeetWeights, samples []float32) ([][]float32, error) {
	return parakeetEncodeContext(context.Background(), cfg, w, samples)
}

func parakeetEncodeContext(ctx context.Context, cfg ParakeetConfig, w ParakeetWeights, samples []float32) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	mel, nFrames, err := parakeetLogMelSpectrogram(cfg.Preprocessor, w.MelFilterbank, samples)
	if err != nil {
		return nil, fmt.Errorf("parakeet encode: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	flat, outT, err := parakeetSubsample(cfg, w.Encoder, mel, nFrames)
	if err != nil {
		return nil, fmt.Errorf("parakeet encode: %w", err)
	}
	dModel := cfg.Encoder.DModel
	xs := make([][]float32, outT)
	for i := range xs {
		end := (i + 1) * dModel
		xs[i] = flat[i*dModel : end : end]
	}

	for li := range w.Encoder.Layers {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		layer := &w.Encoder.Layers[li]
		xs2 := parakeetFeedForwardBatch(xs, layer.NormFeedForward1Weight, layer.NormFeedForward1Bias, layer.FeedForward1Linear1, layer.FeedForward1Linear2, cfg.Encoder.Epsilon)
		xs3, err := parakeetRelPosSelfAttention(xs2, layer.SelfAttn, layer.NormSelfAttWeight, layer.NormSelfAttBias, cfg.Encoder.NHeads, cfg.Encoder.HeadDim, w.Encoder.PosEnc, w.Encoder.PosEncMaxLen, cfg.Encoder.Epsilon)
		if err != nil {
			return nil, fmt.Errorf("parakeet encode: layer %d: %w", li, err)
		}
		xs4 := parakeetConvModule(xs3, layer.Conv, layer.NormConvWeight, layer.NormConvBias, dModel, cfg.Encoder.ConvKernelSize, cfg.Encoder.Epsilon)
		xs5 := parakeetFeedForwardBatch(xs4, layer.NormFeedForward2Weight, layer.NormFeedForward2Bias, layer.FeedForward2Linear1, layer.FeedForward2Linear2, cfg.Encoder.Epsilon)
		for i := range xs5 {
			layerNormInto(xs5[i], layer.NormOutWeight, layer.NormOutBias, cfg.Encoder.Epsilon, &xs5[i])
		}
		xs = xs5
	}
	return xs, nil
}
