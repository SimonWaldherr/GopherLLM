package engine

import "context"

const qwen4PrefillMinBatch = 4

type qwen4PrefillScratch struct {
	residual, ffn, inject, result, qkvGate []float32
	rows, projected, betaAlpha             [qwen4PLEPrefetchSpan][]float32
	metalInputBatches, metalOutputBatches  int
	mixer                                  qwen4PrefillMixer
}

type qwen4PrefillMixer struct {
	normed, low, gate             []float32
	normedRows, lowRows, gateRows [][]float32
}

func (s *qwen4PrefillMixer) mix(m *qwen4HC, c Config, w *qwen4Weights, residual []float32, out [][]float32, inject []float32) {
	n, wide, rank := len(out), c.Dim*w.streams, w.lowRank
	normed := reuseBatchViews(&s.normed, &s.normedRows, n, wide)
	low := reuseBatchViews(&s.low, &s.lowRows, n, m.cat.Rows)
	gate := reuseBatchViews(&s.gate, &s.gateRows, n, wide)
	for i := range n {
		m.normalize(c, w.streams, residual[i*wide:(i+1)*wide], normed[i])
	}
	matvecBatchNoQ8(m.cat, normed, low)
	invStreams := 1 / float32(w.streams)
	for i, row := range low {
		ScaleF32(row, invStreams)
		copy(inject[i*w.streams:(i+1)*w.streams], row[rank:])
		for j := range row[:rank] {
			row[j] = siluExact(row[j])
		}
		low[i] = row[:rank:rank]
	}
	matvecBatchNoQ8(m.up, low, gate)
	for i, dst := range out {
		qwen4HCWeightedMix(dst, normed[i], gate[i], w.streams, invStreams)
	}
}

func qwen4PrefillQKVRows(layers []qwen4Layer) (rows int) {
	for i := range layers {
		l := &layers[i]
		if l.recurrent {
			rows = max(rows, l.qkvGate.Rows)
		} else {
			rows = max(rows, l.qsa.Q.Rows+l.qsa.K.Rows+l.qsa.V.Rows)
		}
	}
	return rows
}

func (r *Runner) prefillQwen4(ctx context.Context, cache *KVCache, b *DecodeBuffer, tokens []uint32, logits *[]float32) error {
	state, scratch := r.qwen4Workspace(cache, b, 0)
	scratch.prefill.metalInputBatches, scratch.prefill.metalOutputBatches = 0, 0
	chunked := len(tokens) >= qwen4PrefillMinBatch &&
		(r.qwen4.batchedExperts || qwen4PrefillQKVRows(r.qwen4.layers) > 0)
	if !chunked {
		for pos, token := range tokens {
			if err := ctx.Err(); err != nil {
				return err
			}
			r.prefetchQwen4Prompt(cache, tokens, pos)
			r.forwardQwen4Token(state, scratch, b, token, pos)
		}
	} else {
		for pos := 0; pos < len(tokens); pos += qwen4PLEPrefetchSpan {
			r.prefetchQwen4Prompt(cache, tokens, pos)
			end := min(len(tokens), pos+qwen4PLEPrefetchSpan)
			firstOutput := end - pos
			if end == len(tokens) {
				firstOutput--
			}
			if err := r.prefillQwen4Chunk(ctx, state, scratch, b, tokens[pos:end], pos, firstOutput); err != nil {
				// A partial chunk leaves layers at different positions.
				state.device.reset()
				cache.qwen4 = nil
				return err
			}
		}
	}
	r.finishQwen4Body(scratch, b)
	if logits != nil {
		ProjectLogitsInto(r.config, ModelWeights{Output: r.qwen4.output}, b, logits)
	}
	return nil
}

// Layer order batches independent projections and experts while recurrence
// and attention still advance token by token within each layer.
// Only residuals starting at firstOutput are consumed after the final layer.
func (r *Runner) prefillQwen4Chunk(ctx context.Context, state *qwen4State, scratch *qwen4Scratch, b *DecodeBuffer, tokens []uint32, pos, firstOutput int) error {
	c, w := r.config, &r.qwen4
	n, wide := len(tokens), c.Dim*w.streams
	metalPrefill := n >= qwen4PrefillMinBatch && r.qwen4MetalPrefillReady()
	// NextN and block verification consume every residual. Keep the existing
	// mixer for these paths and their per-token acceptance decisions.
	batchMixer := hasFastDotF32x4 && firstOutput > 0 && n >= qwen4PrefillMinBatch
	s := &scratch.prefill
	ensureLenNoClear(&s.residual, n*wide)
	ensureLenNoClear(&s.ffn, n*c.Dim)
	ensureLenNoClear(&s.inject, n*w.streams)
	ensureLenNoClear(&s.result, n*c.Dim)
	rows, projected := s.rows[:n], s.projected[:n]
	for i, token := range tokens {
		row := i * c.Dim
		rows[i] = s.ffn[row : row+c.Dim : row+c.Dim]
		r.qwen4Embedding(token, s.residual[i*wide:(i+1)*wide])
	}
	// The scalar workspace normally owns its own residual slice. Restore it
	// after temporarily pointing the mixer at each row of the input block.
	residual := scratch.residual
	defer func() { scratch.residual = residual }()
	for i := range w.layers {
		l := &w.layers[i]
		first := 0
		if i == len(w.layers)-1 {
			first = firstOutput
		}
		var attention *qwen4QSACache
		if !l.recurrent {
			attention = &state.qsa[l.slot]
		}
		batchDelta := n >= qwen4PrefillMinBatch && l.recurrent && l.qkvGate.Rows > 0
		batchQSA := n >= qwen4PrefillMinBatch && !l.recurrent && l.qsa.Q.Rows > 0
		batchAttention := batchDelta || batchQSA
		batchAttnMix := batchMixer && batchAttention && l.attn.cat.Cols != 0
		for j, token := range tokens {
			if err := ctx.Err(); err != nil {
				return err
			}
			scratch.residual = s.residual[j*wide : (j+1)*wide]
			if w.ple.enabled() && i == w.ple.layer {
				w.ple.step(scratch.residual, token, &state.ple, &scratch.ple, c.RMSNormEps)
			}
			if batchAttnMix {
				continue
			}
			if batchAttention {
				// Reuse the FFN input rows until attention consumes them.
				qwen4HCMix(&l.attn, c, w.streams, w.lowRank, scratch)
				copy(rows[j], scratch.mixed)
				copy(s.inject[j*w.streams:(j+1)*w.streams], scratch.inject)
			} else {
				l.forwardAttention(c, w, state.delta, attention, scratch, b, pos+j)
			}
		}
		if batchAttnMix {
			s.mixer.mix(&l.attn, c, w, s.residual, rows, s.inject)
		}
		if batchDelta {
			width := l.qkvGate.Rows
			ensureLenNoClear(&s.qkvGate, n*width)
			for j := range tokens {
				projected[j] = s.qkvGate[j*width : (j+1)*width : (j+1)*width]
			}
			// The FFN result slab is free until the experts run.
			betaAlpha := s.betaAlpha[:n]
			betaWidth := l.betaAlpha.Rows
			if betaWidth > 0 && betaWidth <= c.Dim {
				for j := range betaAlpha {
					betaAlpha[j] = s.result[j*betaWidth : (j+1)*betaWidth : (j+1)*betaWidth]
				}
			} else {
				clear(betaAlpha)
			}
			if metalPrefill && betaWidth > 0 && betaWidth <= c.Dim &&
				r.qwen4MetalPrefillInputs(i, s.ffn, s.qkvGate, s.result[:n*betaWidth], n) {
				s.metalInputBatches++
			} else {
				matvecBatchNoQ8(l.qkvGate, rows, projected)
				if betaWidth > 0 && betaWidth <= c.Dim {
					matvecBatchNoQ8(l.betaAlpha, rows, betaAlpha)
				}
			}
			for j, qkvGate := range projected {
				if err := ctx.Err(); err != nil {
					return err
				}
				cut := len(qkvGate) - c.SSMInner
				l.stepDeltaProjected(c, state.delta, rows[j], qkvGate[:cut], qkvGate[cut:], betaAlpha[j], scratch, b)
				// Recurrence has consumed this row. Reuse it for the output
				// projection's input and reuse the mixer rows for its output.
				if j >= first {
					projected[j] = qkvGate[:c.SSMInner:c.SSMInner]
					copy(projected[j], b.MambaY)
				}
			}
			if first == 0 && metalPrefill && r.qwen4MetalPrefillOutput(i, s.qkvGate, width, s.ffn, n) {
				s.metalOutputBatches++
			} else if first < n {
				matvecBatchNoQ8(l.delta.Out, projected[first:], rows[first:])
			}
		} else if batchQSA {
			if err := s.batchQSA(ctx, w.qsa, &l.qsa, attention, &scratch.qsa, rows, pos, first); err != nil {
				return err
			}
		}
		if first == n {
			continue
		}
		batchFFNMix := batchMixer && n-first >= qwen4PrefillMinBatch && l.ffn.cat.Cols != 0
		for j := first; j < n; j++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			scratch.residual = s.residual[j*wide : (j+1)*wide]
			inject := s.inject[j*w.streams : (j+1)*w.streams]
			if batchAttention {
				qwen4HCScatter(scratch.residual, rows[j], inject)
			}
			if batchFFNMix {
				continue
			}
			qwen4HCMix(&l.ffn, c, w.streams, w.lowRank, scratch)
			copy(rows[j], scratch.mixed)
			copy(inject, scratch.inject)
		}
		if batchFFNMix {
			s.mixer.mix(&l.ffn, c, w, s.residual[first*wide:], rows[first:], s.inject[first*w.streams:])
		}
		batched, err := inklingMetalExpertsPrefill(ctx, l.metalExperts, l.moe, rows[first:], s.ffn[first*c.Dim:], s.result[first*c.Dim:], b)
		if err != nil {
			return err
		}
		for j := first; j < n; j++ {
			output := s.result[j*c.Dim : (j+1)*c.Dim]
			if !batched {
				l.forwardMoE(rows[j], b)
				output = b.Proj
			}
			qwen4HCScatter(s.residual[j*wide:(j+1)*wide], output, s.inject[j*w.streams:(j+1)*w.streams])
		}
	}
	if firstOutput < n {
		ensureLenNoClear(&residual, wide)
		copy(residual, s.residual[(n-1)*wide:])
	}
	state.next += n
	return nil
}

func (s *qwen4PrefillScratch) batchQSA(ctx context.Context, c qwen4QSAConfig, w *qwen4QSALayer, cache *qwen4QSACache, scratch *qwen4QSAScratch, rows [][]float32, pos, firstOutput int) error {
	if err := qwen4QSAValidateStep(c, w, cache, len(rows[0]), len(rows[0]), pos); err != nil {
		return err
	}
	n, q, k, v := len(rows), w.Q.Rows, w.K.Rows, w.V.Rows
	width := q + k + v
	ensureLenNoClear(&s.qkvGate, n*width)
	projected := s.projected[:n]
	offset := 0
	for i, matrix := range [3]Weight{w.Q, w.K, w.V} {
		for j := range rows {
			start := j*width + offset
			end := start + matrix.Rows
			projected[j] = s.qkvGate[start:end:end]
		}
		first := 0
		if i == 0 {
			first = firstOutput // Discarded rows need K/V and their pooled index keys.
		}
		matvecBatchNoQ8(matrix, rows[first:], projected[first:])
		offset += matrix.Rows
	}
	for j, input := range rows {
		if err := ctx.Err(); err != nil {
			return err
		}
		data := s.qkvGate[j*width : (j+1)*width]
		query := data[:q]
		if j < firstOutput {
			query = nil
		}
		qwen4QSAAttend(c, w, cache, scratch, input, query, data[q:q+k], data[q+k:], pos+j)
		if j < firstOutput {
			continue
		}
		// Q/K/V are dead for this token. Keep the output projection input
		// in the same slab until the entire causal chunk is complete.
		attentionWidth := len(scratch.attention)
		projected[j] = data[:attentionWidth:attentionWidth]
		copy(projected[j], scratch.attention)
	}
	matvecBatchNoQ8(w.O, projected[firstOutput:], rows[firstOutput:])
	return nil
}
