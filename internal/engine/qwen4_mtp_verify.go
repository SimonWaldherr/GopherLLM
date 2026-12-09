package engine

import (
	"context"
	"fmt"
	"os"
)

// QSA appends keys and completed index pools. Rewinding its logical length and
// unfinished pool is sufficient: later attention cannot see abandoned rows.
type qwen4QSABoundary struct {
	next int
	tail []float32
}

func (s *qwen4QSABoundary) save(c *qwen4QSACache) {
	s.next = c.next
	ensureLenNoClear(&s.tail, len(c.tail))
	copy(s.tail, c.tail)
}

func (s *qwen4QSABoundary) restore(c *qwen4QSACache) {
	c.next = s.next
	ensureLenNoClear(&c.tail, len(s.tail))
	copy(c.tail, s.tail)
}

type qwen4TargetBoundary struct {
	delta               *Qwen35Cache
	qsa                 []qwen4QSABoundary
	next                int
	tokens              [qwen4PLEMaxNGram - 1]uint32
	tokenCount          int
	conv                []float32
	convNext, convCount int
	residual, hidden    []float32
	pending             []float32
}

func qwen4CheckpointBytes(state *qwen4State, b *DecodeBuffer, draft *qwen4DraftState) int64 {
	n := state.delta.bytes() + int64(len(state.ple.conv)+len(b.qwen4.residual)+len(b.XN)+len(draft.pending))*4
	for i := range state.qsa {
		n += int64(len(state.qsa[i].tail)) * 4
	}
	return n
}

func (s *qwen4TargetBoundary) save(state *qwen4State, b *DecodeBuffer, draft *qwen4DraftState) {
	state.delta.snapshotInto(&s.delta)
	if len(s.qsa) != len(state.qsa) {
		s.qsa = make([]qwen4QSABoundary, len(state.qsa))
	}
	for i := range state.qsa {
		s.qsa[i].save(&state.qsa[i])
	}
	s.next = state.next
	p := &state.ple
	s.tokens, s.tokenCount = p.tokens, p.tokenCount
	s.convNext, s.convCount = p.convNext, p.convCount
	ensureLenNoClear(&s.conv, len(p.conv))
	copy(s.conv, p.conv)
	ensureLenNoClear(&s.residual, len(b.qwen4.residual))
	copy(s.residual, b.qwen4.residual)
	ensureLenNoClear(&s.hidden, len(b.XN))
	copy(s.hidden, b.XN)
	ensureLenNoClear(&s.pending, len(draft.pending))
	copy(s.pending, draft.pending)
}

func (s *qwen4TargetBoundary) restore(state *qwen4State, b *DecodeBuffer, draft *qwen4DraftState) {
	state.delta.restore(s.delta)
	for i := range state.qsa {
		s.qsa[i].restore(&state.qsa[i])
	}
	state.next = s.next
	p := &state.ple
	p.tokens, p.tokenCount = s.tokens, s.tokenCount
	p.convNext, p.convCount = s.convNext, s.convCount
	copy(p.conv, s.conv)
	copy(b.qwen4.residual, s.residual)
	copy(b.XN, s.hidden)
	copy(draft.pending, s.pending)
}

type qwen4DraftBlock struct {
	boundary             qwen4TargetBoundary
	draftBase, draftSeed qwen4QSABoundary
	inputs               [speculativeMaxPositions]uint32
	history              [speculativeMaxPositions][repeatPenaltyWindow]uint32
	recent               [speculativeMaxPositions][]uint32
	hidden               [][]float32
	head, outputInput    []float32
	predictions          []uint32
	start, count         int
	active               bool
}

func (r *Runner) qwen4BlockVerificationEnabled() bool {
	return !r.outOfCore && os.Getenv("GOPHERLLM_NO_BLOCK_VERIFY") == ""
}

func (r *Runner) canVerifyQwen4Block(cache *KVCache, b *DecodeBuffer, draft *qwen4DraftState) bool {
	if r.kind != loadedQwen4 || r.qwen4.draft == nil || !r.qwen4BlockVerificationEnabled() ||
		cache == nil || cache.qwen4 == nil || b.qwen4 == nil || draft == nil {
		return false
	}
	probe := r.qwen4.mtpMemoryNormal
	if probe == nil {
		probe = qwen4MemoryPressureNormal
	}
	checkpoint := qwen4CheckpointBytes(cache.qwen4, b, draft)
	return checkpoint <= speculativeMaxCheckpointBytes && checkpoint < r.qwen4.cacheBudget && probe() &&
		cache.MaxLen <= qwen4MaxContext(r.config, r.qwen4, r.qwen4.cacheBudget-checkpoint)
}

func (s *qwen4DraftState) prepareBlock(ctx context.Context, r *Runner, cache *KVCache, b *DecodeBuffer, seed uint32, pos int, drafts, recent []uint32, penalty float32) error {
	block := &s.block
	if block.active || len(drafts) == 0 || len(drafts) >= speculativeMaxPositions || pos != cache.qwen4.next ||
		pos < 0 || pos > cache.MaxLen || len(drafts)+1 > cache.MaxLen-pos {
		return fmt.Errorf("Qwen4 speculative verification requires a bounded contiguous block")
	}
	block.start, block.count = pos, len(drafts)+1
	block.inputs[0] = seed
	copy(block.inputs[1:], drafts)
	block.boundary.save(cache.qwen4, b, s)
	block.active = true
	if err := ctx.Err(); err != nil {
		s.abortBlock(cache, b)
		return err
	}
	r.qwen4.ple.prefetch(block.inputs[:block.count], &cache.qwen4.ple)
	if err := r.prefillQwen4Chunk(ctx, cache.qwen4, b.qwen4, b, block.inputs[:block.count], pos, 0); err != nil {
		s.abortBlock(cache, b)
		return err
	}
	wide, dim := r.config.Dim*r.qwen4.streams, r.config.Dim
	block.hidden = reuseBatchViews(&block.head, &block.hidden, block.count, dim)
	residual := b.qwen4.residual
	for i := 0; i < block.count; i++ {
		b.qwen4.residual = b.qwen4.prefill.residual[i*wide : (i+1)*wide]
		qwen4HCMix(&r.qwen4.head, r.config, r.qwen4.streams, r.qwen4.lowRank, b.qwen4)
		copy(block.hidden[i], b.qwen4.mixed)
		history := block.history[i][:0]
		if i == 0 {
			history = append(history, recent[max(0, len(recent)-repeatPenaltyWindow):]...)
		} else {
			previous := block.recent[i-1]
			history = append(history, previous[max(0, len(previous)+1-repeatPenaltyWindow):]...)
			history = append(history, block.inputs[i])
		}
		block.recent[i] = history
	}
	b.qwen4.residual = residual
	copy(b.XN, block.hidden[block.count-1])
	greedyBatchOutput(r.config, ModelWeights{Output: r.qwen4.output}, b, block.hidden, block.recent[:block.count], penalty, &block.predictions, &block.outputInput)
	if err := ctx.Err(); err != nil {
		s.abortBlock(cache, b)
		return err
	}
	return nil
}

func (s *qwen4DraftState) abortBlock(cache *KVCache, b *DecodeBuffer) {
	if !s.block.active {
		return
	}
	s.block.boundary.restore(cache.qwen4, b, s)
	s.block.draftBase.restore(&s.attention)
	s.block.active = false
}

// Reconcile the accepted target inputs, including the seed. NextN rows beyond
// the seed were paired with estimated residuals and must be replaced with real
// target boundaries even when every proposed token happened to be correct.
func (s *qwen4DraftState) finishBlock(ctx context.Context, r *Runner, cache *KVCache, b *DecodeBuffer, keep int) error {
	block := &s.block
	if !block.active || keep < 1 || keep > block.count {
		return fmt.Errorf("Qwen4 speculative verification has an invalid commit boundary")
	}
	if err := ctx.Err(); err != nil {
		s.abortBlock(cache, b)
		return err
	}
	if keep < block.count {
		block.boundary.restore(cache.qwen4, b, s)
	}
	s.block.draftSeed.restore(&s.attention)
	wide := r.config.Dim * r.qwen4.streams
	for i, token := range block.inputs[:keep] {
		if err := ctx.Err(); err != nil {
			s.abortBlock(cache, b)
			return err
		}
		actual := b.qwen4.prefill.residual[i*wide : (i+1)*wide]
		if keep < block.count {
			r.forwardQwen4Body(cache, b, token, block.start+i)
			actual = b.qwen4.residual
		}
		if i > 0 {
			s.step(r, token, block.start+i)
		}
		copy(s.pending, actual)
	}
	if err := ctx.Err(); err != nil {
		s.abortBlock(cache, b)
		return err
	}
	block.active = false
	return nil
}

func (r *Runner) prefillQwen4Draft(ctx context.Context, cache *KVCache, b *DecodeBuffer, draft *qwen4DraftState, tokens []uint32, logits *[]float32) error {
	state, scratch := r.qwen4Workspace(cache, b, 0)
	wide := r.config.Dim * r.qwen4.streams
	for first := 0; first < len(tokens); first += qwen4PLEPrefetchSpan {
		end := min(first+qwen4PLEPrefetchSpan, len(tokens))
		r.prefetchQwen4Prompt(cache, tokens, first)
		if err := r.prefillQwen4Chunk(ctx, state, scratch, b, tokens[first:end], first, 0); err != nil {
			state.device.reset()
			cache.qwen4 = nil
			return err
		}
		for i, token := range tokens[first:end] {
			if err := ctx.Err(); err != nil {
				state.device.reset()
				cache.qwen4 = nil
				return err
			}
			draft.step(r, token, first+i)
			copy(draft.pending, scratch.prefill.residual[i*wide:(i+1)*wide])
		}
	}
	r.finishQwen4Body(scratch, b)
	if logits != nil {
		ProjectLogitsInto(r.config, ModelWeights{Output: r.qwen4.output}, b, logits)
	}
	return ctx.Err()
}
