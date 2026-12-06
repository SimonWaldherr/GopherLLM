package engine

import "context"

type qwen4DraftWeights struct {
	layer        qwen4Layer
	head         qwen4HC
	eh           Weight
	enorm, hnorm []float32
}

type qwen4DraftState struct {
	attention       qwen4QSACache
	scratch         qwen4Scratch
	buffer          DecodeBuffer
	pending, joined []float32
	forecast        []float32
	candidates      []uint32
	recent          []uint32
	block           qwen4DraftBlock
}

// step pairs the input token at pos with the target's residual streams from
// pos-1. Position zero uses a zero residual. Pending is updated only by the
// target, so a rejected prediction cannot enter the draft's attention cache.
func (s *qwen4DraftState) step(r *Runner, token uint32, pos int) {
	if len(s.pending) == 0 {
		s.pending = make([]float32, r.config.Dim*r.qwen4.streams)
	}
	s.stepFrom(r, token, pos, s.pending)
}

func (s *qwen4DraftState) stepFrom(r *Runner, token uint32, pos int, previous []float32) {
	c, w := r.config, &r.qwen4
	d := w.draft
	ensureLenNoClear(&s.joined, 2*c.Dim)
	ensureLenNoClear(&s.scratch.residual, c.Dim*w.streams)
	e := s.joined[:c.Dim:c.Dim]
	w.embedding.RowInto(int(token), c.Dim, &e)
	rmsNormInto(e, d.enorm, c.RMSNormEps, &e)
	for stream := range w.streams {
		start, end := stream*c.Dim, (stream+1)*c.Dim
		h := s.joined[c.Dim:]
		rmsNormInto(previous[start:end], d.hnorm[start:end], c.RMSNormEps, &h)
		out := s.scratch.residual[start:end:end]
		d.eh.MatvecInto(s.joined, &out)
	}
	d.layer.forward(c, w, nil, &s.attention, &s.scratch, &s.buffer, pos)
}

// propose keeps the accepted target boundary separate from the autoregressive
// residual estimate produced by NextN. Only target verification may replace
// pending. The independent attention tail is restored if drafting is canceled.
func (s *qwen4DraftState) propose(ctx context.Context, r *Runner, token uint32, pos, limit int, recent []uint32, penalty float32) ([]uint32, error) {
	s.candidates = s.candidates[:0]
	if limit <= 0 {
		return s.candidates, nil
	}
	s.block.draftBase.save(&s.attention)
	ensureLenNoClear(&s.forecast, len(s.pending))
	copy(s.forecast, s.pending)
	s.recent = recentTokenWindowInto(s.recent[:0], recent)
	for i := 0; i < min(limit, speculativeDraftCap); i++ {
		if err := ctx.Err(); err != nil {
			s.block.draftBase.restore(&s.attention)
			return nil, err
		}
		s.stepFrom(r, token, pos+i, s.forecast)
		if i == 0 {
			s.block.draftSeed.save(&s.attention)
		}
		token = s.predict(r, s.recent, penalty)
		s.candidates = append(s.candidates, token)
		copy(s.forecast, s.scratch.residual)
		s.recent = append(s.recent, token)
		if len(s.recent) > repeatPenaltyWindow {
			copy(s.recent, s.recent[len(s.recent)-repeatPenaltyWindow:])
			s.recent = s.recent[:repeatPenaltyWindow]
		}
		if r.isStopToken(token) {
			break
		}
	}
	if err := ctx.Err(); err != nil {
		s.block.draftBase.restore(&s.attention)
		return nil, err
	}
	return s.candidates, nil
}

func (s *qwen4DraftState) finish(r *Runner) {
	c, w := r.config, &r.qwen4
	qwen4HCMix(&w.draft.head, c, w.streams, w.lowRank, &s.scratch)
	s.buffer.XN = s.scratch.mixed
}

func (s *qwen4DraftState) predict(r *Runner, recent []uint32, repeatPenalty float32) uint32 {
	s.finish(r)
	c, w := r.config, &r.qwen4
	output := ModelWeights{Output: w.output}
	if next, ok := argmaxOutputTokenPenalizedInto(c, output, &s.buffer, recent, repeatPenalty, &s.buffer.Logits); ok {
		return next
	}
	ProjectLogitsInto(c, output, &s.buffer, &s.buffer.Logits)
	return SampleWithScratch(s.buffer.Logits, SamplerConfig{RepeatPenalty: repeatPenalty}, nil, recent, &s.buffer.SamplerCandidates)
}
