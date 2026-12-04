package engine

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
}

// step pairs the input token at pos with the target's residual streams from
// pos-1. Position zero uses a zero residual. Pending is updated only by the
// target, so a rejected prediction cannot enter the draft's attention cache.
func (s *qwen4DraftState) step(r *Runner, token uint32, pos int) {
	c, w := r.config, &r.qwen4
	d := w.draft
	ensureLenNoClear(&s.joined, 2*c.Dim)
	ensureLenNoClear(&s.scratch.residual, c.Dim*w.streams)
	if len(s.pending) == 0 {
		s.pending = make([]float32, c.Dim*w.streams)
	}
	e := s.joined[:c.Dim:c.Dim]
	w.embedding.RowInto(int(token), c.Dim, &e)
	rmsNormInto(e, d.enorm, c.RMSNormEps, &e)
	for stream := range w.streams {
		start, end := stream*c.Dim, (stream+1)*c.Dim
		h := s.joined[c.Dim:]
		rmsNormInto(s.pending[start:end], d.hnorm[start:end], c.RMSNormEps, &h)
		out := s.scratch.residual[start:end:end]
		d.eh.MatvecInto(s.joined, &out)
	}
	d.layer.forward(c, w, nil, &s.attention, &s.scratch, &s.buffer, pos)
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
