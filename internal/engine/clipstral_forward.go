package engine

import (
	"context"
	"math"
	"sync"
)

type clipstralBatch struct {
	flat []float32
	rows [][]float32
}

func (b *clipstralBatch) resize(n, width int) *clipstralBatch {
	reuseBatchViews(&b.flat, &b.rows, n, width)
	return b
}

type clipstralScratch struct {
	x, norm, q, k, v, attn, output, up, gate, ffInput, visual clipstralBatch
	rope                                                      []float32
	int8Activations                                           bool
	pool                                                      clipstralBatch
	textIDs, textEnds, sequenceStarts                         []uint32
}

type clipstralRoPE struct {
	starts    []uint32  // sequence start for each packed causal row
	cosSin    []float32 // interleaved cos, sin for each rotated pair
	splitHalf bool
}

func (s *clipstralScratch) prepareRoPE(n, headDim int, theta float64, gridWidth int) clipstralRoPE {
	ensureLenNoClear(&s.rope, n*headDim)
	for pair := range headDim / 2 {
		freqIndex := pair
		if gridWidth != 0 {
			freqIndex = 2 * pair
			if pair >= headDim/4 {
				freqIndex = 2*(pair-headDim/4) + 1
			}
		}
		freq := float32(1 / math.Pow(theta, float64(2*freqIndex)/float64(headDim)))
		for i := range n {
			pos := i
			if gridWidth != 0 {
				pos = i / gridWidth
				if pair >= headDim/4 {
					pos = i % gridWidth
				}
			}
			sn, cs := math.Sincos(float64(float32(pos) * freq))
			base := i*headDim + 2*pair
			s.rope[base], s.rope[base+1] = float32(cs), float32(sn)
		}
	}
	return clipstralRoPE{cosSin: s.rope}
}

func (p clipstralRoPE) rotate(rows [][]float32, start, headDim int) {
	for i, row := range rows {
		pos := start + i
		if len(p.starts) > 0 {
			pos -= int(p.starts[pos])
		}
		phase := p.cosSin[pos*headDim:][:headDim]
		for h := 0; h < len(row); h += headDim {
			head := row[h : h+headDim]
			for j := range headDim / 2 {
				a, b := 2*j, 2*j+1
				if p.splitHalf {
					a, b = j, j+headDim/2
				}
				x, y := head[a], head[b]
				cs, sn := phase[2*j], phase[2*j+1]
				head[a], head[b] = x*cs-y*sn, x*sn+y*cs
			}
		}
	}
}

type clipstralAttentionTask struct {
	q, k, out        [][]float32
	starts           []uint32
	values           []float32
	dim, head, start int
	causal           bool
	scale            float32
}

var clipstralScores = sync.Pool{New: func() any { return new([]float32) }}

func (a *clipstralAttentionTask) runRows(start, end int) {
	work := clipstralScores.Get().(*[]float32)
	ensureLenNoClear(work, len(a.k))
	defer clipstralScores.Put(work)
	heads := a.dim / a.head
	for item := start; item < end; item++ {
		row, off := item/heads, (item%heads)*a.head
		q := a.q[row][off : off+a.head]
		first, n := 0, len(a.k)
		if len(a.starts) > 0 {
			first = int(a.starts[a.start+row])
		}
		if a.causal {
			n = a.start + row + 1
		}
		scores := (*work)[:n-first]
		for j := range scores {
			scores[j] = DotF32(q, a.k[first+j][off:off+a.head]) * a.scale
		}
		out := a.out[row][off : off+a.head]
		clear(out)
		weightedVSumWithSink(scores, a.values[off:], a.dim, a.head, first, 0, 0, false, out)
	}
}

// Use the existing weight-stationary and BLAS batch scheduler on the contiguous slabs.
func (s *clipstralScratch) linear(w Weight, x, y *clipstralBatch) {
	matvecBatchWithQ8AndSlabs(w, x.rows, y.rows, s.int8Activations, x.flat, y.flat)
}

func (s *clipstralScratch) attention(c clipstralTowerConfig, rope clipstralRoPE, causal bool, first int) {
	rope.rotate(s.q.rows, first, c.headDim)
	rope.rotate(s.k.rows, 0, c.headDim)
	out := s.attn.resize(len(s.q.rows), c.dim)
	task := clipstralAttentionTask{q: s.q.rows, k: s.k.rows, values: s.v.flat, out: out.rows, starts: rope.starts,
		dim: c.dim, head: c.headDim, start: first, causal: causal, scale: float32(1 / math.Sqrt(float64(c.headDim)))}
	parallelRowsBatchedTask(len(out.rows)*c.heads, &task)
}

func (t *clipstralTower) forward(ctx context.Context, s *clipstralScratch, x *clipstralBatch, rope clipstralRoPE, causal bool) error {
	c := t.config
	if handled, err := t.metal.forward(ctx, c, x, rope, causal); handled || err != nil {
		return err
	}
	return t.forwardCPU(ctx, s, x, rope, causal)
}

func (t *clipstralTower) forwardCPU(ctx context.Context, s *clipstralScratch, x *clipstralBatch, rope clipstralRoPE, causal bool) error {
	c := t.config
	n := len(x.rows)
	norm := s.norm.resize(n, c.dim)
	for i, b := range t.blocks {
		if err := ctx.Err(); err != nil {
			return err
		}
		for row := range x.rows {
			rmsNormInto(x.rows[row], b.norm, c.eps, &norm.rows[row])
		}
		first := 0
		if causal && len(rope.starts) == 0 && i == len(t.blocks)-1 {
			// Only the EOS state survives. Its query still sees the entire prefix.
			first = n - 1
		}
		m := n - first
		query := clipstralBatch{flat: norm.flat[first*c.dim:], rows: norm.rows[first:]}
		s.linear(b.q, &query, s.q.resize(m, c.dim))
		s.linear(b.k, norm, s.k.resize(n, c.dim))
		s.linear(b.v, norm, s.v.resize(n, c.dim))
		s.attention(c, rope, causal, first)
		s.linear(b.o, &s.attn, s.output.resize(m, c.dim))
		const ffnBatch = 128
		for begin := 0; begin < m; begin += ffnBatch {
			if err := ctx.Err(); err != nil {
				return err
			}
			count := min(ffnBatch, m-begin)
			input := s.ffInput.resize(count, c.dim)
			for j := range count {
				xRow := x.rows[first+begin+j]
				AxpyF32(xRow, 1, s.output.rows[begin+j])
				rmsNormInto(xRow, b.ffnNorm, c.eps, &input.rows[j])
			}
			s.linear(b.gate, input, s.gate.resize(count, c.hidden))
			s.linear(b.up, input, s.up.resize(count, c.hidden))
			siluMulF32(s.gate.flat, s.up.flat, s.gate.flat)
			s.linear(b.down, &s.gate, input)
			for j := range count {
				AxpyF32(x.rows[first+begin+j], 1, input.rows[j])
			}
		}
	}
	return ctx.Err()
}
