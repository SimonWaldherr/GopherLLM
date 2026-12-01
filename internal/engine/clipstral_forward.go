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
	rope, ropeAxes                                            []float32
	int8Activations                                           bool
	pool                                                      clipstralBatch
	textIDs, textEnds, sequenceStarts                         []uint32
}

type clipstralRoPE struct {
	starts    []uint32  // sequence start for each packed causal row
	cosSin    []float32 // interleaved cos, sin for each rotated pair
	splitHalf bool
}

// Query positions can be contiguous, or limited to one EOS per packed input.
type clipstralQueries struct {
	first int
	ends  []uint32
}

func (q clipstralQueries) position(row int) int {
	if len(q.ends) != 0 {
		return int(q.ends[row]) - 1
	}
	return q.first + row
}

func (s *clipstralScratch) prepareRoPE(n, headDim int, theta float64, gridWidth int) clipstralRoPE {
	ensureLenNoClear(&s.rope, n*headDim)
	inverse := func(index int) float32 {
		return float32(1 / math.Pow(theta, float64(2*index)/float64(headDim)))
	}
	if gridWidth == 0 {
		fillClipstralAxis(s.rope, n, headDim/2, inverse)
		return clipstralRoPE{cosSin: s.rope}
	}
	// A spatial coordinate's phase is shared by every patch along the
	// other axis. Lay out the small axis tables once before expanding them
	// into the per-position form shared by the CPU and Metal graphs.
	gridHeight := (n + gridWidth - 1) / gridWidth
	yStride := 2 * (headDim / 4)
	xStride := headDim - yStride
	verticalSize := gridHeight * yStride
	ensureLenNoClear(&s.ropeAxes, verticalSize+gridWidth*xStride)
	vertical, horizontal := s.ropeAxes[:verticalSize], s.ropeAxes[verticalSize:]
	fillClipstralAxis(vertical, gridHeight, yStride/2, func(pair int) float32 { return inverse(2 * pair) })
	fillClipstralAxis(horizontal, gridWidth, xStride/2, func(pair int) float32 { return inverse(2*pair + 1) })
	for y := range gridHeight {
		yPhase := vertical[y*yStride:][:yStride]
		for x := range min(gridWidth, n-y*gridWidth) {
			phase := s.rope[(y*gridWidth+x)*headDim:][:headDim]
			copy(phase[:yStride], yPhase)
			copy(phase[yStride:], horizontal[x*xStride:][:xStride])
		}
	}
	return clipstralRoPE{cosSin: s.rope}
}

// Fill one axis's phases in position-major order.
func fillClipstralAxis(dst []float32, positions, pairs int, inverse func(int) float32) {
	for pair := range pairs {
		freq := inverse(pair)
		for pos := range positions {
			sn, cs := math.Sincos(float64(float32(pos) * freq))
			base := 2 * (pos*pairs + pair)
			dst[base], dst[base+1] = float32(cs), float32(sn)
		}
	}
}

func (p clipstralRoPE) rotate(rows [][]float32, positions clipstralQueries, headDim int) {
	for i, row := range rows {
		pos := positions.position(i)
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
	q, k, out [][]float32
	starts    []uint32
	values    []float32
	dim, head int
	positions clipstralQueries
	causal    bool
	scale     float32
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
		position := a.positions.position(row)
		first, n := 0, len(a.k)
		if len(a.starts) > 0 {
			first = int(a.starts[position])
		}
		if a.causal {
			n = position + 1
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

func (s *clipstralScratch) linear2(a, b Weight, x, y, z *clipstralBatch) {
	if s.int8Activations && matvecBatchQ8Pair(a, b, x.rows, y.rows, z.rows) {
		return
	}
	s.linear(a, x, y)
	s.linear(b, x, z)
}

func (s *clipstralScratch) linear3(a, b, c Weight, x, y, z, w *clipstralBatch) {
	if s.int8Activations && matvecBatchQ8Triple(a, b, c, x.rows, y.rows, z.rows, w.rows) {
		return
	}
	s.linear(a, x, y)
	s.linear(b, x, z)
	s.linear(c, x, w)
}

func (s *clipstralScratch) attention(c clipstralTowerConfig, rope clipstralRoPE, causal bool, positions clipstralQueries) {
	rope.rotate(s.q.rows, positions, c.headDim)
	rope.rotate(s.k.rows, clipstralQueries{}, c.headDim)
	out := s.attn.resize(len(s.q.rows), c.dim)
	task := clipstralAttentionTask{q: s.q.rows, k: s.k.rows, values: s.v.flat, out: out.rows, starts: rope.starts,
		dim: c.dim, head: c.headDim, positions: positions, causal: causal, scale: float32(1 / math.Sqrt(float64(c.headDim)))}
	parallelRowsBatchedTask(len(out.rows)*c.heads, &task)
}

func (t *clipstralTower) forward(ctx context.Context, s *clipstralScratch, x *clipstralBatch, rope clipstralRoPE, causal bool) error {
	c := t.config
	if handled, err := t.metal.forward(ctx, c, x, rope, causal); handled || err != nil {
		return err
	}
	return t.forwardCPU(ctx, s, x, rope, causal, nil)
}

func (t *clipstralTower) forwardCPU(ctx context.Context, s *clipstralScratch, x *clipstralBatch, rope clipstralRoPE, causal bool, ends []uint32) error {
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
		var positions clipstralQueries
		m := n
		if causal && i == len(t.blocks)-1 {
			// Each EOS query still sees the full prefix of its own sequence.
			if len(ends) == 0 {
				m, positions.first = 1, n-1
			} else {
				m, positions.ends = len(ends), ends
			}
		}
		q, k, v := s.q.resize(m, c.dim), s.k.resize(n, c.dim), s.v.resize(n, c.dim)
		if m == n {
			s.linear3(b.q, b.k, b.v, norm, q, k, v)
		} else {
			if len(positions.ends) == 0 {
				query := clipstralRows(norm, positions.first, m, c.dim)
				s.linear(b.q, &query, q)
			} else {
				query := s.ffInput.resize(m, c.dim)
				for j, row := range query.rows {
					copy(row, norm.rows[positions.position(j)])
				}
				s.linear(b.q, query, q)
			}
			s.linear2(b.k, b.v, norm, k, v)
		}
		s.attention(c, rope, causal, positions)
		s.linear(b.o, &s.attn, s.output.resize(m, c.dim))
		const ffnBatch = 128
		for begin := 0; begin < m; begin += ffnBatch {
			if err := ctx.Err(); err != nil {
				return err
			}
			count := min(ffnBatch, m-begin)
			input := s.ffInput.resize(count, c.dim)
			for j := range count {
				xRow := x.rows[positions.position(begin+j)]
				AxpyF32(xRow, 1, s.output.rows[begin+j])
				rmsNormInto(xRow, b.ffnNorm, c.eps, &input.rows[j])
			}
			s.linear2(b.gate, b.up, input, s.gate.resize(count, c.hidden), s.up.resize(count, c.hidden))
			siluMulF32(s.gate.flat, s.up.flat, s.gate.flat)
			s.linear(b.down, &s.gate, input)
			for j := range count {
				AxpyF32(x.rows[positions.position(begin+j)], 1, input.rows[j])
			}
		}
	}
	return ctx.Err()
}
