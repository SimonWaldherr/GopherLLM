package engine

import (
	"context"
	"math"
)

func (w timestralLinear) batch(in, out [][]float32) {
	blasMatvecBatch(Weight{F32: w.weight, Rows: w.rows, Cols: len(in[0])}, in, out)
	for _, row := range out {
		for i, bias := range w.bias {
			row[i] += bias
		}
	}
}

// Timestral stores each Q, K and V group as [channel, head]. Pack the owned
// weights into [head, channel] once so each forward writes contiguous heads.
func (w timestralLinear) packHeads(dim, heads int) {
	if heads == 1 {
		return
	}
	headDim := dim / heads
	saved := make([]float32, dim)
	visited := make([]bool, dim)
	for part := range 3 {
		weights := w.weight[part*dim*dim : (part+1)*dim*dim]
		var biases []float32
		if w.bias != nil {
			biases = w.bias[part*dim : (part+1)*dim]
		}
		clear(visited)
		for start := range dim {
			if visited[start] || (start%headDim)*heads+start/headDim == start {
				continue
			}
			// Follow one permutation cycle. Saving a row is enough to
			// avoid allocating a second copy of the checkpoint matrix.
			copy(saved, weights[start*dim:(start+1)*dim])
			var savedBias float32
			if biases != nil {
				savedBias = biases[start]
			}
			row := start
			for {
				visited[row] = true
				from := (row%headDim)*heads + row/headDim
				dst := weights[row*dim : (row+1)*dim]
				if from == start {
					copy(dst, saved)
					if biases != nil {
						biases[row] = savedBias
					}
					break
				}
				copy(dst, weights[from*dim:(from+1)*dim])
				if biases != nil {
					biases[row] = biases[from]
				}
				row = from
			}
		}
	}
}

type timestralMatrix struct {
	data []float32
	rows [][]float32
}

func (m *timestralMatrix) resize(rows, width int, zero bool) [][]float32 {
	return resizeMatrixRows(&m.data, &m.rows, rows, width, zero)
}

type timestralProjectionScratch struct {
	hidden, skip timestralMatrix
}

func (w timestralResidual) batch(in, out [][]float32, s *timestralProjectionScratch) {
	hidden := s.hidden.resize(len(in), w.hidden.rows, false)
	w.hidden.batch(in, hidden)
	for _, row := range hidden {
		for i, value := range row {
			row[i] = siluExact(value)
		}
	}
	skip := s.skip.resize(len(in), w.skip.rows, false)
	w.output.batch(hidden, out)
	w.skip.batch(in, skip)
	timestralAddRows(out, skip)
}

func timestralAddRows(x, y [][]float32) {
	for i, row := range x {
		for j := range row {
			row[j] += y[i][j]
		}
	}
}

type timestralRole uint8

const (
	timestralTarget timestralRole = iota
	timestralPast
	timestralKnown
)

// The sequence has encoder patches followed by active forecast queries. With
// covariates, encoder slots extend into the forecast horizon. Inactive decoder
// queries at context positions have no outgoing path to the forecast.
type timestralLayout struct {
	context, encoder, slots int
	roles                   []timestralRole
	valid                   [][]bool
	first                   int
}

func (l timestralLayout) timeKey(row, query, key int) bool {
	if query == key {
		return true
	}
	if query < l.encoder {
		return key < l.encoder && l.valid[row][key] && (key <= query || l.roles[row] == timestralKnown)
	}
	if key < l.context {
		return l.valid[row][key]
	}
	return key >= l.encoder && key <= query
}

func (l timestralLayout) variateKey(slot, query, key int) bool {
	if query == key {
		return true
	}
	q, k := l.roles[query], l.roles[key]
	if (q != timestralTarget && k == timestralTarget) || (q == timestralKnown && k != timestralKnown) {
		return false
	}
	return slot >= l.encoder || l.valid[key][slot]
}

func (l timestralLayout) position(slot int) int {
	if slot >= l.encoder {
		slot = l.context + (slot - l.encoder)
	}
	return slot - l.first
}

func (c timestralConfig) rotations(l timestralLayout, sinBuf, cosBuf *timestralMatrix) ([][]float32, [][]float32) {
	headDim := c.Dim / c.Heads
	ropeDim := int(float64(headDim) * c.RopeFraction)
	sin := sinBuf.resize(l.slots, ropeDim/2, false)
	cos := cosBuf.resize(l.slots, ropeDim/2, false)
	for i := range ropeDim / 2 {
		freq := float32(1 / math.Pow(c.RopeTheta, float64(2*i)/float64(ropeDim)))
		for slot := range sin {
			s, co := math.Sincos(float64(float32(l.position(slot)) * freq))
			sin[slot][i], cos[slot][i] = float32(s), float32(co)
		}
	}
	return sin, cos
}

func timestralRotate(x []float32, sin, cos []float32) {
	half := len(x) / 2
	for i, s := range sin {
		a, b := x[i], x[half+i]
		x[i], x[half+i] = a*cos[i]-b*s, b*cos[i]+a*s
	}
}

type timestralAttentionScratch struct {
	norm, qkv, out, gate [][]float32
	sin, cos             [][]float32
}

func (a timestralAttention) forward(ctx context.Context, c timestralConfig, l timestralLayout, x [][]float32, s *timestralAttentionScratch) error {
	d := c.Dim
	for i, row := range x {
		rmsNormInto(row, a.norm, c.Epsilon, &s.norm[i])
	}
	if !a.time && len(l.roles) == 1 {
		// With one variate every query can attend only to itself. Its
		// entire attention result is V, before the usual gate and output.
		value := timestralLinear{weight: a.qkv.weight[2*d*d:], rows: d}
		if a.qkv.bias != nil {
			value.bias = a.qkv.bias[2*d:]
		}
		value.batch(s.norm, s.out)
		if err := ctx.Err(); err != nil {
			return err
		}
	} else if err := a.attend(ctx, c, l, s); err != nil {
		return err
	}
	if a.gate.weight != nil {
		a.gate.batch(s.norm, s.gate)
		for i, row := range s.gate {
			for j, value := range row {
				s.out[i][j] /= 1 + float32(math.Exp(float64(-value)))
			}
		}
	}
	a.out.batch(s.out, s.norm)
	timestralAddRows(x, s.norm)
	return nil
}

func (a timestralAttention) attend(ctx context.Context, c timestralConfig, l timestralLayout, s *timestralAttentionScratch) error {
	d, heads := c.Dim, c.Heads
	headDim := d / heads
	a.qkv.batch(s.norm, s.qkv)
	if a.time {
		for i, row := range s.qkv {
			sin, cos := s.sin[i%l.slots], s.cos[i%l.slots]
			for offset := 0; offset < 2*d; offset += headDim {
				timestralRotate(row[offset:offset+headDim], sin, cos)
			}
		}
	}
	inv := float32(1 / math.Sqrt(float64(headDim)))
	attend := func(start, end int) {
		scores := make([]float32, max(l.slots, len(l.roles)))
		keys := make([]int, len(scores))
		for i := start; i < end && ctx.Err() == nil; i++ {
			row, slot := i/l.slots, i%l.slots
			n := 0
			if a.time {
				for key := range l.slots {
					if l.timeKey(row, slot, key) {
						keys[n] = row*l.slots + key
						n++
					}
				}
			} else {
				for key := range l.roles {
					if l.variateKey(slot, row, key) {
						keys[n] = key*l.slots + slot
						n++
					}
				}
			}
			for h := range heads {
				begin, stop := h*headDim, (h+1)*headDim
				query := s.qkv[i][begin:stop]
				largest := float32(-math.MaxFloat32)
				for k, index := range keys[:n] {
					scores[k] = DotF32(query, s.qkv[index][d+begin:d+stop]) * inv
					largest = max(largest, scores[k])
				}
				softmaxF64InPlace(scores[:n], largest)
				acc := s.out[i][begin:stop]
				clear(acc)
				for k, index := range keys[:n] {
					axpyF32(acc, scores[k], s.qkv[index][2*d+begin:2*d+stop])
				}
			}
		}
	}
	if len(s.qkv) >= 32 {
		parallelChunks(len(s.qkv), attend)
	} else {
		attend(0, len(s.qkv))
	}
	return ctx.Err()
}

type timestralTransformerScratch struct {
	norm, qkv, out, gate, sin, cos, hidden timestralMatrix
	product                                [][]float32
}

func (m *TimestralModel) transformer(ctx context.Context, l timestralLayout, x [][]float32, w *timestralTransformerScratch) error {
	c := m.config
	sin, cos := c.rotations(l, &w.sin, &w.cos)
	s := timestralAttentionScratch{
		norm: w.norm.resize(len(x), c.Dim, false), qkv: w.qkv.resize(len(x), 3*c.Dim, false),
		out: w.out.resize(len(x), c.Dim, false), gate: w.gate.resize(len(x), c.Dim, false),
		sin: sin, cos: cos,
	}
	norm := s.norm
	hidden := w.hidden.resize(len(x), 2*c.Hidden, false)
	ensureLenNoClear(&w.product, len(x))
	product := w.product
	for i := range product {
		product[i] = hidden[i][:c.Hidden]
	}
	for i := range m.layers {
		if err := ctx.Err(); err != nil {
			return err
		}
		layer := &m.layers[i]
		for _, attention := range layer.attentions {
			if err := attention.forward(ctx, c, l, x, &s); err != nil {
				return err
			}
		}
		for j, row := range x {
			rmsNormInto(row, layer.norm, c.Epsilon, &norm[j])
		}
		layer.up.batch(norm, hidden)
		for j, row := range hidden {
			for k, up := range row[c.Hidden:] {
				product[j][k] *= siluExact(up)
			}
		}
		layer.down.batch(product, norm)
		timestralAddRows(x, norm)
	}
	return nil
}
