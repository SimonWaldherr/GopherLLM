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

func (w timestralResidual) batch(in [][]float32) [][]float32 {
	hidden := audioMatrixRows(len(in), w.hidden.rows)
	w.hidden.batch(in, hidden)
	for _, row := range hidden {
		for i, value := range row {
			row[i] = siluExact(value)
		}
	}
	out := audioMatrixRows(len(in), w.output.rows)
	skip := audioMatrixRows(len(in), w.skip.rows)
	w.output.batch(hidden, out)
	w.skip.batch(in, skip)
	timestralAddRows(out, skip)
	return out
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

func (c timestralConfig) rotations(l timestralLayout) ([][]float32, [][]float32) {
	headDim := c.Dim / c.Heads
	ropeDim := int(float64(headDim) * c.RopeFraction)
	sin := audioMatrixRows(l.slots, ropeDim/2)
	cos := audioMatrixRows(l.slots, ropeDim/2)
	for slot := range sin {
		for i := range sin[slot] {
			freq := float32(1 / math.Pow(c.RopeTheta, float64(2*i)/float64(ropeDim)))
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
	fusedRow             []float32
}

func (a timestralAttention) forward(ctx context.Context, c timestralConfig, l timestralLayout, x [][]float32, s *timestralAttentionScratch) error {
	d, heads := c.Dim, c.Heads
	headDim := d / heads
	for i, row := range x {
		rmsNormInto(row, a.norm, c.Epsilon, &s.norm[i])
	}
	a.qkv.batch(s.norm, s.qkv)
	for i, row := range s.qkv {
		copy(s.fusedRow, row)
		for part := range 3 {
			for h := range heads {
				p := part*d + h*headDim
				for channel := range headDim {
					row[p+channel] = s.fusedRow[part*d+channel*heads+h]
				}
				if a.time && part < 2 {
					timestralRotate(row[p:p+headDim], s.sin[i%l.slots], s.cos[i%l.slots])
				}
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
					for j, v := range s.qkv[index][2*d+begin : 2*d+stop] {
						acc[j] += scores[k] * v
					}
				}
			}
		}
	}
	if len(x) >= 32 {
		parallelChunks(len(x), attend)
	} else {
		attend(0, len(x))
	}
	if err := ctx.Err(); err != nil {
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

func (m *TimestralModel) transformer(ctx context.Context, l timestralLayout, x [][]float32) error {
	c := m.config
	sin, cos := c.rotations(l)
	s := timestralAttentionScratch{
		norm: audioMatrixRows(len(x), c.Dim), qkv: audioMatrixRows(len(x), 3*c.Dim),
		out: audioMatrixRows(len(x), c.Dim), gate: audioMatrixRows(len(x), c.Dim),
		sin: sin, cos: cos, fusedRow: make([]float32, 3*c.Dim),
	}
	norm := s.norm
	hidden := audioMatrixRows(len(x), 2*c.Hidden)
	product := make([][]float32, len(x))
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
