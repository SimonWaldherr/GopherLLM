package engine

import (
	"context"
	"fmt"
	"math"
)

type clipstralVision struct {
	tower                        clipstralTower
	patch, merge                 int
	conv, merger, projection     Weight
	preNorm, mergeNorm, poolNorm []float32
}

func (l *clipstralWeights) visionTower(cfg clipstralConfig, c clipstralTowerConfig) clipstralVision {
	const p = "vision_model."
	v := clipstralVision{
		tower: l.tower("vision_model", c), patch: cfg.Patch, merge: cfg.Merge,
		conv:       l.matrix(p+"patch_conv.weight", c.dim, cfg.Channels, cfg.Patch, cfg.Patch),
		merger:     l.matrix(p+"patch_merger.merging_layer.weight", c.dim, c.dim*cfg.Merge*cfg.Merge),
		projection: l.matrix(p+"visual_projection.weight", cfg.Projection, c.dim),
		mergeNorm:  l.vector(p+"pre_mm_projector_norm.weight", c.dim),
		poolNorm:   l.vector(p+"contrastive_pre_norm.weight", c.dim),
	}
	if cfg.LNPre {
		v.preNorm = l.vector(p+"ln_pre.weight", c.dim)
	}
	return v
}

type clipstralAffine struct {
	w    Weight
	bias []float32
}

func (a clipstralAffine) forward(s *clipstralScratch, x, y *clipstralBatch) {
	s.linear(a.w, x, y)
	a.addBias(y)
}

func (a clipstralAffine) addBias(y *clipstralBatch) {
	for _, row := range y.rows {
		AxpyF32(row, 1, a.bias)
	}
}

type clipstralTemporalBlock struct {
	norm1, norm2, bias1, bias2 []float32
	q, k, v, o, up, down       clipstralAffine
}

type clipstralTemporal struct {
	config     clipstralTowerConfig
	blocks     []clipstralTemporalBlock
	norm, bias []float32
	metal      clipstralMetalGraph
}

func (l *clipstralWeights) temporalTower(c clipstralTowerConfig) clipstralTemporal {
	t := clipstralTemporal{config: c, blocks: make([]clipstralTemporalBlock, c.layers),
		norm: l.vector("temporal_encoder.norm.weight", c.dim), bias: l.vector("temporal_encoder.norm.bias", c.dim)}
	for i := range t.blocks {
		base := fmt.Sprintf("temporal_encoder.blocks.%d.", i)
		affine := func(name string, rows, cols int) clipstralAffine {
			return clipstralAffine{l.matrix(base+name+".weight", rows, cols), l.vector(base+name+".bias", rows)}
		}
		t.blocks[i] = clipstralTemporalBlock{
			norm1: l.vector(base+"norm1.weight", c.dim), bias1: l.vector(base+"norm1.bias", c.dim),
			norm2: l.vector(base+"norm2.weight", c.dim), bias2: l.vector(base+"norm2.bias", c.dim),
			q: affine("q_proj", c.dim, c.dim), k: affine("k_proj", c.dim, c.dim), v: affine("v_proj", c.dim, c.dim),
			o: affine("out_proj", c.dim, c.dim), up: affine("mlp.c_fc", c.hidden, c.dim), down: affine("mlp.c_proj", c.dim, c.hidden),
		}
	}
	return t
}

func (s *clipstralScratch) temporalRoPE(n, height, width int, c clipstralTowerConfig) clipstralRoPE {
	ensureLenNoClear(&s.rope, n*c.headDim)
	half := c.headDim / 2
	spatial := half / 3
	temporal := half - 2*spatial
	area := height * width
	for i := range half {
		index, count := i, temporal
		if i >= temporal {
			index, count = (i-temporal)%spatial, spatial
		}
		freq := float32(math.Pow(c.theta, -float64(index)/float64(count)))
		for j := range n {
			p := j / area
			switch {
			case i >= temporal+spatial:
				p = j % width
			case i >= temporal:
				p = (j % area) / width
			}
			sn, cs := math.Sincos(float64(float32(p) * freq))
			base := j*c.headDim + 2*i
			s.rope[base], s.rope[base+1] = float32(cs), float32(sn)
		}
	}
	return clipstralRoPE{cosSin: s.rope, splitHalf: true}
}

func (t *clipstralTemporal) forward(ctx context.Context, s *clipstralScratch, x *clipstralBatch, height, width int) error {
	c := t.config
	n := len(x.rows)
	rope := s.temporalRoPE(n, height, width, c)
	if handled, err := t.metal.forward(ctx, c, x, rope, false); handled || err != nil {
		if err != nil {
			return err
		}
		t.normalize(x)
		return ctx.Err()
	}
	norm := s.norm.resize(n, c.dim)
	for _, b := range t.blocks {
		if err := ctx.Err(); err != nil {
			return err
		}
		for row := range x.rows {
			layerNormInto(x.rows[row], b.norm1, b.bias1, c.eps, &norm.rows[row])
		}
		q, k, v := s.q.resize(n, c.dim), s.k.resize(n, c.dim), s.v.resize(n, c.dim)
		s.linear3(b.q.w, b.k.w, b.v.w, norm, q, k, v)
		b.q.addBias(q)
		b.k.addBias(k)
		b.v.addBias(v)
		s.attention(c, rope, false, clipstralQueries{})
		b.o.forward(s, &s.attn, s.output.resize(n, c.dim))
		const ffnBatch = 128
		for begin := 0; begin < n; begin += ffnBatch {
			if err := ctx.Err(); err != nil {
				return err
			}
			count := min(ffnBatch, n-begin)
			input := s.ffInput.resize(count, c.dim)
			for j := range count {
				xRow := x.rows[begin+j]
				AxpyF32(xRow, 1, s.output.rows[begin+j])
				layerNormInto(xRow, b.norm2, b.bias2, c.eps, &input.rows[j])
			}
			b.up.forward(s, input, s.up.resize(count, c.hidden))
			for j, v := range s.up.flat {
				s.up.flat[j] = v * 0.5 * float32(1+math.Erf(float64(v)*math.Sqrt2/2))
			}
			b.down.forward(s, &s.up, input)
			for j := range count {
				AxpyF32(x.rows[begin+j], 1, input.rows[j])
			}
		}
	}
	t.normalize(x)
	return ctx.Err()
}

func (t *clipstralTemporal) normalize(x *clipstralBatch) {
	for i, r := range x.rows {
		layerNormInto(r, t.norm, t.bias, t.config.eps, &x.rows[i])
	}
}

func (v *clipstralVision) stem(s *clipstralScratch, pixels []float32, width, height int, x *clipstralBatch) {
	c := v.tower.config
	w, h := width/v.patch, height/v.patch
	p := v.patch
	patches := s.ffInput.resize(w*h, v.conv.Cols)
	for y := range h {
		for x := range w {
			row := patches.rows[y*w+x]
			for channel := range 3 {
				for ky := range p {
					start := (channel*height+y*p+ky)*width + x*p
					copy(row[(channel*p+ky)*p:], pixels[start:start+p])
				}
			}
		}
	}
	s.linear(v.conv, patches, x)
	if v.preNorm != nil {
		for i, row := range x.rows {
			rmsNormInto(row, v.preNorm, c.eps, &x.rows[i])
		}
	}
}

func (v *clipstralVision) mergePatches(s *clipstralScratch, x *clipstralBatch, w, h int, out *clipstralBatch) {
	c := v.tower.config
	for i, row := range x.rows {
		rmsNormInto(row, v.mergeNorm, c.eps, &x.rows[i])
	}
	m := v.merge
	mw, mh := w/m, h/m
	merged := s.ffInput.resize(mw*mh, v.merger.Cols)
	for y := range mh {
		for x0 := range mw {
			row := merged.rows[y*mw+x0]
			for dy := range m {
				for dx := range m {
					src := x.rows[(y*m+dy)*w+x0*m+dx]
					for ch, value := range src {
						row[(ch*m+dy)*m+dx] = value
					}
				}
			}
		}
	}
	s.linear(v.merger, merged, out)
}

func clipstralRows(x *clipstralBatch, first, n, dim int) clipstralBatch {
	return clipstralBatch{flat: x.flat[first*dim : (first+n)*dim], rows: x.rows[first : first+n]}
}

func (v *clipstralVision) frames(ctx context.Context, s *clipstralScratch, frames [][]float32, width, height int, out *clipstralBatch) error {
	c := v.tower.config
	w, h := width/v.patch, height/v.patch
	tokens := w * h
	merged := (w / v.merge) * (h / v.merge)
	rope := s.prepareRoPE(tokens, c.headDim, c.theta, w)
	framesPerBatch := v.tower.metal.maxRows(c, false) / tokens
	if len(frames) > 1 && framesPerBatch > 1 {
		// Frames share the projection batch. Only the temporal tower may
		// attend across frame boundaries.
		for first := 0; first < len(frames); first += framesPerBatch {
			input := frames[first:min(first+framesPerBatch, len(frames))]
			x := s.x.resize(tokens*len(input), c.dim)
			for i, frame := range input {
				if err := ctx.Err(); err != nil {
					return err
				}
				patches := clipstralRows(x, i*tokens, tokens, c.dim)
				v.stem(s, frame, width, height, &patches)
			}
			if _, err := v.tower.metal.forwardSegmented(ctx, c, x, rope, tokens, false); err != nil {
				return err
			}
			for i := range input {
				if err := ctx.Err(); err != nil {
					return err
				}
				patches := clipstralRows(x, i*tokens, tokens, c.dim)
				result := clipstralRows(out, (first+i)*merged, merged, c.dim)
				v.mergePatches(s, &patches, w, h, &result)
			}
		}
		return ctx.Err()
	}
	x := s.x.resize(tokens, c.dim)
	for i, frame := range frames {
		if err := ctx.Err(); err != nil {
			return err
		}
		v.stem(s, frame, width, height, x)
		if err := v.tower.forward(ctx, s, x, rope, false); err != nil {
			return err
		}
		result := clipstralRows(out, i*merged, merged, c.dim)
		v.mergePatches(s, x, w, h, &result)
	}
	return ctx.Err()
}

// EmbedImagePixels embeds one already normalized RGB image in planar CHW
// order. Width and height must be multiples of the model's patch merge unit.
func (m *ClipstralModel) EmbedImagePixels(ctx context.Context, pixels []float32, width, height int) ([]float32, error) {
	return m.embedVisual(ctx, [][]float32{pixels}, width, height, false)
}

// EmbedVideoPixels embeds normalized RGB frames in temporal order. Each frame
// has the same width, height and CHW layout as EmbedImagePixels.
func (m *ClipstralModel) EmbedVideoPixels(ctx context.Context, frames [][]float32, width, height int) ([]float32, error) {
	return m.embedVisual(ctx, frames, width, height, true)
}

func (m *ClipstralModel) embedVisual(ctx context.Context, frames [][]float32, width, height int, video bool) ([]float32, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.mapped == nil {
		return nil, fmt.Errorf("clipstral: model is closed")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	v := &m.vision
	unit := v.patch * v.merge
	if width < unit || height < unit || width%unit != 0 || height%unit != 0 ||
		width/v.patch > clipstralMaxTokens/(height/v.patch) {
		return nil, fmt.Errorf("clipstral: invalid image size %dx%d for patch merge unit %d", width, height, unit)
	}
	w, h := width/unit, height/unit
	n := w * h
	if len(frames) == 0 || len(frames) > clipstralMaxTokens/n {
		return nil, fmt.Errorf("clipstral: invalid frame count %d for grid %dx%d", len(frames), w, h)
	}
	if video && len(m.temporal.blocks) == 0 {
		return nil, fmt.Errorf("clipstral: model has no temporal encoder")
	}
	for i, frame := range frames {
		if len(frame) != 3*width*height {
			return nil, fmt.Errorf("clipstral: frame %d has %d values, want %d", i, len(frame), 3*width*height)
		}
	}
	s := m.scratch.Get().(*clipstralScratch)
	defer m.scratch.Put(s)
	dim := v.tower.config.dim
	all := s.visual.resize(len(frames)*n, dim)
	if err := v.frames(ctx, s, frames, width, height, all); err != nil {
		return nil, err
	}
	if video {
		if err := m.temporal.forward(ctx, s, all, h, w); err != nil {
			return nil, err
		}
	}
	pool := all.rows[0]
	rmsNormInto(pool, v.poolNorm, v.tower.config.eps, &pool)
	for _, row := range all.rows[1:] {
		rmsNormInto(row, v.poolNorm, v.tower.config.eps, &row)
		for j, value := range row {
			pool[j] = max(pool[j], value)
		}
	}
	return clipstralProject(v.projection, pool, s.int8Activations)
}
