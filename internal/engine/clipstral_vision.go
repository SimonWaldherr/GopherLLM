package engine

import (
	"context"
	"fmt"
	"image"
	"math"
)

// Video has its own budget after spatial patch merging. Each source frame
// still obeys the image patch limit before entering the vision encoder.
const clipstralMaxVideoTokens = 24 << 10

type clipstralVision struct {
	tower                        clipstralTower
	patch, merge                 int
	conv, merger, projection     Weight
	preNorm, mergeNorm, poolNorm []float32
}

func (v *clipstralVision) visualGrid(width, height, count, limit int) (w, h int, err error) {
	unit := v.patch * v.merge
	if v.patch <= 0 || v.merge <= 0 || unit <= 0 || width < unit || height < unit || width%unit != 0 || height%unit != 0 ||
		width/v.patch > clipstralMaxTokens/(height/v.patch) {
		return 0, 0, fmt.Errorf("clipstral: invalid image size %dx%d for patch merge unit %d", width, height, unit)
	}
	w, h = width/unit, height/unit
	if count <= 0 || count > limit/(w*h) {
		return 0, 0, fmt.Errorf("clipstral: %d frames on a %dx%d grid exceed the %d merged-token budget", count, w, h, limit)
	}
	return w, h, nil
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
	spatial := 2 * (half / 3)
	temporal := c.headDim - 2*spatial
	area := height * width
	frames := (n + area - 1) / area
	timeSize, verticalSize := frames*temporal, height*spatial
	ensureLenNoClear(&s.ropeAxes, timeSize+verticalSize+width*spatial)
	time, vertical, horizontal := s.ropeAxes[:timeSize], s.ropeAxes[timeSize:timeSize+verticalSize], s.ropeAxes[timeSize+verticalSize:]
	fill := func(dst []float32, positions, pairs int) {
		fillClipstralAxis(dst, positions, pairs, func(pair int) float32 {
			return float32(math.Pow(c.theta, -float64(pair)/float64(pairs)))
		})
	}
	fill(time, frames, temporal/2)
	fill(vertical, height, spatial/2)
	fill(horizontal, width, spatial/2)
	for row := range n {
		frame, y, x := row/area, (row%area)/width, row%width
		phase := s.rope[row*c.headDim:][:c.headDim]
		copy(phase[:temporal], time[frame*temporal:][:temporal])
		copy(phase[temporal:temporal+spatial], vertical[y*spatial:][:spatial])
		copy(phase[temporal+spatial:], horizontal[x*spatial:][:spatial])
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
	for i := range t.blocks {
		if err := ctx.Err(); err != nil {
			return err
		}
		b := &t.blocks[i]
		if n > clipstralMaxTokens {
			if err := t.forwardLongBlock(ctx, s, x, rope, b); err != nil {
				return err
			}
			continue
		}
		norm := s.norm.resize(n, c.dim)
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
		for begin := 0; begin < n; begin += clipstralTemporalBlockRows {
			if err := ctx.Err(); err != nil {
				return err
			}
			end := min(begin+clipstralTemporalBlockRows, n)
			b.residualFFN(s, c, x.rows[begin:end], s.output.rows[begin:end])
		}
	}
	t.normalize(x)
	return ctx.Err()
}

const clipstralTemporalBlockRows = 128

// Compute K and V from the unmodified residual for every frame before
// evaluating the queries. Query blocking bounds intermediate storage while
// each query still sees the full temporal sequence.
func (t *clipstralTemporal) forwardLongBlock(ctx context.Context, s *clipstralScratch, x *clipstralBatch, rope clipstralRoPE, b *clipstralTemporalBlock) error {
	c := t.config
	n := len(x.rows)
	k, v := s.k.resize(n, c.dim), s.v.resize(n, c.dim)
	normalized := func(first, count int) *clipstralBatch {
		rows := s.norm.resize(count, c.dim)
		for i := range count {
			layerNormInto(x.rows[first+i], b.norm1, b.bias1, c.eps, &rows.rows[i])
		}
		return rows
	}
	for first := 0; first < n; first += clipstralTemporalBlockRows {
		if err := ctx.Err(); err != nil {
			return err
		}
		count := min(clipstralTemporalBlockRows, n-first)
		keys, values := clipstralRows(k, first, count, c.dim), clipstralRows(v, first, count, c.dim)
		s.linear2(b.k.w, b.v.w, normalized(first, count), &keys, &values)
		b.k.addBias(&keys)
		b.v.addBias(&values)
	}
	rope.rotate(k.rows, clipstralQueries{}, c.headDim)
	task := clipstralAttentionTask{k: k, values: v.flat, dim: c.dim, head: c.headDim,
		scale: float32(1 / math.Sqrt(float64(c.headDim)))}
	for first := 0; first < n; first += clipstralTemporalBlockRows {
		if err := ctx.Err(); err != nil {
			return err
		}
		count := min(clipstralTemporalBlockRows, n-first)
		q := s.q.resize(count, c.dim)
		b.q.forward(s, normalized(first, count), q)
		task.positions = clipstralQueries{first: first}
		rope.rotate(q.rows, task.positions, c.headDim)
		attn, out := s.attn.resize(count, c.dim), s.output.resize(count, c.dim)
		task.q, task.out = q.rows, attn.rows
		task.run()
		b.o.forward(s, attn, out)
		b.residualFFN(s, c, x.rows[first:first+count], out.rows)
	}
	return ctx.Err()
}

func (b *clipstralTemporalBlock) residualFFN(s *clipstralScratch, c clipstralTowerConfig, x, attention [][]float32) {
	input := s.ffInput.resize(len(x), c.dim)
	for i, row := range x {
		AxpyF32(row, 1, attention[i])
		layerNormInto(row, b.norm2, b.bias2, c.eps, &input.rows[i])
	}
	b.up.forward(s, input, s.up.resize(len(x), c.hidden))
	for i, value := range s.up.flat {
		s.up.flat[i] = value * 0.5 * float32(1+math.Erf(float64(value)*math.Sqrt2/2))
	}
	b.down.forward(s, &s.up, input)
	for i, row := range x {
		AxpyF32(row, 1, input.rows[i])
	}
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

func (v *clipstralVision) mergePatches(ctx context.Context, s *clipstralScratch, x *clipstralBatch, w, h int, out *clipstralBatch) error {
	c := v.tower.config
	m := v.merge
	mw, perFrame := w/m, (w/m)*(h/m)
	// Keep an existing full-frame projection intact for large images. For
	// smaller frames, reuse the weights across a bounded shared input slab.
	const slabBytes = 2 << 20
	batchRows := min(128, slabBytes/4/v.merger.Cols)
	if hasApplePrefillBLAS && v.merger.Type == GGMLTypeQ8_0 && !s.int8Activations {
		// Crossing this threshold adds activation copies and expanded weight
		// tiles. Keep cross-frame packing on the existing four-row kernel.
		batchRows = min(batchRows, prefillBLASPackedMinTokens-4)
	}
	batchRows = max(perFrame, batchRows)
	for first := 0; first < len(out.rows); first += batchRows {
		if err := ctx.Err(); err != nil {
			return err
		}
		count := min(batchRows, len(out.rows)-first)
		merged := s.ffInput.resize(count, v.merger.Cols)
		for i, row := range merged.rows {
			frame, tile := (first+i)/perFrame, (first+i)%perFrame
			y, x0 := tile/mw, tile%mw
			base := frame*w*h + y*m*w + x0*m
			for dy := range m {
				for dx := range m {
					patch := base + dy*w + dx
					rmsNormInto(x.rows[patch], v.mergeNorm, c.eps, &x.rows[patch])
					for ch, value := range x.rows[patch] {
						row[(ch*m+dy)*m+dx] = value
					}
				}
			}
		}
		result := clipstralRows(out, first, count, c.dim)
		s.linear(v.merger, merged, &result)
	}
	return ctx.Err()
}

func clipstralRows(x *clipstralBatch, first, n, dim int) clipstralBatch {
	return clipstralBatch{flat: x.flat[first*dim : (first+n)*dim], rows: x.rows[first : first+n]}
}

func (v *clipstralVision) frames(ctx context.Context, s *clipstralScratch, count, width, height int, load func(int) ([]float32, error), out *clipstralBatch) error {
	c := v.tower.config
	w, h := width/v.patch, height/v.patch
	tokens := w * h
	merged := (w / v.merge) * (h / v.merge)
	rope := s.prepareRoPE(tokens, c.headDim, c.theta, w)
	framesPerBatch := v.tower.metal.maxVisionRows() / tokens
	if count > 1 && framesPerBatch > 1 {
		// Frames share the projection batch. Only the temporal tower may
		// attend across frame boundaries.
		for first := 0; first < count; first += framesPerBatch {
			group := min(framesPerBatch, count-first)
			x := s.x.resize(tokens*group, c.dim)
			for i := range group {
				if err := ctx.Err(); err != nil {
					return err
				}
				frame, err := load(first + i)
				if err != nil {
					return err
				}
				patches := clipstralRows(x, i*tokens, tokens, c.dim)
				v.stem(s, frame, width, height, &patches)
			}
			handled, err := v.tower.metal.forwardSegmented(ctx, c, x, rope, tokens, false)
			if err != nil {
				return err
			}
			if !handled {
				return fmt.Errorf("clipstral: Metal vision rejected a batch of %d frames with %d patches each", group, tokens)
			}
			result := clipstralRows(out, first*merged, group*merged, c.dim)
			if err := v.mergePatches(ctx, s, x, w, h, &result); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	x := s.x.resize(tokens, c.dim)
	for i := range count {
		if err := ctx.Err(); err != nil {
			return err
		}
		frame, err := load(i)
		if err != nil {
			return err
		}
		v.stem(s, frame, width, height, x)
		if err := v.tower.forward(ctx, s, x, rope, false); err != nil {
			return err
		}
		result := clipstralRows(out, i*merged, merged, c.dim)
		if err := v.mergePatches(ctx, s, x, w, h, &result); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// EmbedImagePixels embeds one already normalized RGB image in planar CHW
// order. Width and height must be multiples of the model's patch merge unit.
func (m *ClipstralModel) EmbedImagePixels(ctx context.Context, pixels []float32, width, height int) ([]float32, error) {
	return m.embedVisual(ctx, [][]float32{pixels}, nil, width, height, false)
}

// EmbedVideoPixels embeds normalized RGB frames in temporal order. Each frame
// has the same width, height and CHW layout as EmbedImagePixels.
func (m *ClipstralModel) EmbedVideoPixels(ctx context.Context, frames [][]float32, width, height int) ([]float32, error) {
	return m.embedVisual(ctx, frames, nil, width, height, true)
}

func (m *ClipstralModel) embedVisual(ctx context.Context, frames [][]float32, images []image.Image, width, height int, video bool) ([]float32, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.mapped == nil {
		return nil, fmt.Errorf("clipstral: model is closed")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	v := &m.vision
	limit := clipstralMaxTokens
	if video {
		limit = clipstralMaxVideoTokens
	}
	count := len(frames) + len(images)
	w, h, err := v.visualGrid(width, height, count, limit)
	if err != nil {
		return nil, err
	}
	if video && len(m.temporal.blocks) == 0 {
		return nil, fmt.Errorf("clipstral: model has no temporal encoder")
	}
	if len(frames) != 0 {
		// Grid validation bounds the normalized RGB size independently of
		// the original media dimensions.
		values := 3 * width * height
		for i, frame := range frames {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if len(frame) != values {
				return nil, fmt.Errorf("clipstral: frame %d has %d values, want %d", i, len(frame), values)
			}
			if video {
				for _, value := range frame {
					if !finite32(value) {
						return nil, fmt.Errorf("clipstral: frame %d contains a nonfinite pixel value", i)
					}
				}
			}
		}
	}
	s := m.scratch.Get().(*clipstralScratch)
	defer m.scratch.Put(s)
	load := func(i int) ([]float32, error) { return frames[i], nil }
	if len(images) != 0 {
		load = func(i int) ([]float32, error) {
			return m.resizeVisualImage(ctx, &s.resizer, images[i], width, height)
		}
	}
	dim := v.tower.config.dim
	all := s.visual.resize(count*w*h, dim)
	if err := v.frames(ctx, s, count, width, height, load, all); err != nil {
		return nil, err
	}
	if video {
		if err := m.temporal.forward(ctx, s, all, h, w); err != nil {
			return nil, err
		}
	}
	return clipstralProject(v.projection, v.poolVisualRows(all.rows), s.int8Activations)
}
