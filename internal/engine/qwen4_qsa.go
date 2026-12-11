package engine

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// qwen4QSAConfig describes the text-only Qwen4 indexed attention layer. The
// three IMRoPE position axes are identical for text. A zero IndexPool selects
// ordinary causal attention, used by GGUF layers without a compression ratio.
type qwen4QSAConfig struct {
	Heads, KVHeads, HeadDim                    int
	IndexHeads, IndexDim, IndexTopK, IndexPool int
	RopeDim                                    int
	RopeTheta, RMSEps, AttentionScale          float32
	CacheF16                                   bool
}

type qwen4QSALayer struct {
	Q, K, V, O, IndexQ, IndexK           Weight
	QNorm, KNorm, IndexQNorm, IndexKNorm []float32
}

// Cache pages grow with the number of submitted tokens. An index block needs
// one normalized pooled key and the unfinished block only needs its raw sum.
// Dense keys and values are retained since QSA can select any old block.
const qwen4QSAPage = 64

type qwen4QSACache struct {
	pages, indexPages [][]float32
	pages16           [][]uint16
	tail              []float32
	next              int
}

func (s *qwen4QSACache) reset() {
	s.next = 0
	clear(s.tail)
}

type qwen4QSAElement interface {
	float32 | uint16
}

func qwen4QSAWriteRow[T qwen4QSAElement](pages *[][]T, pos, width int) []T {
	if pos/qwen4QSAPage == len(*pages) {
		*pages = append(*pages, make([]T, qwen4QSAPage*width))
	}
	return qwen4QSAReadRow(*pages, pos, width)
}

func qwen4QSAReadRow[T qwen4QSAElement](pages [][]T, pos, width int) []T {
	start := pos % qwen4QSAPage * width
	return pages[pos/qwen4QSAPage][start : start+width]
}

type qwen4QSABlock struct {
	position int
	score    float32
}

type qwen4QSARope struct {
	position int
	sin, cos []float32
}

func (r *qwen4QSARope) apply(values []float32, headWidth, heads int) {
	if r != nil {
		pairs := len(r.sin)
		applyPreparedRope(values, headWidth, heads, pairs, pairs, r.sin, r.cos, false)
	}
}

// Projection and scoring scratch is shared across layers in one serial pass.
type qwen4QSAScratch struct {
	q, k, v, attention           []float32
	q4Sums                       []float32
	indexQuery, indexKey, scores []float32
	frequency                    []float32
	ropeTheta                    float32
	queryRope, poolRope          qwen4QSARope
	blocks                       []qwen4QSABlock
	positions                    []int
	task                         qwen4QSAHeads
}

type qwen4QSAHeads struct {
	config         qwen4QSAConfig
	cache          *qwen4QSACache
	q, out, scores []float32
	selected       []int
	n, stride      int
	scale          float32
}

// Scores are overwritten on every step. Reserve a page of positions at a
// time, keeping the active rows tightly packed even on a partial page.
func (s *qwen4QSAScratch) scoreBuffer(n, rows int) []float32 {
	if cap(s.scores) < n*rows {
		pages := (n + qwen4QSAPage - 1) / qwen4QSAPage
		s.scores = make([]float32, pages*qwen4QSAPage*rows)
	}
	s.scores = s.scores[:n*rows]
	return s.scores
}

func (t *qwen4QSAHeads) runRows(start, end int) {
	c := t.config
	kvWidth := c.KVHeads * c.HeadDim
	for h := start; h < end; h++ {
		kv := h / (c.Heads / c.KVHeads) * c.HeadDim
		qStart := 2 * h * c.HeadDim
		query, gate := t.q[qStart:qStart+c.HeadDim], t.q[qStart+c.HeadDim:qStart+2*c.HeadDim]
		dst := t.out[h*c.HeadDim : (h+1)*c.HeadDim]
		scores := t.scores[h*t.stride : h*t.stride+t.n]
		if c.CacheF16 {
			qwen4QSAHead(dst, query, t.cache.pages16, scores, t.selected, kvWidth, kv, t.scale, dotF32F16, axpyF16)
		} else {
			qwen4QSAHead(dst, query, t.cache.pages, scores, t.selected, kvWidth, kv, t.scale, DotF32, AxpyF32)
		}
		for i, g := range gate {
			dst[i] *= sigmoid(g)
		}
	}
}

func (c qwen4QSAConfig) validate() error {
	const maxInt = int(^uint(0) >> 1)
	if c.Heads <= 0 || c.KVHeads <= 0 || c.Heads%c.KVHeads != 0 || c.HeadDim <= 0 ||
		c.HeadDim > maxInt/(2*qwen4QSAPage) || c.Heads > maxInt/2/c.HeadDim ||
		c.KVHeads > maxInt/(2*qwen4QSAPage)/c.HeadDim ||
		c.RopeDim < 0 || c.RopeDim%2 != 0 || c.RopeDim > c.HeadDim ||
		c.RMSEps <= 0 || !finite32(c.RMSEps) || c.AttentionScale < 0 || !finite32(c.AttentionScale) ||
		(c.RopeDim != 0 && (c.RopeTheta <= 0 || !finite32(c.RopeTheta))) {
		return fmt.Errorf("invalid Qwen4 attention geometry")
	}
	if c.IndexPool == 0 {
		return nil
	}
	if c.IndexPool < 2 || c.IndexTopK < c.IndexPool || c.IndexTopK%c.IndexPool != 0 ||
		c.IndexHeads <= 0 || c.IndexDim <= 0 || c.IndexDim > maxInt/qwen4QSAPage ||
		c.IndexHeads > maxInt/c.IndexDim || c.RopeDim > c.IndexDim {
		return fmt.Errorf("invalid Qwen4 sparse attention indexer geometry")
	}
	return nil
}

func (w *qwen4QSALayer) validate(c qwen4QSAConfig, width int) error {
	qWidth, kvWidth := 2*c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	if width <= 0 || weightRows(w.O, qWidth/2) != width || len(w.QNorm) != c.HeadDim || len(w.KNorm) != c.HeadDim {
		return fmt.Errorf("invalid Qwen4 attention output or normalization tensors")
	}
	if weightRows(w.Q, width) != qWidth || weightRows(w.K, width) != kvWidth || weightRows(w.V, width) != kvWidth {
		return fmt.Errorf("invalid Qwen4 attention projections")
	}
	if c.IndexPool != 0 && (weightRows(w.IndexQ, width) != c.IndexHeads*c.IndexDim || weightRows(w.IndexK, width) != c.IndexDim ||
		len(w.IndexQNorm) != c.IndexDim || len(w.IndexKNorm) != c.IndexDim) {
		return fmt.Errorf("invalid Qwen4 indexer projections or normalization tensors")
	}
	return nil
}

func (s *qwen4QSAScratch) prepareRope(c qwen4QSAConfig, pos int, pooled bool) *qwen4QSARope {
	if c.RopeDim == 0 {
		return nil
	}
	if len(s.frequency) != c.RopeDim/2 || s.ropeTheta != c.RopeTheta {
		ensureLenNoClear(&s.frequency, c.RopeDim/2)
		for i := range s.frequency {
			s.frequency[i] = float32(math.Pow(float64(c.RopeTheta), -float64(2*i)/float64(c.RopeDim)))
		}
		s.ropeTheta = c.RopeTheta
		s.queryRope.position, s.poolRope.position = -1, -1
	}
	r := &s.queryRope
	if pooled {
		r = &s.poolRope
	}
	if r.position != pos {
		prepareRopeScratch(pos, c.HeadDim, c.RopeDim, s.frequency, 1, &r.sin, &r.cos)
		r.position = pos
	}
	return r
}

func qwen4QSAValidateStep(c qwen4QSAConfig, w *qwen4QSALayer, cache *qwen4QSACache, input, output, pos int) error {
	if pos != cache.next || input != output {
		return fmt.Errorf("Qwen4 attention needs contiguous tokens at position %d and matching input and output widths", cache.next)
	}
	if pos == 0 {
		if err := c.validate(); err != nil {
			return err
		}
		return w.validate(c, input)
	}
	return nil
}

// qwen4QSAStep consumes the normalized sublayer input from the residual mixer.
// It appends one text token and produces the sigmoid-gated GQA projection.
func qwen4QSAStep(c qwen4QSAConfig, w *qwen4QSALayer, cache *qwen4QSACache, scratch *qwen4QSAScratch, input, output []float32, pos int) error {
	if err := qwen4QSAValidateStep(c, w, cache, len(input), len(output), pos); err != nil {
		return err
	}
	if !w.projectQKV(input, scratch) {
		w.Q.MatvecInto(input, &scratch.q)
		w.K.MatvecInto(input, &scratch.k)
		w.V.MatvecInto(input, &scratch.v)
	}
	qwen4QSAAttend(c, w, cache, scratch, input, scratch.q, scratch.k, scratch.v, pos)
	w.O.MatvecInto(scratch.attention, &output)
	return nil
}

func (w *qwen4QSALayer) projectQKV(input []float32, s *qwen4QSAScratch) bool {
	q, k, v := w.Q, w.K, w.V
	if !q.canFusePackedFP32(GGMLTypeQ4_K) || !k.canFusePackedFP32(GGMLTypeQ4_K) || !v.canFusePackedFP32(GGMLTypeQ6_K) {
		return false
	}
	return matvecQ4K2Q6KIntoWithXSums(q.Raw, q.Rows, q.Cols, k.Raw, k.Rows, k.Cols, v.Raw, v.Rows, v.Cols,
		input, &s.q4Sums, &s.q, &s.k, &s.v, false)
}

// A nil query advances the K/V and pooled-key caches without producing a row.
func qwen4QSAAttend(c qwen4QSAConfig, w *qwen4QSALayer, cache *qwen4QSACache, scratch *qwen4QSAScratch, input, q, k, v []float32, pos int) {
	qWidth, kvWidth := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	rope := scratch.prepareRope(c, pos, false)
	perHeadRMSNormInPlace(k, c.HeadDim, c.KVHeads, w.KNorm, c.RMSEps)
	rope.apply(k, c.HeadDim, c.KVHeads)
	if c.CacheF16 {
		row := qwen4QSAWriteRow(&cache.pages16, pos, 2*kvWidth)
		f32ToF16Row(row[:kvWidth], k)
		f32ToF16Row(row[kvWidth:], v)
	} else {
		row := qwen4QSAWriteRow(&cache.pages, pos, 2*kvWidth)
		copy(row[:kvWidth], k)
		copy(row[kvWidth:], v)
	}
	if q == nil {
		if c.IndexPool != 0 {
			qwen4QSAAppendIndex(c, w, cache, scratch, input, pos)
		}
		cache.next++
		return
	}
	for h := range c.Heads {
		// Q and the sigmoid gate are interleaved by head in the GGUF rows.
		qdim := q[h*2*c.HeadDim : h*2*c.HeadDim+c.HeadDim]
		perHeadRMSNormInPlace(qdim, c.HeadDim, 1, w.QNorm, c.RMSEps)
		rope.apply(qdim, c.HeadDim, 1)
	}
	ensureLenNoClear(&scratch.attention, qWidth)
	visible := pos + 1
	scratch.positions = scratch.positions[:0]
	if c.IndexPool != 0 {
		qwen4QSAIndex(c, w, cache, scratch, input, pos, rope)
	}
	selected := scratch.positions
	scale := c.AttentionScale
	if scale == 0 {
		scale = float32(1 / math.Sqrt(float64(c.HeadDim)))
	}
	n := visible
	if len(selected) != 0 {
		n = len(selected)
	}
	task := &scratch.task
	*task = qwen4QSAHeads{config: c, cache: cache, q: q, out: scratch.attention, selected: selected, n: n, scale: scale}
	if n >= 256 && c.Heads >= 8 && c.HeadDim >= 64 {
		task.scores, task.stride = scratch.scoreBuffer(n, c.Heads), n
		parallelChunksTask(c.Heads, task)
	} else {
		task.scores = scratch.scoreBuffer(n, 1)
		task.runRows(0, c.Heads)
	}
	*task = qwen4QSAHeads{}
	cache.next++
}

func qwen4QSAAppendIndex(c qwen4QSAConfig, w *qwen4QSALayer, cache *qwen4QSACache, scratch *qwen4QSAScratch, input []float32, pos int) {
	w.IndexK.MatvecInto(input, &scratch.indexKey)
	ensureLenNoClear(&cache.tail, c.IndexDim)
	if pos%c.IndexPool == 0 {
		copy(cache.tail, scratch.indexKey)
	} else {
		AxpyF32(cache.tail, 1, scratch.indexKey)
	}
	if (pos+1)%c.IndexPool == 0 {
		key := qwen4QSAWriteRow(&cache.indexPages, pos/c.IndexPool, c.IndexDim)
		copy(key, cache.tail)
		ScaleF32(key, 1/float32(c.IndexPool))
		perHeadRMSNormInPlace(key, c.IndexDim, 1, w.IndexKNorm, c.RMSEps)
		scratch.prepareRope(c, pos+1-c.IndexPool, true).apply(key, c.IndexDim, 1)
	}
}

func qwen4QSAIndex(c qwen4QSAConfig, w *qwen4QSALayer, cache *qwen4QSACache, scratch *qwen4QSAScratch, input []float32, pos int, rope *qwen4QSARope) {
	qwen4QSAAppendIndex(c, w, cache, scratch, input, pos)
	complete := (pos + 1) / c.IndexPool
	limit := c.IndexTopK / c.IndexPool
	if complete <= limit {
		// The indexer retains every visible key while all complete pools fit.
		return
	}
	w.IndexQ.MatvecInto(input, &scratch.indexQuery)
	perHeadRMSNormInPlace(scratch.indexQuery, c.IndexDim, c.IndexHeads, w.IndexQNorm, c.RMSEps)
	rope.apply(scratch.indexQuery, c.IndexDim, c.IndexHeads)
	scratch.selectBlocks(cache.indexPages, c, complete, limit)
	for _, block := range scratch.blocks {
		first := block.position * c.IndexPool
		for i := range c.IndexPool {
			scratch.positions = append(scratch.positions, first+i)
		}
	}
	for i := complete * c.IndexPool; i <= pos; i++ {
		scratch.positions = append(scratch.positions, i)
	}
}

// selectBlocks keeps a bounded min-heap of the best complete blocks. The score
// sums the rectified, scaled index-head dots. Equal scores keep the earliest
// block so that the sparse cutoff has a deterministic tie break.
func (s *qwen4QSAScratch) selectBlocks(pages [][]float32, c qwen4QSAConfig, count, limit int) {
	s.blocks = s.blocks[:0]
	scale := float32(1 / math.Sqrt(float64(c.IndexDim)))
	for pos := range count {
		key := qwen4QSAReadRow(pages, pos, c.IndexDim)
		var score float32
		for h := range c.IndexHeads {
			q := s.indexQuery[h*c.IndexDim : (h+1)*c.IndexDim]
			score += max(0, DotF32(q, key)) * scale
		}
		if len(s.blocks) < limit {
			s.blocks = append(s.blocks, qwen4QSABlock{position: pos, score: score})
			qwen4QSAHeapUp(s.blocks)
		} else if score > s.blocks[0].score {
			s.blocks[0] = qwen4QSABlock{position: pos, score: score}
			qwen4QSAHeapDown(s.blocks)
		}
	}
	// The reference mask visits the selected tokens in causal order.
	slices.SortFunc(s.blocks, func(a, b qwen4QSABlock) int { return cmp.Compare(a.position, b.position) })
}

func qwen4QSAWorse(a, b qwen4QSABlock) bool {
	return a.score < b.score || a.score == b.score && a.position > b.position
}

func qwen4QSAHeapUp(q []qwen4QSABlock) {
	for i := len(q) - 1; i > 0; {
		parent := (i - 1) / 2
		if !qwen4QSAWorse(q[i], q[parent]) {
			return
		}
		q[i], q[parent] = q[parent], q[i]
		i = parent
	}
}

func qwen4QSAHeapDown(q []qwen4QSABlock) {
	for i := 0; 2*i+1 < len(q); {
		child := 2*i + 1
		if child+1 < len(q) && qwen4QSAWorse(q[child+1], q[child]) {
			child++
		}
		if !qwen4QSAWorse(q[child], q[i]) {
			return
		}
		q[i], q[child] = q[child], q[i]
		i = child
	}
}

func qwen4QSAHead[T qwen4QSAElement](dst, query []float32, pages [][]T, scores []float32, selected []int, kvWidth, kv int, scale float32, dot func([]float32, []T) float32, axpy func([]float32, float32, []T)) {
	maximum := float32(math.Inf(-1))
	for i := range scores {
		pos := i
		if len(selected) != 0 {
			pos = selected[i]
		}
		row := qwen4QSAReadRow(pages, pos, 2*kvWidth)
		scores[i] = dot(query, row[kv:kv+len(query)]) * scale
		maximum = max(maximum, scores[i])
	}
	var sum float32
	for i, v := range scores {
		scores[i] = float32(math.Exp(float64(v - maximum)))
		sum += scores[i]
	}
	clear(dst)
	invSum := 1 / sum
	for i, v := range scores {
		pos := i
		if len(selected) != 0 {
			pos = selected[i]
		}
		row := qwen4QSAReadRow(pages, pos, 2*kvWidth)
		start := kvWidth + kv
		axpy(dst, v*invSum, row[start:start+len(dst)])
	}
}
