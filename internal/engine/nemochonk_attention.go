package engine

import "math"

func (w *nemoWeights) attention(c Config, l *nemoLayer, cache *KVCache, b *DecodeBuffer, pos int) {
	slot := l.slot
	cache.storeKV(slot, pos, b.K, b.V)
	// Every position is visible until the sparse window fills. Short
	// requests avoid allocating index keys and running the indexer entirely.
	if cache.MaxLen > w.topK {
		if selected := cache.nemo.indexPositions(l.index, slot, b.XN, pos, w.topK, w.indexEps); len(selected) > 0 {
			cache = cache.nemo.gatherRows(cache, slot, selected)
			slot, pos = 0, len(selected)-1
		}
	}
	ensureLenNoClear(&b.AttnOut, c.NHeads*c.ValueDim)
	clear(b.AttnOut)
	scale := float32(1 / math.Sqrt(float64(c.HeadDim)))
	cache.attendHeadGroup(slot, 0, b.Q, c.NHeads, c.HeadDim, c.ValueDim, 0, pos, scale, 0, b.AttnOut)
}

func (s *nemoState) indexPositions(idx *nemoIndexer, slot int, x []float32, pos, k int, eps float32) attentionTopK {
	idx.k.MatvecInto(x, &s.indexK)
	layerNormInto(s.indexK, idx.kNorm, idx.kBias, eps, &s.indexK)
	keys := append(s.keys[slot][:pos*nemoIndexDim], s.indexK...)
	s.keys[slot] = keys
	if pos < k {
		return nil
	}

	layerNormInto(x, idx.qNorm, idx.qBias, eps, &s.indexQ)
	idx.q.MatvecInto(s.indexQ, &s.indexK)
	idx.proj.MatvecInto(x, &s.indexWeights)
	return s.indexTopK(keys, s.indexK, s.indexWeights, k)
}

func (s *nemoState) indexTopK(keys, q, weights []float32, k int) attentionTopK {
	n := len(keys) / nemoIndexDim
	ensureLenNoClear(&s.scores, n)
	parallelRows(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			key := keys[i*nemoIndexDim : (i+1)*nemoIndexDim]
			var score float32
			for h, w := range weights {
				query := q[h*nemoIndexDim : (h+1)*nemoIndexDim]
				score += w * max(float32(0), DotF32(key, query))
			}
			s.scores[i] = score
		}
	})
	// A common positive scaling factor does not affect the top-k set.
	s.selected = s.selected[:0]
	for i, score := range s.scores {
		s.selected.consider(i, score, k)
	}
	s.selected.causalOrder()
	return s.selected
}

// Gather once per layer, then reuse the existing format-specific MQA
// kernels for all heads. The full cache remains available for later queries.
func (s *nemoState) gatherRows(src *KVCache, slot int, selected attentionTopK) *KVCache {
	if s.gather == nil {
		s.gather = newKVCacheWithFormat(1, src.PerPosKDim, src.PerPosVDim, len(selected), src.kvFormat())
	}
	dst := s.gather
	switch src.kvFormat() {
	case kvF16:
		nemoGather(dst.K16[0], src.K16[slot], src.PerPosKDim, selected)
		nemoGather(dst.V16[0], src.V16[slot], src.PerPosVDim, selected)
	case kvI8:
		nemoGather(dst.K8[0], src.K8[slot], q8RowBytes(src.PerPosKDim), selected)
		nemoGather(dst.V8[0], src.V8[slot], q8RowBytes(src.PerPosVDim), selected)
	default:
		nemoGather(dst.K[0], src.K[slot], src.PerPosKDim, selected)
		nemoGather(dst.V[0], src.V[slot], src.PerPosVDim, selected)
	}
	return dst
}

func nemoGather[T any](dst, src []T, width int, selected attentionTopK) {
	for i, e := range selected {
		from := e.position * width
		copy(dst[i*width:], src[from:from+width])
	}
}
