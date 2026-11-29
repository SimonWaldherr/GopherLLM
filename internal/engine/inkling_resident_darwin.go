//go:build darwin && cgo && metal

package engine

import (
	"context"
	"os"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

type inklingDecode struct {
	state   *metalbackend.InklingGraphState
	start   int
	tokens  []uint32
	prefill int
	failed  bool
}

func (d *inklingDecode) prefilled() int    { return d.prefill }
func (d *inklingDecode) layerBatched() int { return d.state.LayerBatchedTokens() }
func (d *inklingDecode) moeBatched() int   { return d.state.MoEBatchedTokens() }

func releaseInklingDecode(cache *KVCache) {
	if cache != nil && cache.inkling != nil {
		s := &cache.inkling.decode
		s.state.Close()
		*s = inklingDecode{}
	}
}

func (r *Runner) restoreInklingDecode(ctx context.Context, cache *KVCache, buf *DecodeBuffer) error {
	d := &cache.inkling.decode
	if d.state == nil {
		return nil
	}
	d.state.Close()
	d.state = nil
	d.failed = true
	// The CPU state is still at the upload boundary. Replay only accepted
	// device tokens, even if the failed command wrote part of its next KV row.
	defer func() { d.tokens, d.prefill = nil, 0 }()
	if d.prefill != 0 {
		if err := r.prefillInklingCPU(ctx, cache, buf, d.tokens[:d.prefill], d.start, nil); err != nil {
			return err
		}
	}
	for i, token := range d.tokens[d.prefill:] {
		if err := ctx.Err(); err != nil {
			return err
		}
		r.forwardInklingBody(cache, buf, token, d.start+d.prefill+i)
	}
	return nil
}

func (r *Runner) inklingDecodeState(ctx context.Context, cache *KVCache, pos int) (*inklingDecode, error) {
	w := &r.inkling
	if w.resident == nil || cache == nil || cache.inkling == nil {
		return nil, nil
	}
	d := &cache.inkling.decode
	if d.failed {
		return nil, nil
	}
	if d.state == nil {
		state := w.resident.graph.NewState(cache.MaxLen, pos)
		if state == nil {
			d.failed = true
			return nil, nil
		}
		if pos > 0 {
			for i, visit := range cache.inkling.visits {
				if err := ctx.Err(); err != nil {
					state.Close()
					return nil, err
				}
				if !state.Upload(i, visit.key, visit.value, visit.conv) {
					state.Close()
					d.failed = true
					return nil, nil
				}
			}
		}
		d.state, d.start = state, pos
	}
	return d, nil
}

func (r *Runner) tryInklingResident(ctx context.Context, cache *KVCache, buf *DecodeBuffer, token uint32, pos int, logits *[]float32) (bool, error) {
	d, err := r.inklingDecodeState(ctx, cache, pos)
	if d == nil {
		return false, err
	}
	w := &r.inkling
	r.inklingEmbedding(token, &buf.X)
	ensureLenNoClear(logits, r.config.VocabSize)
	if !d.state.Step(pos, w.positionScale(pos), buf.X, *logits) {
		return false, r.restoreInklingDecode(ctx, cache, buf)
	}
	d.tokens = append(d.tokens, token)
	if w.LogitSoftcap > 0 {
		buf.inkling.softcapLogits(*logits, w.LogitSoftcap)
	}
	return true, nil
}

func (r *Runner) tryPrefillInklingResident(ctx context.Context, cache *KVCache, buf *DecodeBuffer, tokens []uint32, startPos int, logits *[]float32) (bool, error) {
	d, err := r.inklingDecodeState(ctx, cache, startPos)
	if d == nil {
		return false, err
	}
	chunk := min(d.state.PrefillChunkSize(), prefillChunkSize(r.config))
	if os.Getenv("GOPHERLLM_NO_BATCH_PREFILL") != "" {
		chunk = 1
	}
	w, dim := &r.inkling, r.config.Dim
	var scales [metalbackend.InklingGraphPrefillChunk]float32
	for start := 0; start < len(tokens); start += chunk {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		end := min(start+chunk, len(tokens))
		part := tokens[start:end]
		pos := startPos + start
		ensureLenNoClear(&buf.inkling.inputData, len(part)*dim)
		embeddings := buf.inkling.inputData
		for i, token := range part {
			row := embeddings[i*dim : (i+1)*dim : (i+1)*dim]
			r.inklingEmbedding(token, &row)
			scales[i] = w.positionScale(pos + i)
		}
		var out, hidden []float32
		if end == len(tokens) {
			if logits != nil {
				ensureLenNoClear(logits, r.config.VocabSize)
				out = *logits
			} else {
				ensureLenNoClear(&buf.XN, dim)
				hidden = buf.XN
			}
		}
		if !d.state.Prefill(pos, scales[:len(part)], embeddings, out, hidden) {
			if err := r.restoreInklingDecode(ctx, cache, buf); err != nil {
				return true, err
			}
			return true, r.prefillInklingCPU(ctx, cache, buf, tokens[start:], pos, logits)
		}
		if d.prefill == len(d.tokens) {
			d.prefill += len(part)
		}
		d.tokens = append(d.tokens, part...)
		if w.LogitSoftcap > 0 && out != nil {
			buf.inkling.softcapLogits(out, w.LogitSoftcap)
		}
	}
	return true, nil
}
