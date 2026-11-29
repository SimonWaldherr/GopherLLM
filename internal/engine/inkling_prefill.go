package engine

import (
	"context"
	"os"
)

const inklingPrefillScratchBytes = 8 << 20

type inklingPromptToken struct {
	inklingResidualScratch
	current []float32
	tau     float32
}

func (r *Runner) prefillInklingAt(ctx context.Context, cache *KVCache, buf *DecodeBuffer, tokens []uint32, startPos int, logits *[]float32) error {
	if len(tokens) == 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if r.inkling.metalPrefill {
		if handled, err := r.tryPrefillInklingResident(ctx, cache, buf, tokens, startPos, logits); handled || err != nil {
			return err
		}
	}
	if err := r.restoreInklingDecode(ctx, cache, buf); err != nil {
		return err
	}
	return r.prefillInklingCPU(ctx, cache, buf, tokens, startPos, logits)
}

func (r *Runner) prefillInklingCPU(ctx context.Context, cache *KVCache, buf *DecodeBuffer, tokens []uint32, startPos int, logits *[]float32) error {
	w := &r.inkling
	blockCount := (len(w.Layers) + w.BlockSize - 1) / w.BlockSize
	bytesPerToken := 4*int64(r.config.Dim)*int64(2*blockCount+5) + 48*int64(blockCount)
	chunk := min(32, prefillChunkSize(r.config), max(1, int(inklingPrefillScratchBytes/bytesPerToken)))
	if os.Getenv("GOPHERLLM_NO_BATCH_PREFILL") != "" {
		chunk = 1
	}
	for start := 0; start < len(tokens); start += chunk {
		if err := ctx.Err(); err != nil {
			return err
		}
		part := tokens[start:min(start+chunk, len(tokens))]
		if len(part) == 1 {
			r.forwardInklingBody(cache, buf, part[0], startPos+start)
		} else if err := r.forwardInklingChunk(ctx, cache, buf, part, startPos+start, blockCount); err != nil {
			return err
		}
	}
	if len(tokens) != 0 && logits != nil {
		r.projectInklingLogits(buf, logits)
	}
	return nil
}

// Process a contiguous set of prompt positions at each logical layer visit
// so nearby tokens can reuse resident weights. Every visit still updates its
// own KV and convolution caches in position order, including repeated passes
// through the same physical layer.
func (r *Runner) forwardInklingChunk(ctx context.Context, cache *KVCache, buf *DecodeBuffer, tokens []uint32, startPos, blockCount int) error {
	cfg, w := r.config, &r.inkling
	s := &buf.inkling
	s.prepare(cfg.Dim, blockCount)
	if len(s.prompt) < len(tokens) {
		s.prompt = append(s.prompt, make([]inklingPromptToken, len(tokens)-len(s.prompt))...)
	}
	prompt := s.prompt[:len(tokens)]
	for i, token := range tokens {
		state := &prompt[i]
		state.prepare(cfg.Dim, blockCount)
		r.inklingEmbedding(token, &state.current)
		state.tau = w.positionScale(startPos + i)
	}

	visit, bank, count := 0, 0, 0
	previousCount, preludeCount := 0, 0
	groupExperts := os.Getenv("GOPHERLLM_NO_MOE_PREFILL") == ""
	step := func(physical int, withMessages bool) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		layer := &w.Layers[physical]
		stateCache := &cache.inkling.visits[visit]
		metalGrouped := groupExperts && w.resident == nil && inklingMetalExpertsPrefillReady(layer.MetalExperts, layer.MoE, len(prompt))
		grouped := metalGrouped || groupExperts && moePrefillReady(layer.MoE, len(prompt))
		if grouped {
			reuseBatchViews(&s.inputData, &s.promptInputs, len(prompt), cfg.Dim)
			reuseBatchViews(&s.ffnData, &s.promptFFN, len(prompt), cfg.Dim)
		}
		startCount := count
		for i := range prompt {
			state := &prompt[i]
			if withMessages {
				s.loopMessages(layer.LoopQueries, state.blocks[1-bank][preludeCount+1:previousCount], state.prior)
			}
			if grouped {
				count = inklingLayerPrepareFFN(cfg, w, layer, physical, startPos+i, cache.MaxLen,
					stateCache, state.current, state.blocks[bank], startCount, withMessages, state.tau, buf)
				copy(s.promptInputs[i], s.inputs[0])
			} else {
				count = inklingLayerForward(cfg, w, layer, physical, startPos+i, cache.MaxLen,
					stateCache, state.current, state.blocks[bank], startCount, withMessages, state.tau, buf)
			}
		}
		if grouped {
			var err error
			ok := true
			if metalGrouped {
				ok, err = inklingMetalExpertsPrefill(ctx, layer.MetalExperts, layer.MoE, s.promptInputs, s.inputData, s.ffnData, buf)
			} else {
				err = sparseMoEPrefill(ctx, layer.MoE, s.promptInputs, s.promptFFN, buf)
			}
			if err != nil {
				return err
			}
			kvWidth := cfg.NKVHeads * cfg.HeadDim
			for i := range prompt {
				ffn := s.promptFFN[i]
				if !ok {
					sparseMoEForward(layer.MoE, s.promptInputs[i], buf)
					ffn = buf.Proj
				}
				inklingLayerFinishFFN(w, layer, stateCache, kvWidth, startPos+i, prompt[i].current, ffn)
			}
		}
		visit++
		return nil
	}
	for i := 0; i < w.LoopStart; i++ {
		if err := step(i, false); err != nil {
			return err
		}
	}
	preludeCount = count
	for i := range prompt {
		copy(prompt[i].prelude, prompt[i].current)
	}
	for pass := 0; pass < w.LoopCount; pass++ {
		if pass > 0 {
			previousCount = count
			count = preludeCount
			bank = 1 - bank
			for i := range prompt {
				prompt[i].resetLoopPass(prompt[i].current, bank, preludeCount)
			}
		}
		for i := w.LoopStart; i < w.LoopEnd; i++ {
			if err := step(i, pass > 0); err != nil {
				return err
			}
		}
	}
	for i := w.LoopEnd; i < len(w.Layers); i++ {
		if err := step(i, false); err != nil {
			return err
		}
	}
	last := &prompt[len(prompt)-1]
	copy(buf.X, last.current)
	r.finishInklingBody(buf, buf.X, last.blocks[bank][:count])
	return nil
}
