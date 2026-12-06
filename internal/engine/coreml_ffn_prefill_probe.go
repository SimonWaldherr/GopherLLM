//go:build coreml

package engine

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"
)

func (r *Runner) validateCoreMLPrefillProbe(tokens []uint32) error {
	if len(tokens) < 2 || len(tokens) > 1024 || len(tokens) >= r.config.MaxSeqLen {
		return errors.New("coreml FFN: prefill probe requires 2–1024 tokens below the context limit")
	}
	for _, token := range tokens {
		if uint64(token) >= uint64(r.config.VocabSize) {
			return errors.New("coreml FFN: prefill probe token outside the vocabulary")
		}
	}
	return nil
}

func (r *Runner) qualifyCoreMLPrefill(ffn coreMLFFNSet, tokens []uint32, setup time.Duration, logw io.Writer) (coreMLFFNPrefillShape, error) {
	var rejected coreMLFFNPrefillShape
	k, v, head, kvHeads, valueHead := r.cacheDims()
	length := len(tokens) + 1
	format, _ := r.generationKVFormat(length, kvI8Eligible(k, v, head, valueHead))
	layers := r.kvCacheLayerCount()
	var recurrentLayers int
	bytes := kvCacheBytes(layers, k, v, length, format)
	if r.kind == loadedQwen35 {
		recurrentLayers = qwen35RecurrentLayerCount(r.qwen35)
		conv, state := qwen35CacheLayout(r.config, recurrentLayers).sizes()
		bytes += 4 * (conv + state)
	}
	if bytes > maxReusableKVCacheBytes {
		return rejected, errors.New("coreml FFN: prefill probe cache exceeds 512 MiB")
	}
	cache := r.allocateGenerationKV(layers, k, v, length, format)
	buf := NewDecodeBuffer(r.config, head, kvHeads, valueHead)
	buf.metalMapping = r.metalMapping
	buf.metalShardMappings = r.metalShardMappings
	defer releaseTransientMetalCache(buf, cache, nil)
	forward := r.prefillBatchedWithCoreML
	if r.kind == loadedQwen35 {
		cache.Qwen35 = newQwen35Cache(r.config, recurrentLayers)
		if !r.canBatchQwen35() && !r.canBatchQwen35Metal(cache) {
			fmt.Fprintln(logw, "Core ML prefill probe: no compatible batched Qwen path")
			return rejected, nil
		}
		forward = r.prefillQwen35WithCoreML
	} else if !r.canBatchPrefill() {
		fmt.Fprintln(logw, "Core ML prefill probe: no compatible batched path")
		return rejected, nil
	}

	var logits []float32
	var projected int
	buf.coreMLFFNProbe = &projected
	measure := func(candidate coreMLFFNSet) (time.Duration, error) {
		if cache.Qwen35 != nil {
			cache.Qwen35.reset()
		}
		projected = 0
		start := time.Now()
		err := forward(context.Background(), cache, buf, tokens, 0, &logits, candidate)
		return time.Since(start), err
	}
	firstNative, err := measure(nil)
	if err != nil {
		return rejected, fmt.Errorf("coreml FFN: native prefill probe: %w", err)
	}
	reference := append([]float32(nil), logits...)
	firstCandidate, err := measure(ffn)
	if err != nil || projected == 0 || !coreMLPrefillMatches(reference, logits) {
		fmt.Fprintln(logw, "Core ML prefill probe: retained native path (no usable Core ML execution with matching logits)")
		return rejected, nil
	}

	var native, candidate [4]float64
	for i := range native {
		sets := [2]coreMLFFNSet{nil, ffn}
		if i%2 == 1 {
			sets[0], sets[1] = sets[1], sets[0]
		}
		for _, set := range sets {
			elapsed, err := measure(set)
			if set == nil {
				if err != nil {
					return rejected, fmt.Errorf("coreml FFN: native prefill probe: %w", err)
				}
				native[i] = float64(elapsed)
			} else {
				if err != nil || projected == 0 || !coreMLPrefillMatches(reference, logits) {
					fmt.Fprintln(logw, "Core ML prefill probe: retained native path (inconsistent execution or logits)")
					return rejected, nil
				}
				candidate[i] = float64(elapsed)
			}
		}
	}
	nativeMedian, candidateMedian := medianFloat(native[:]), medianFloat(candidate[:])
	fmt.Fprintf(logw, "Core ML prefill probe (%d tokens), export setup %s, first native %s, first candidate %s, warm native %s, warm candidate %s\n",
		len(tokens), setup.Round(time.Millisecond), firstNative.Round(time.Millisecond), firstCandidate.Round(time.Millisecond),
		time.Duration(nativeMedian).Round(time.Microsecond), time.Duration(candidateMedian).Round(time.Microsecond))
	if !coreMLPrefillFaster(native, candidate) {
		fmt.Fprintln(logw, "  retained native prefill")
		return rejected, nil
	}
	savings := time.Duration(nativeMedian - candidateMedian)
	extraStart := setup + max(0, firstCandidate-firstNative)
	fmt.Fprintf(logw, "  selected Core ML for the measured shape (setup amortizes after about %d warm prompts)\n",
		1+(extraStart-1)/savings)
	return r.coreMLFFNShape(cache, len(tokens)), nil
}

func coreMLPrefillMatches(reference, logits []float32) bool {
	if len(reference) == 0 || len(reference) != len(logits) || argmaxFiniteToken(reference) != argmaxFiniteToken(logits) {
		return false
	}
	return checkCoreMLFFNQuality(coreMLFFNManifest{Tokens: 1, Dimension: len(logits)}, logits, reference) == nil
}

func coreMLPrefillFaster(native, candidate [4]float64) bool {
	wins := 0
	for i := range native {
		if candidate[i] > 0 && candidate[i] < native[i] {
			wins++
		}
	}
	return wins >= 3 && medianFloat(candidate[:]) <= .95*medianFloat(native[:])
}
