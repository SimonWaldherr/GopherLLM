package engine

import (
	"errors"
	"io"
)

// CoreMLFFNOptions selects devices for explicitly exported prefill FFNs.
// The default permits CPU and Neural Engine execution, leaving the GPU to
// Metal. Core ML decides where each operation executes.
type CoreMLFFNOptions struct {
	CPUOnly bool
	// AutoTune compares warm CPU-only and CPU/Neural Engine predictions at
	// attachment time. If both device modes are valid, CPU-only must be at
	// least 10% faster in two trials. Candidates are loaded sequentially per
	// layer and must pass the source quality probe. This adds startup work;
	// calibrate on an otherwise idle machine.
	// AutoTune and CPUOnly are mutually exclusive.
	AutoTune bool
	// LogWriter receives optional calibration timings and the chosen device
	// permission. The optional prefill probe reports complete prompt timings.
	LogWriter io.Writer
}

// QualifyCoreMLFFN measures explicitly exported FFNs against the existing
// full-prompt prefill path using 2–1024 representative token IDs. It returns
// true when the exports are enabled for the measured shape. A false result
// without an error leaves the runner on native prefill and releases the
// exports. Invalid manifests or a failed native probe leave the old selection.
func (r *Runner) QualifyCoreMLFFN(manifests []string, opts CoreMLFFNOptions, tokens []uint32) (bool, error) {
	if len(manifests) == 0 || len(tokens) == 0 {
		return false, errors.New("coreml FFN: qualification requires manifests and prefill token IDs")
	}
	return r.configureCoreMLFFN(manifests, opts, tokens)
}

type coreMLFFNPrefillShape struct {
	tokens, chunk, threads int
	kv                     kvFormat
	q8                     bool
}

func (r *Runner) coreMLFFNShape(cache *KVCache, tokens int) coreMLFFNPrefillShape {
	chunk := r.prefillChunkSize()
	if r.kind == loadedQwen35 {
		chunk = min(chunk, 32)
	}
	return coreMLFFNPrefillShape{
		tokens: tokens, chunk: min(chunk, tokens), threads: numThreads(), kv: cache.kvFormat(), q8: useQ8Activations.Load(),
	}
}

func (r *Runner) coreMLFFNForPrefill(cache *KVCache, tokens, startPos int) coreMLFFNSet {
	if shape := r.coreMLFFNQualified; shape.tokens != 0 &&
		(cache == nil || startPos != 0 || tokens != shape.tokens || r.coreMLFFNShape(cache, tokens) != shape) {
		return nil
	}
	return r.coreMLFFN
}
