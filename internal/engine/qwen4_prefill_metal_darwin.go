//go:build darwin && cgo && metal

package engine

import (
	"os"
	"runtime"
)

// Prefill keeps recurrence and attention on the CPU. Only an existing resident
// graph's borrowed matrices are used; enabling this option prepares no weights
// and does not change CPU state ownership or precision.
func (r *Runner) qwen4MetalPrefillReady() bool {
	g := r.qwen4.resident
	return os.Getenv("GOPHERLLM_QWEN4_METAL_PREFILL") == "1" && g.admitsRequest() && g.graph != nil
}

func (r *Runner) qwen4MetalPrefillInputs(layer int, input, qkv, betaAlpha []float32, batch int) bool {
	g := r.qwen4.resident
	ok := g.graph.DeltaInputsBatch(layer, input, qkv, betaAlpha, batch)
	runtime.KeepAlive(g)
	return ok
}

func (r *Runner) qwen4MetalPrefillOutput(layer int, input []float32, stride int, output []float32, batch int) bool {
	g := r.qwen4.resident
	ok := g.graph.DeltaOutputBatch(layer, input, stride, output, batch)
	runtime.KeepAlive(g)
	return ok
}
