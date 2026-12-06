package engine

import (
	"fmt"
	"io"
	"os"
)

// Inkling's packed projections can span most of unified memory. Only bind
// views of actual file mappings. In split GGUFs, each weight may belong to a
// different mapping owned by Runner.Close.
func (r *Runner) prepareInklingMetal(options LoadOptions) {
	if r.kind != loadedInkling || !options.UseMetal || options.OutOfCore {
		return
	}
	logw := options.LogWriter
	if logw == nil {
		logw = io.Discard
	}
	if !MetalAvailable() {
		fmt.Fprintln(logw, "Inkling 2: Metal unavailable; using CPU")
		return
	}
	canBorrow := func(raw []byte) bool {
		if r.mappedFile != nil && r.mappedFile.IsMapped() && weightBytesInMapping(raw, r.mappedFile.Bytes()) {
			return true
		}
		for _, m := range r.extraMappedFiles {
			if m != nil && m.IsMapped() && weightBytesInMapping(raw, m.Bytes()) {
				return true
			}
		}
		return false
	}
	w := &r.inkling
	w.metalDecodeExperts = os.Getenv("GOPHERLLM_INKLING_METAL_DECODE_EXPERTS") == "1"
	if canBorrow(w.Output.Raw) {
		w.Output.Metal = prepareMetalWeight(w.Output.Raw, w.Output.Type, w.Output.Rows, w.Output.Cols, true)
	}
	metalLayers, attentionLayers := 0, 0
	for i := range w.Layers {
		layer := &w.Layers[i]
		layer.MetalAttention = prepareInklingMetalAttention(layer, canBorrow)
		if layer.MetalAttention != nil {
			attentionLayers++
		}
		if canBorrow(layer.MoE.Gate.Weight.Raw) && canBorrow(layer.MoE.Down.Weight.Raw) {
			layer.MetalExperts = prepareInklingMetalExperts(layer.MoE)
			if layer.MetalExperts != nil {
				metalLayers++
			}
		}
	}
	if os.Getenv("GOPHERLLM_NO_INKLING_RESIDENT") != "1" {
		w.resident = prepareInklingResident(r.config, w, canBorrow)
	}
	w.metalPrefill = w.resident != nil && os.Getenv("GOPHERLLM_NO_INKLING_RESIDENT_PREFILL") != "1"
	if metalLayers == 0 && attentionLayers == 0 && w.Output.Metal == nil && w.resident == nil {
		fmt.Fprintln(logw, "Inkling 2: no mapped tensors eligible for Metal; using CPU")
		return
	}
	fmt.Fprintf(logw, "Inkling 2 Metal: %d/%d expert banks, %d/%d attention groups, vocabulary projection %t, expert decode %t\n",
		metalLayers, len(w.Layers), attentionLayers, len(w.Layers), w.Output.Metal != nil, w.resident == nil && metalLayers > 0 && w.metalDecodeExperts)
	if w.resident != nil {
		fmt.Fprintf(logw, "Inkling 2 Metal: resident decode graph available, resident prefill %t\n", w.metalPrefill)
	}
	r.warmupMetalPipelines(true)
}

func releaseInklingMetalWeights(w *inklingWeights) {
	w.resident.close()
	w.resident = nil
	if w.Output.Metal != nil {
		releaseMetalWeight(w.Output.Metal)
		w.Output.Metal = nil
	}
	for i := range w.Layers {
		layer := &w.Layers[i]
		if layer.MetalAttention != nil {
			releaseInklingMetalAttention(layer.MetalAttention)
			layer.MetalAttention = nil
		}
		if layer.MetalExperts != nil {
			releaseInklingMetalExperts(layer.MetalExperts)
			layer.MetalExperts = nil
		}
	}
}
