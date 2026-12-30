package engine

import (
	"fmt"
	"math"
)

// GGUFKVEstimate reports the memory for one sequence's attention cache.
// Index keys stay in FP32 for every precision. I8Bytes is zero if Q8_0
// storage is unavailable. Recurrent state, scratch and weights are excluded.
type GGUFKVEstimate struct {
	ContextTokens int   `json:"context_tokens"`
	Layers        int   `json:"layers"`
	F32Bytes      int64 `json:"f32_bytes"`
	F16Bytes      int64 `json:"f16_bytes"`
	I8Bytes       int64 `json:"i8_bytes"`
}

// EstimateGGUFKV estimates KV cache bytes at a requested context length,
// from 1 through the model's configured maximum. It uses only the parsed
// header. Models without attention, such as Mamba2, need no KV storage.
func EstimateGGUFKV(g *GGUFFile, contextTokens int) (GGUFKVEstimate, error) {
	if g == nil {
		return GGUFKVEstimate{}, fmt.Errorf("missing GGUF header")
	}
	return ggufKVGeometryFor(g, ggufAnalysisConfig(g)).estimate(contextTokens)
}

func ggufAnalysisConfig(g *GGUFFile) Config {
	// ConfigFromGGUF may expand a sliding-window period into a bool per
	// layer. Never allocate from an untrusted count larger than the parser's
	// entire tensor limit, even when the report has no tensor descriptors.
	arch, prefix := ResolveArchitecture(g)
	if g.GetU32(prefix+".block_count", 0) > 1<<20 {
		return Config{Arch: arch}
	}
	return ConfigFromGGUF(g)
}

type ggufKVGeometry struct {
	cfg      Config
	layers   int
	topK     int64
	indexDim int64
	ratios   []uint32
}

func ggufKVGeometryFor(g *GGUFFile, cfg Config) ggufKVGeometry {
	// KV cache: per position, every physical KV layer stores
	// NKVHeads*HeadDim keys plus NKVHeads*ValueDim values as f32. Gemma 4 E2B
	// has a query-only shared-KV tail, so its physical cache depth is smaller
	// than the decoder depth (35-20=15 in the local E2B GGUF).
	geom := ggufKVGeometry{cfg: cfg, layers: cfg.NLayers}
	// Qwen 3.5/3.6/3.8 compacts the cache to only its full-attention blocks; its
	// remaining blocks use DeltaNet recurrent state. A pure Mamba2 graph has
	// no K/V cache at all. Matching these runtime allocations keeps a model
	// inspector from overstating memory by up to 4x.
	switch cfg.Arch {
	case nemoChonkArch:
		geom.topK = int64(g.GetU32(nemoChonkArch+".attention.indexer.top_k", 2048))
		if heads, ok := g.GetU32Array(nemoChonkArch + ".attention.head_count_kv"); ok && len(heads) == cfg.NLayers {
			geom.layers = 0
			for _, count := range heads {
				if count != 0 {
					geom.layers++
				}
			}
		}
	case "qwen35", "qwen35moe", quokkaArch:
		geom.layers = qwen35KVCacheLayerCount(g, cfg.NLayers)
	case qwen4Arch:
		trunk := int(max(0, int64(cfg.NLayers)-int64(g.GetU32(qwen4Arch+".nextn_predict_layers", 0))))
		ratios, _ := g.GetU32Array(qwen4Arch + ".attention.compress_ratios")
		geom.ratios = ratios[:min(len(ratios), trunk)]
		geom.indexDim = int64(g.GetU32(qwen4Arch+".attention.indexer.key_length", 0))
		if flags, err := qwen4RecurrentLayers(g, cfg.NLayers); err == nil && trunk > 0 {
			geom.layers = 0
			for _, recurrent := range flags[:trunk] {
				if !recurrent {
					geom.layers++
				}
			}
		}
	case "mamba2":
		geom.layers = 0
	case "gemma4":
		if shared := int(g.GetU32("gemma4.attention.shared_kv_layers", 0)); shared > 0 && shared < geom.layers {
			geom.layers -= shared
		}
	}
	return geom
}

func (c ggufKVGeometry) estimate(tokens int) (GGUFKVEstimate, error) {
	cfg := c.cfg
	if cfg.NLayers <= 0 {
		return GGUFKVEstimate{}, fmt.Errorf("missing or invalid GGUF layer count")
	}
	if tokens < 1 || tokens > cfg.MaxSeqLen {
		return GGUFKVEstimate{}, fmt.Errorf("context length %d outside model range 1..%d", tokens, cfg.MaxSeqLen)
	}
	out := GGUFKVEstimate{ContextTokens: tokens, Layers: c.layers}
	if c.layers == 0 {
		return out, nil
	}
	// kvCacheBytes uses int for row widths (including the Q8_0 scale
	// bytes), then int64 for the complete allocation. Bound both before
	// calling it. Positions are uint32 in GGUF and depth is capped above.
	if cfg.HeadDim <= 0 || cfg.ValueDim <= 0 || cfg.NKVHeads <= 0 ||
		cfg.NKVHeads > math.MaxInt/4/max(cfg.HeadDim, cfg.ValueDim) {
		return GGUFKVEstimate{}, fmt.Errorf("missing or invalid GGUF KV dimensions")
	}
	kDim, vDim := cfg.NKVHeads*cfg.HeadDim, cfg.NKVHeads*cfg.ValueDim
	rows := int64(tokens) * int64(c.layers)
	if int64(kDim+vDim) > math.MaxInt64/4/rows {
		return GGUFKVEstimate{}, fmt.Errorf("GGUF KV cache size exceeds int64")
	}
	out.F32Bytes = kvCacheBytes(c.layers, kDim, vDim, tokens, kvF32)
	out.F16Bytes = kvCacheBytes(c.layers, kDim, vDim, tokens, kvF16)
	if cfg.Arch != qwen4Arch && kvI8Eligible(kDim, vDim, cfg.HeadDim, cfg.ValueDim) {
		out.I8Bytes = kvCacheBytes(c.layers, kDim, vDim, tokens, kvI8)
	}

	// Nemo adds one index key per stored row beyond the top-k threshold.
	// Qwen4 stores compressed index keys in whole pages per attention layer.
	var indexRows, indexDim int64
	switch cfg.Arch {
	case nemoChonkArch:
		if int64(tokens) > c.topK {
			indexRows, indexDim = rows, nemoIndexDim
		}
	case qwen4Arch:
		indexDim = c.indexDim
		for _, ratio := range c.ratios {
			if ratio > 1 {
				keys := int64(tokens) / int64(ratio)
				indexRows += (keys + qwen4QSAPage - 1) / qwen4QSAPage * qwen4QSAPage
			}
		}
	}
	if indexRows > 0 && indexDim > (math.MaxInt64-out.F32Bytes)/4/indexRows {
		return GGUFKVEstimate{}, fmt.Errorf("GGUF KV cache with index exceeds int64")
	}
	indexBytes := indexRows * indexDim * 4
	out.F32Bytes += indexBytes
	out.F16Bytes += indexBytes
	if out.I8Bytes > 0 {
		out.I8Bytes += indexBytes
	}
	return out, nil
}
