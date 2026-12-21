package engine

// prefixCacheState points at the retained generation workspace. tokens are
// exactly the positions resident in it. promptLogits is a bounded,
// vocab-sized snapshot taken before sampling mutates the live logits; it lets
// an identical request skip even the final prompt-token forward pass. Greedy
// Q6_K output can retain its exact next token instead, avoiding that large
// snapshot and preserving the GPU no-readback win across an identical prompt.
// Qwen35 additionally needs its DeltaNet state to resume the prefix. A chat
// boundary borrows the unchanged live state; independent checkpoints remain
// valid for callers that explicitly captured one. Qwen4 can reuse an identical
// prompt while its CPU state is still at that boundary. Runner.genLock protects
// the whole structure and invalidates the boundary before live state changes.
type prefixCacheState struct {
	cache                     *KVCache
	tokens                    []uint32
	promptTokens              int
	promptLogits              []float32
	promptGreedyToken         uint32
	promptGreedyRepeatPenalty float32
	promptHasGreedyToken      bool
	qwen35                    *Qwen35Cache
	// qwen35MTP is only present for a request that opted into MTP. Its KV rows
	// remain in the shared workspace alongside ordinary Qwen K/V; this tiny
	// snapshot carries the one recurrent boundary value that those rows need.
	qwen35MTP []float32
}

func (r *Runner) cacheDims() (int, int, int, int, int) {
	if r.kind == loadedMamba2 {
		// Pure Mamba2 has no attention graph. Keep an empty KVCache shell so
		// generation's common workspace lifecycle can own its recurrent state.
		return 0, 0, 0, 0, 0
	}
	if r.kind == loadedNemotronH {
		// Soofi uses a shared attention shape on its six attention blocks;
		// Mamba/MoE blocks have no K/V entries but retain their layer index.
		return r.config.NKVHeads * r.config.HeadDim, r.config.KVDim, r.config.HeadDim, r.config.NKVHeads, r.config.ValueDim
	}
	if r.kind == loadedGemma4 {
		if r.gemma4.Native {
			maxKDim, maxVDim, maxHD, maxKV, maxVal := 0, 0, 0, 0, 0
			for _, l := range r.gemma4.Layers {
				maxKDim = max(maxKDim, l.NKVHeads*l.HeadDim)
				maxVDim = max(maxVDim, l.NKVHeads*l.ValueDim)
				maxHD = max(maxHD, l.HeadDim)
				maxKV = max(maxKV, l.NKVHeads)
				maxVal = max(maxVal, l.ValueDim)
			}
			return maxKDim, maxVDim, maxHD, maxKV, maxVal
		}
		maxHD, maxKV, maxVal := r.config.HeadDim, r.config.NKVHeads, r.config.ValueDim
		for _, l := range r.gemma4.Layers {
			maxHD = max(maxHD, l.HeadDim)
			maxKV = max(maxKV, l.NKVHeads)
			maxVal = max(maxVal, l.ValueDim)
		}
		return maxKV * maxHD, maxKV * maxVal, maxHD, maxKV, maxVal
	}
	return r.config.NKVHeads * r.config.HeadDim, r.config.KVDim, r.config.HeadDim, r.config.NKVHeads, r.config.ValueDim
}

// kvCacheLayerCount is normally the model's decoder depth. Qwen3.5/3.6/3.8 is a
// hybrid graph, though: only its periodic full-attention layers ever access
// K/V rows. DeltaNet layers keep their separate recurrent state, so reserving
// K/V for every decoder layer wastes three quarters of the cache for the
// standard every-fourth-layer schedule.
func (r *Runner) kvCacheLayerCount() int {
	if r.kind == loadedNemoChonk {
		return r.nemo.attentionLayers
	}
	if r.kind == loadedQwen4 {
		return 0 // The indexed attention owns paged K/V independently.
	}
	if r.kind == loadedQwen35 {
		return qwen35AttentionLayerCount(r.qwen35)
	}
	if r.kind == loadedGemma4 && r.gemma4.Native {
		return nativeGemma4KVCacheLayerCount(r.gemma4)
	}
	return r.config.NLayers
}

const maxReusableKVCacheBytes int64 = 512 << 20

func kvCacheBytes(layers, kDim, vDim, cacheLen int, format kvFormat) int64 {
	if format == kvI8 {
		// Q8_0 is 34 bytes per 32-element block (1.0625 B/elem), not a flat
		// per-element multiplier like f32/f16 — computing bytesPerRow first
		// keeps the block rounding exact instead of approximating it.
		bytesPerRow := int64(q8RowBytes(kDim) + q8RowBytes(vDim))
		return int64(layers) * bytesPerRow * int64(cacheLen)
	}
	elemBytes := int64(4)
	if format == kvF16 {
		elemBytes = 2
	}
	return int64(layers) * int64(kDim+vDim) * int64(cacheLen) * elemBytes
}

func kvCacheStorageBytes(cache *KVCache) int64 {
	if cache == nil {
		return 0
	}
	if cache.inkling != nil {
		var bytes int64
		for _, visit := range cache.inkling.visits {
			bytes += 4 * (int64(cap(visit.key)) + int64(cap(visit.value)) + int64(cap(visit.conv)))
		}
		return bytes
	}
	if cache.qwen4 != nil {
		var bytes int64
		for i := range cache.qwen4.qsa {
			layer := &cache.qwen4.qsa[i]
			bytes += int64(len(layer.tail)) * 4
			for _, pages := range [][][]float32{layer.pages, layer.indexPages} {
				for _, page := range pages {
					bytes += int64(len(page)) * 4
				}
			}
			for _, page := range layer.pages16 {
				bytes += int64(len(page)) * 2
			}
		}
		return bytes
	}
	positions := int64(cache.layerCount()) * int64(cache.MaxLen)
	if cache.ergoWindow != 0 {
		for _, local := range cache.ergoLocal {
			if local {
				positions -= int64(cache.MaxLen - 2*cache.ergoWindow)
			}
		}
	}
	bytes := positions * kvCacheBytes(1, cache.PerPosKDim, cache.PerPosVDim, 1, cache.kvFormat())
	if s := cache.nemo; s != nil {
		if s.shared != nil {
			bytes += s.shared.Bytes()
		} else {
			bytes += int64(len(s.recurrent)+len(s.history)) * 4
		}
		for _, keys := range s.keys {
			bytes += int64(cap(keys)) * 4
		}
		bytes += kvCacheStorageBytes(s.gather)
	}
	return bytes
}

func grownKVCacheLen(current, required, limit int, config Config) int {
	if current <= 0 {
		return required
	}
	grown := current * 2
	if grown < current { // integer overflow: the required size is safer.
		grown = required
	}
	grown = max(grown, current+prefillChunkSize(config))
	target := max(required, grown)
	if limit > 0 {
		target = min(target, limit)
	}
	return target
}

// copyKVPrefix transfers complete token rows between shape-compatible caches.
// It intentionally excludes Nemotron-H's recurrent state; prefix reuse for
// that hybrid architecture stays disabled until its state can be copied too.
func copyKVPrefix(dst, src *KVCache, positions int) int {
	if dst == nil || src == nil || dst.ergoWindow != 0 || src.ergoWindow != 0 || positions <= 0 || dst.kvFormat() != src.kvFormat() ||
		dst.PerPosKDim != src.PerPosKDim || dst.PerPosVDim != src.PerPosVDim ||
		dst.layerCount() != src.layerCount() {
		return 0
	}
	positions = min(positions, min(dst.MaxLen, src.MaxLen))
	if positions <= 0 {
		return 0
	}
	if dst.kvFormat() == kvI8 {
		kLen8 := positions * q8RowBytes(dst.PerPosKDim)
		vLen8 := positions * q8RowBytes(dst.PerPosVDim)
		for layer := 0; layer < dst.layerCount(); layer++ {
			copy(dst.K8[layer][:kLen8], src.K8[layer][:kLen8])
			copy(dst.V8[layer][:vLen8], src.V8[layer][:vLen8])
		}
		return positions
	}
	kLen := positions * dst.PerPosKDim
	vLen := positions * dst.PerPosVDim
	for layer := 0; layer < dst.layerCount(); layer++ {
		if dst.F16 {
			copy(dst.K16[layer][:kLen], src.K16[layer][:kLen])
			copy(dst.V16[layer][:vLen], src.V16[layer][:vLen])
			continue
		}
		copy(dst.K[layer][:kLen], src.K[layer][:kLen])
		copy(dst.V[layer][:vLen], src.V[layer][:vLen])
	}
	return positions
}

func sharedTokenPrefix(a, b []uint32) int {
	n := min(len(a), len(b))
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func (r *Runner) clearPrefixCache() {
	r.prefixCache = prefixCacheState{}
}

func (r *Runner) prefixCacheSupported(cache *KVCache) bool {
	return r.prefixCacheSupportedWithMTP(cache, false)
}

func (r *Runner) prefixCacheSupportedWithMTP(cache *KVCache, useMTP bool) bool {
	if cache == nil || cache != r.workspaceCache || cache.ergoWindow != 0 {
		return false
	}
	if r.kind == loadedQwen35 {
		// Qwen3.8's DeltaNet cache is needed in addition to K/V rows. Bound the
		// combined retained footprint to the same budget that guards normal
		// prefix caching; a 27B Qwen3.8 state is about 150 MiB and fits with
		// the common short-context f16 or i8 K/V cache.
		if cache.Qwen35 == nil {
			return false
		}
		bytes := kvCacheStorageBytes(cache) + cache.Qwen35.bytes()
		if useMTP {
			if cache.Qwen35MTP == nil || cache.Qwen35MTP.KV == nil {
				return false
			}
			bytes += kvCacheStorageBytes(cache.Qwen35MTP.KV)
		}
		return bytes <= maxReusableKVCacheBytes
	}
	// Nemotron-H's recurrent state has no prefix snapshot yet. Reusing only
	// its attention K/V rows (or none at all for pure Mamba2) would be wrong.
	return r.kind != loadedNemoChonk && r.kind != loadedNemotronH && r.kind != loadedMamba2 && r.kind != loadedInkling
}

// prefixReuse returns the exact number of resident KV positions that match.
// GenerateChatStreamUntil may skip an identical prompt completely when the
// corresponding immutable pre-sampling logits snapshot is also resident.
func (r *Runner) prefixReuse(cache *KVCache, tokens []uint32) int {
	return r.prefixReuseWithMTP(cache, tokens, false)
}

func (r *Runner) prefixReuseWithMTP(cache *KVCache, tokens []uint32, useMTP bool) int {
	state := r.prefixCache
	if state.cache != cache || len(state.tokens) == 0 || cache == nil {
		return 0
	}
	matched := min(sharedTokenPrefix(tokens, state.tokens), cache.MaxLen)
	if matched == 0 {
		return 0
	}
	if r.kind == loadedQwen4 {
		// The CPU state is a complete prompt boundary. Reuse it only for
		// identical prompts, never for a partial match or after CPU decode.
		if matched != len(tokens) || matched != len(state.tokens) || cache.qwen4 == nil || cache.qwen4.next != matched {
			return 0
		}
	}
	if r.kind == loadedQwen35 {
		// One recurrent boundary represents the complete resident
		// token sequence, unlike ordinary K/V rows reusable at arbitrary prefixes.
		// It is therefore valid only when the complete resident prefix matches.
		// If the new prompt ends exactly there without matching prompt logits,
		// the generic one-token re-forward fallback would update DeltaNet state
		// twice, so leave it cold instead.
		if matched != len(state.tokens) || (matched == len(tokens) && state.promptTokens != len(tokens)) {
			return 0
		}
		// Preflight the independent MTP boundary before restoring the target
		// recurrence. A missing MTP snapshot is normal when the immediately
		// preceding request ran without MTP; returning cold after mutating only
		// Qwen35 would otherwise make its next prefill start from an unrelated
		// recurrent state.
		if useMTP && (cache.Qwen35MTP == nil || len(state.qwen35MTP) != len(cache.Qwen35MTP.PendingHidden)) {
			return 0
		}
		if state.qwen35 == nil || state.qwen35 != cache.Qwen35 && !cache.Qwen35.restore(state.qwen35) {
			return 0
		}
		if useMTP && !cache.Qwen35MTP.restorePending(state.qwen35MTP) {
			return 0
		}
	}
	return matched
}

// generationWorkspace reuses request scratch behind genLock. The retained
// cache also serves as a single bounded, token-verified prefix cache for the
// most recent conversation. When it grows, copy known K/V rows geometrically
// rather than re-prefilling prior turns. Retaining at most 512 MiB avoids
// turning one unusually large context into a permanent memory commitment.
func (r *Runner) generationWorkspace(cacheLen int, enableMTP ...bool) (*KVCache, *DecodeBuffer) {
	return r.generationWorkspaceWithPrefix(cacheLen, false, enableMTP...)
}

// generationChatWorkspace preserves the recorded prefix's recurrence
// until chat has decided whether to resume it. A miss must reset that state
// after invalidating the old prefix and before writing any prompt positions.
// Other workspace users retain generationWorkspace's cold-start contract.
func (r *Runner) generationChatWorkspace(cacheLen int, enableMTP bool) (*KVCache, *DecodeBuffer) {
	return r.generationWorkspaceWithPrefix(cacheLen, true, enableMTP)
}

func (r *Runner) generationWorkspaceWithPrefix(cacheLen int, preservePrefix bool, enableMTP ...bool) (*KVCache, *DecodeBuffer) {
	if r.kind == loadedInkling {
		return r.inklingWorkspace(cacheLen)
	}
	if r.kind == loadedQwen4 {
		if r.workspaceCache == nil {
			r.workspaceCache = new(KVCache)
			r.workspaceBuf = new(DecodeBuffer)
		}
		r.workspaceCache.MaxLen = cacheLen
		if !preservePrefix {
			r.clearPrefixCache()
		}
		return r.workspaceCache, r.workspaceBuf
	}
	useMTP := len(enableMTP) > 0 && enableMTP[0] && r.kind == loadedQwen35 && r.qwen35.MTP != nil
	kDim, vDim, maxHead, maxKV, maxVal := r.cacheDims()
	layers := r.kvCacheLayerCount()
	old := r.workspaceCache
	allowI8 := kvI8Eligible(kDim, vDim, maxHead, maxVal)
	desiredFormat, autoF16 := r.generationKVFormat(cacheLen, allowI8)
	extraKVBytes := func(length int, format kvFormat) int64 {
		if r.kind == loadedNemoChonk {
			return r.nemo.stateBytes(length, format)
		}
		if !useMTP {
			return 0
		}
		return kvCacheBytes(1, kDim, vDim, length, format)
	}
	shapeCompatible := old != nil && old.layerCount() == layers && old.kvFormat() == desiredFormat &&
		old.PerPosKDim == kDim && old.PerPosVDim == vDim
	window := r.config.SlidingWindow
	ergoLinear := r.arch == ergoArch && window > 0 && cacheLen-window <= window
	if ergoLinear && old != nil && old.ergoWindow != 0 {
		shapeCompatible = false
	}
	cache := old
	compatible := shapeCompatible && old.MaxLen >= cacheLen
	if !compatible {
		targetLen := cacheLen
		if shapeCompatible && !r.outOfCore {
			targetLen = grownKVCacheLen(old.MaxLen, cacheLen, r.config.MaxSeqLen, r.config)
		}
		if ergoLinear {
			targetLen = min(targetLen, 2*window)
		}
		if autoF16 {
			targetLen = min(targetLen, metalDenseMaxKVLen)
		}
		// Geometric headroom is useful only while it stays within the same
		// retention budget. Never make a one-off request allocate a larger
		// temporary cache merely because the next growth step crossed 512 MiB.
		if targetLen > cacheLen && kvCacheBytes(layers, kDim, vDim, targetLen, desiredFormat)+extraKVBytes(targetLen, desiredFormat) > maxReusableKVCacheBytes {
			targetLen = cacheLen
		}
		cache = r.allocateGenerationKV(layers, kDim, vDim, targetLen, desiredFormat)
		bytes := kvCacheStorageBytes(cache) + extraKVBytes(targetLen, cache.kvFormat())
		if bytes <= maxReusableKVCacheBytes {
			r.workspaceCache = cache
			if shapeCompatible && r.prefixCache.cache == old && r.kind != loadedNemoChonk && r.kind != loadedNemotronH && r.kind != loadedMamba2 {
				if copied := copyKVPrefix(cache, old, len(r.prefixCache.tokens)); copied == len(r.prefixCache.tokens) {
					// Qwen's recurrent state can migrate with these K/V rows.
					// Keep their combined footprint within the prefix budget.
					if r.kind != loadedQwen35 || (r.prefixCache.qwen35 != nil &&
						kvCacheStorageBytes(cache)+r.prefixCache.qwen35.bytes() <= maxReusableKVCacheBytes) {
						r.prefixCache.cache = cache
					} else {
						r.clearPrefixCache()
					}
				} else {
					r.clearPrefixCache()
				}
			} else if r.prefixCache.cache == old {
				r.clearPrefixCache()
			}
		} else if !shapeCompatible && r.prefixCache.cache == old {
			r.clearPrefixCache()
		}
	}
	// A cache growth during a non-MTP request copies only the target's K/V
	// rows. Preserve that useful target prefix, but invalidate the independent
	// MTP boundary snapshot: its one-layer K/V rows were intentionally not
	// allocated/copied for this request and restoring just PendingHidden later
	// would make an apparently warm MTP prefix incorrect.
	if !useMTP && cache != old && r.kind == loadedQwen35 && r.prefixCache.cache == cache {
		r.prefixCache.qwen35MTP = nil
	}
	if r.kind == loadedNemoChonk {
		if cache != old && cache == r.workspaceCache && old != nil {
			if shapeCompatible {
				cache.nemo = old.nemo
			} else {
				// The sparse attention scratch also depends on the K/V format.
				releaseNemoState(old)
			}
		}
		if cache.nemo == nil {
			cache.nemo = r.nemo.newState()
		} else {
			cache.nemo.reset()
		}
	}
	if r.kind == loadedNemotronH || r.kind == loadedMamba2 {
		if !cache.Nemotron.compatible(r.config) {
			cache.Nemotron = newNemotronHCache(r.config)
		}
		// Unlike attention K/V, recurrent state is read before a position can
		// overwrite it, so a reused workspace must start every request at zero.
		cache.Nemotron.reset()
	}
	if r.kind == loadedQwen35 {
		recurrentLayers := qwen35RecurrentLayerCount(r.qwen35)
		// Replacing the retained attention workspace also transfers ownership
		// of its live recurrence. Keep the original allocation for both prefix
		// appends and cold conversation switches; chat resets only on a miss.
		// A one-off cache outside the retention budget remains independent of
		// the smaller retained workspace and its still-usable prefix.
		if cache != old && cache == r.workspaceCache && old != nil && old.Qwen35.compatible(r.config, recurrentLayers) {
			cache.Qwen35 = old.Qwen35
		}
		if !cache.Qwen35.compatible(r.config, recurrentLayers) {
			cache.Qwen35 = newQwen35Cache(r.config, recurrentLayers)
		}
		if !preservePrefix {
			// Direct scratch users intentionally start cold. If the old prefix
			// borrowed this live state, retire its metadata before zeroing it.
			if r.prefixCache.cache == cache && r.prefixCache.qwen35 == cache.Qwen35 {
				r.clearPrefixCache()
			}
			cache.Qwen35.reset()
		}
		if useMTP {
			oldMTP := (*Qwen35MTPState)(nil)
			if old != nil {
				oldMTP = old.Qwen35MTP
			}
			if !cache.Qwen35MTP.compatible(r.config, cache.MaxLen, cache.kvFormat()) {
				cache.Qwen35MTP = newQwen35MTPState(r.config, cache.MaxLen, cache.kvFormat())
				// A geometrically grown target cache can retain a matching MTP
				// prefix too. The base prefix remains useful even if this copy
				// cannot happen, so leave its metadata intact; the MTP-specific
				// restore will simply cold-prefill on the next request.
				if oldMTP != nil && r.prefixCache.cache == cache && len(r.prefixCache.tokens) > 0 {
					if copyQwen35MTPPrefix(cache.Qwen35MTP, oldMTP, len(r.prefixCache.tokens)) != len(r.prefixCache.tokens) {
						r.prefixCache.qwen35MTP = nil
					}
				}
			}
			cache.Qwen35MTP.reset()
		}
	}
	if r.workspaceBuf == nil {
		r.workspaceBuf = NewDecodeBuffer(r.config, maxHead, maxKV, maxVal)
	}
	r.workspaceBuf.metalMapping = r.metalMapping
	r.workspaceBuf.metalShardMappings = r.metalShardMappings
	return cache, r.workspaceBuf
}

func (r *Runner) allocateGenerationKV(layers, kDim, vDim, length int, format kvFormat) *KVCache {
	window := r.config.SlidingWindow
	if r.arch != ergoArch || window <= 0 || window >= length-window {
		return newKVCacheWithRows(layers, kDim, vDim, length, format, nil, r.outOfCore)
	}
	cache := newKVCacheWithRows(layers, kDim, vDim, length, format, func(layer int) int {
		if r.config.layerUsesSWA(layer) {
			return 2 * window
		}
		return length
	}, r.outOfCore)
	cache.ergoWindow, cache.ergoLocal = window, r.config.SWAPattern
	return cache
}
