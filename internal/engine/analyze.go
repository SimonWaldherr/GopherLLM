package engine

// GGUF analysis: a structural report over a parsed file (no weights needed),
// vocabulary search, and embedding-space token neighborhoods (weights
// needed). Exposed on the CLI as --analyze, --find-token, and
// --token-neighbors.

import (
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
)

// DTypeStat summarizes one tensor dtype's share of a model.
type DTypeStat struct {
	Type     GGMLType
	TypeName string
	Tensors  int
	Bytes    int64
	Params   int64
}

// TensorStat identifies one tensor and its size for the largest-tensors list.
type TensorStat struct {
	Name     string
	Type     GGMLType
	TypeName string
	Params   int64
	Bytes    int64
}

// Analysis is a structural report over a GGUF header: identity, geometry,
// quantization mix, tokenizer properties, and derived estimates. Everything
// here comes from the header and metadata — no tensor data is read — so
// analyzing a multi-gigabyte file is instant.
type Analysis struct {
	Architecture string
	// LoadsAs is the canonical architecture ResolveArchitecture maps this
	// file to. It differs from Architecture when the declared label is an
	// alias spelling or when the label was missing/unknown and had to be
	// detected from the hyperparameter namespace. Supported refers to LoadsAs.
	LoadsAs   string
	Name      string
	Version   uint32
	Supported bool

	Params        int64 // original projection weights plus ordinary tensor elements
	FileBytes     int64 // sum of tensor bytes (excludes the small header)
	BitsPerWeight float64
	// LittleBitOriginalParams describes the matrices represented by factors.
	// LittleBitBytes counts their stored tensor payload, including scales and bias.
	LittleBitVersion        uint32 `json:",omitempty"`
	LittleBitVariant        uint32 `json:",omitempty"`
	LittleBitOriginalParams uint64 `json:",omitempty"`
	LittleBitBytes          int64  `json:",omitempty"`

	Layers        int
	Dim           int
	HiddenDim     int
	Heads         int
	KVHeads       int
	HeadDim       int
	VocabSize     int
	ContextLength int
	SlidingWindow int
	SWALayers     int // layers using the sliding window (0 = none, -1 = all)

	RopeTheta       float32
	RopeScalingType string

	TokenizerModel string
	TokenizerPre   string
	ChatTemplate   bool
	TemplateKind   string
	BOSID, EOSID   uint32

	DTypes         []DTypeStat  // sorted by byte share, descending
	LargestTensors []TensorStat // top 5 by bytes

	// KVCacheBytesAtFullContext / At4K estimate the f32 KV cache footprint.
	KVCacheBytesAtFullContext int64
	KVCacheBytesAt4K          int64
	// KVCacheLayers is the number of physical K/V rows reserved by the
	// runtime. It can be smaller than Layers for hybrid Qwen 3.5/3.6/3.8 models,
	// whose DeltaNet blocks have recurrent state instead of a K/V cache.
	KVCacheLayers int
	// The same cache capacity in the optional storage formats. F16 is always
	// exactly half of f32; I8 is reported only when the model's K/V geometry is
	// Q8_0-block aligned and therefore usable by the runtime.
	KVCacheBytesAtFullContextF16 int64
	KVCacheBytesAt4KF16          int64
	KVCacheBytesAtFullContextI8  int64
	KVCacheBytesAt4KI8           int64
}

// AnalyzeGGUF builds an Analysis from a parsed GGUF. tok may be nil (tokenizer
// metadata is then reported from raw metadata only, without template
// detection).
func AnalyzeGGUF(g *GGUFFile, tok *Tokenizer) *Analysis {
	cfg := ggufAnalysisConfig(g)
	arch, _ := g.GetString("general.architecture")
	resolved := cfg.Arch
	if arch == "" {
		arch = resolved
	}
	name, _ := g.GetString("general.name")

	a := &Analysis{
		Architecture:    arch,
		LoadsAs:         resolved,
		Name:            name,
		Version:         g.Version,
		Supported:       ArchitectureSupported(resolved),
		Layers:          cfg.NLayers,
		Dim:             cfg.Dim,
		HiddenDim:       cfg.HiddenDim,
		Heads:           cfg.NHeads,
		KVHeads:         cfg.NKVHeads,
		HeadDim:         cfg.HeadDim,
		VocabSize:       cfg.VocabSize,
		ContextLength:   cfg.MaxSeqLen,
		SlidingWindow:   cfg.SlidingWindow,
		RopeTheta:       cfg.RopeTheta,
		RopeScalingType: cfg.RopeScalingType,
	}
	if cfg.SlidingWindow > 0 {
		if cfg.SWAPattern == nil {
			a.SWALayers = -1
		} else {
			for _, swa := range cfg.SWAPattern {
				if swa {
					a.SWALayers++
				}
			}
		}
	}

	byType := map[GGMLType]*DTypeStat{}
	if hasLittleBitGGUF(g) {
		a.LittleBitVersion, _ = g.Metadata[littleBitNamespace+"version"].Value.(uint32)
		a.LittleBitVariant, _ = g.Metadata[littleBitNamespace+"variant"].Value.(uint32)
		a.LittleBitOriginalParams, _ = g.Metadata[littleBitNamespace+"original_parameters"].Value.(uint64)
		a.Supported = littleBitArchitectureSupported(resolved) && a.LittleBitVersion == 1 &&
			(a.LittleBitVariant == 1 || a.LittleBitVariant == 2)
	}
	// As in CheckGGUFLayout, retain known sizes on malformed inputs.
	// A partial payload cannot supply a meaningful bits-per-weight ratio.
	complete := true
	add := func(total *int64, n int64) {
		if n > math.MaxInt64-*total {
			complete = false
			return
		}
		*total += n
	}
	for _, t := range g.Tensors {
		numel, bytes, ok := ggufTensorSize(t)
		complete = complete && ok
		st := byType[t.DType]
		if st == nil {
			st = &DTypeStat{Type: t.DType, TypeName: t.DType.String()}
			byType[t.DType] = st
		}
		st.Tensors++
		add(&st.Params, numel)
		add(&st.Bytes, bytes)
		if strings.Contains(t.Name, littleBitTensorMarker) {
			add(&a.LittleBitBytes, bytes)
		} else {
			add(&a.Params, numel)
		}
		add(&a.FileBytes, bytes)
		a.recordLargest(TensorStat{Name: t.Name, Type: t.DType, TypeName: st.TypeName, Params: numel, Bytes: bytes})
	}
	if a.LittleBitOriginalParams <= math.MaxInt64 {
		add(&a.Params, int64(a.LittleBitOriginalParams))
	} else {
		complete = false
	}
	for _, st := range byType {
		a.DTypes = append(a.DTypes, *st)
	}
	sort.Slice(a.DTypes, func(i, j int) bool {
		x, y := a.DTypes[i], a.DTypes[j]
		return x.Bytes > y.Bytes || x.Bytes == y.Bytes && x.Type < y.Type
	})
	if complete && a.Params > 0 {
		a.BitsPerWeight = float64(a.FileBytes) * 8 / float64(a.Params)
	}

	// Preserve the header report even when the file lacks cache geometry.
	// An explicit EstimateGGUFKV request returns the diagnostic in that case.
	cache := ggufKVGeometryFor(g, cfg)
	full, _ := cache.estimate(cfg.MaxSeqLen)
	short, _ := cache.estimate(min(4096, cfg.MaxSeqLen))
	a.KVCacheLayers = cache.layers
	a.KVCacheBytesAtFullContext, a.KVCacheBytesAt4K = full.F32Bytes, short.F32Bytes
	a.KVCacheBytesAtFullContextF16, a.KVCacheBytesAt4KF16 = full.F16Bytes, short.F16Bytes
	a.KVCacheBytesAtFullContextI8, a.KVCacheBytesAt4KI8 = full.I8Bytes, short.I8Bytes

	if v, ok := g.Metadata["tokenizer.ggml.model"]; ok {
		a.TokenizerModel, _ = v.AsString()
	}
	if v, ok := g.Metadata["tokenizer.ggml.pre"]; ok {
		a.TokenizerPre, _ = v.AsString()
	}
	_, a.ChatTemplate = g.Metadata["tokenizer.chat_template"]
	if tok != nil {
		a.BOSID, a.EOSID = tok.BOSID, tok.EOSID
		a.TemplateKind = (&Runner{gguf: g, tok: tok, arch: cfg.Arch}).chatTemplateKind()
	}
	return a
}

// Keep only the five winners. Sorting and then truncating a full inventory
// would retain all its tensor names for the lifetime of the report.
func (a *Analysis) recordLargest(t TensorStat) {
	const limit = 5
	i := len(a.LargestTensors)
	for i > 0 {
		prev := a.LargestTensors[i-1]
		if prev.Bytes > t.Bytes || prev.Bytes == t.Bytes && prev.Name <= t.Name {
			break
		}
		i--
	}
	if i == limit {
		return
	}
	if len(a.LargestTensors) < limit {
		a.LargestTensors = append(a.LargestTensors, TensorStat{})
	}
	copy(a.LargestTensors[i+1:], a.LargestTensors[i:])
	a.LargestTensors[i] = t
}

func analysisSize(b int64) string {
	if b < 1024 {
		return fmt.Sprintf("%d B", b)
	}
	size := float64(b)
	for _, unit := range []string{"KiB", "MiB", "GiB", "TiB", "PiB", "EiB"} {
		size /= 1024
		if size < 1024 {
			return fmt.Sprintf("%.2f %s", size, unit)
		}
	}
	return fmt.Sprintf("%d B", b)
}

// WriteText renders the analysis as a human-readable report.
func (a *Analysis) WriteText(w io.Writer) {
	if a.LoadsAs != "" && a.LoadsAs != a.Architecture {
		fmt.Fprintf(w, "architecture:   %s (loads as %s, supported: %v)\n", a.Architecture, a.LoadsAs, a.Supported)
	} else {
		fmt.Fprintf(w, "architecture:   %s (supported: %v)\n", a.Architecture, a.Supported)
	}
	if a.Name != "" {
		fmt.Fprintf(w, "name:           %s\n", a.Name)
	}
	fmt.Fprintf(w, "gguf version:   %d\n", a.Version)
	fmt.Fprintf(w, "parameters:     %d (%s tensor data, %.2f bits/weight)\n", a.Params, analysisSize(a.FileBytes), a.BitsPerWeight)
	if a.LittleBitVersion > 0 && a.LittleBitOriginalParams > 0 {
		fmt.Fprintf(w, "LittleBit:      variant %d, schema %d, %d original projection weights, %d payload bytes, %.6f stored bits/weight\n",
			a.LittleBitVariant, a.LittleBitVersion, a.LittleBitOriginalParams, a.LittleBitBytes,
			8*float64(a.LittleBitBytes)/float64(a.LittleBitOriginalParams))
	}
	fmt.Fprintf(w, "geometry:       %d layers, dim %d, hidden %d, heads %d/%d (head_dim %d)\n", a.Layers, a.Dim, a.HiddenDim, a.Heads, a.KVHeads, a.HeadDim)
	fmt.Fprintf(w, "vocab/context:  %d tokens, %d context\n", a.VocabSize, a.ContextLength)
	if a.SlidingWindow > 0 {
		layers := "all"
		if a.SWALayers >= 0 {
			layers = fmt.Sprintf("%d/%d", a.SWALayers, a.Layers)
		}
		fmt.Fprintf(w, "sliding window: %d tokens on %s layers\n", a.SlidingWindow, layers)
	}
	fmt.Fprintf(w, "rope:           theta %.0f", a.RopeTheta)
	if a.RopeScalingType != "" {
		fmt.Fprintf(w, ", scaling %s", a.RopeScalingType)
	}
	fmt.Fprintln(w)
	fmt.Fprintf(w, "tokenizer:      %s", a.TokenizerModel)
	if a.TokenizerPre != "" {
		fmt.Fprintf(w, " (pre: %s)", a.TokenizerPre)
	}
	fmt.Fprintf(w, ", BOS %d, EOS %d\n", a.BOSID, a.EOSID)
	kind := a.TemplateKind
	if kind == "" {
		kind = "plain fallback"
	}
	fmt.Fprintf(w, "chat template:  embedded=%v, detected=%s\n", a.ChatTemplate, kind)
	fmt.Fprintf(w, "kv cache (%d layers): f32 %s at full context, %s at %d tokens, f16 %s, %s\n", a.KVCacheLayers, analysisSize(a.KVCacheBytesAtFullContext), analysisSize(a.KVCacheBytesAt4K), min(a.ContextLength, 4096), analysisSize(a.KVCacheBytesAtFullContextF16), analysisSize(a.KVCacheBytesAt4KF16))
	if a.KVCacheBytesAtFullContextI8 > 0 {
		fmt.Fprintf(w, "kv cache (i8):  %s at full context, %s at %d tokens\n", analysisSize(a.KVCacheBytesAtFullContextI8), analysisSize(a.KVCacheBytesAt4KI8), min(a.ContextLength, 4096))
	}
	fmt.Fprintln(w, "tensor types:")
	for _, st := range a.DTypes {
		share := float64(0)
		if a.FileBytes > 0 {
			share = 100 * float64(st.Bytes) / float64(a.FileBytes)
		}
		fmt.Fprintf(w, "  %-8s %4d tensors  %11s  %5.1f%%\n", st.Type, st.Tensors, analysisSize(st.Bytes), share)
	}
	fmt.Fprintln(w, "largest tensors:")
	for _, t := range a.LargestTensors {
		fmt.Fprintf(w, "  %-40s %-8s %11s\n", t.Name, t.Type, analysisSize(t.Bytes))
	}
}

// qwen35KVCacheLayerCount returns the physical cache depth for the hybrid
// Qwen 3.5/3.6/3.8 graph without loading weights. DeltaNet blocks also carry an
// attn_qkv tensor, so the separate attn_q projection is the reliable marker
// for a full-attention block.
func qwen35KVCacheLayerCount(g *GGUFFile, layers int) int {
	// Walk the available descriptors once. A corrupt or incomplete header
	// may declare many more layers than there are tensor names.
	seen := make(map[int]struct{})
	for _, t := range g.Tensors {
		if !strings.HasSuffix(t.Name, ".attn_q.weight") {
			continue
		}
		i := ggufBlock(t.Name)
		if i >= 0 && i < layers && t.Name == fmt.Sprintf("blk.%d.attn_q.weight", i) {
			seen[i] = struct{}{}
		}
	}
	return len(seen)
}

// TokenMatch is one vocabulary entry, with Score meaning depending on the
// producing call: SearchTokens leaves it 0; NearestTokens sets cosine
// similarity.
type TokenMatch struct {
	ID    uint32
	Text  string
	Score float32
}

// SearchTokens finds vocabulary entries whose decoded text contains query
// (case-insensitive), exact matches first, capped at limit (<=0 means 100).
// Both the raw vocab form (with byte/▁ markers) and the human-decoded form
// are searched, so "hello", " hello", and "▁hello"-style pieces all match.
func SearchTokens(tok *Tokenizer, query string, limit int) []TokenMatch {
	if limit <= 0 {
		limit = 100
	}
	needle := strings.ToLower(query)
	var exact, partial []TokenMatch
	for id := range tok.Vocab {
		decoded := tok.DecodeToken(uint32(id))
		raw := tok.Vocab[id]
		dl, rl := strings.ToLower(decoded), strings.ToLower(raw)
		switch {
		case dl == needle || rl == needle || strings.TrimSpace(dl) == needle:
			exact = append(exact, TokenMatch{ID: uint32(id), Text: decoded})
		case strings.Contains(dl, needle) || strings.Contains(rl, needle):
			partial = append(partial, TokenMatch{ID: uint32(id), Text: decoded})
		}
	}
	out := append(exact, partial...)
	if len(out) > limit {
		out = out[:limit]
	}
	return out
}

// tokenEmbedding returns the model's token-embedding weight.
func (r *Runner) tokenEmbedding() Weight {
	switch r.kind {
	case loadedGptOss:
		return r.gptOss.Standard.TokenEmbd
	case loadedGemma4:
		return r.gemma4.TokenEmbd
	case loadedNemotronH:
		return r.nemotronH.TokenEmbd
	case loadedMamba2:
		return r.mamba2.TokenEmbd
	case loadedBERT:
		return r.bert.TokenEmbd
	case loadedQwen35:
		return r.qwen35.TokenEmbd
	case loadedQwen4:
		return r.qwen4.embedding
	case loadedInkling:
		return r.inkling.TokenEmbd
	default:
		return r.standard.TokenEmbd
	}
}

// NearestTokens returns the k vocabulary tokens whose embedding vectors are
// most cosine-similar to token id's embedding (excluding id itself) — the
// "which tokens does the model treat as related?" view. It dequantizes and
// scans the full embedding table (parallelized), so expect O(vocab*dim) work:
// fractions of a second for 32K vocabularies, a few seconds at 262K.
func (r *Runner) NearestTokens(id uint32, k int) ([]TokenMatch, error) {
	if err := r.acquireModelLease(); err != nil {
		return nil, err
	}
	defer r.releaseModelLease()
	if k <= 0 {
		k = 10
	}
	dim := r.config.Dim
	vocab := r.config.VocabSize
	if int(id) >= vocab {
		return nil, fmt.Errorf("token id %d out of range (vocab %d)", id, vocab)
	}
	embd := r.tokenEmbedding()
	ref := make([]float32, dim)
	refBuf := ref
	embd.RowInto(int(id), dim, &refBuf)
	refNorm := DotF32(ref, ref)
	if refNorm <= 0 {
		return nil, fmt.Errorf("token %d has a zero embedding", id)
	}

	scores := make([]float32, vocab)
	parallelChunks(vocab, func(start, end int) {
		row := make([]float32, dim)
		for t := start; t < end; t++ {
			buf := row
			embd.RowInto(t, dim, &buf)
			denom := DotF32(buf, buf) * refNorm
			if denom <= 0 {
				scores[t] = -1
				continue
			}
			scores[t] = DotF32(ref, buf) / float32(math.Sqrt(float64(denom)))
		}
	})

	type cand struct {
		id    int
		score float32
	}
	cands := make([]cand, 0, vocab-1)
	for t := 0; t < vocab; t++ {
		if uint32(t) == id {
			continue
		}
		cands = append(cands, cand{t, scores[t]})
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].score > cands[j].score })
	if len(cands) > k {
		cands = cands[:k]
	}
	out := make([]TokenMatch, len(cands))
	for i, c := range cands {
		out[i] = TokenMatch{ID: uint32(c.id), Text: r.tok.DecodeToken(uint32(c.id)), Score: c.score}
	}
	return out, nil
}

// NearestTokens on the Model API. token may be a numeric id or a literal
// token text (resolved via exact vocabulary search).
func (m *Model) NearestTokens(token string, k int) ([]TokenMatch, error) {
	id, err := m.resolveTokenID(token)
	if err != nil {
		return nil, err
	}
	return m.r.NearestTokens(id, k)
}

func (m *Model) resolveTokenID(token string) (uint32, error) {
	var id uint32
	if _, err := fmt.Sscanf(token, "%d", &id); err == nil && fmt.Sprint(id) == strings.TrimSpace(token) {
		return id, nil
	}
	if id, ok := m.r.tok.SpecialID(token); ok {
		return id, nil
	}
	matches := SearchTokens(m.r.tok, token, 1)
	if len(matches) == 0 {
		return 0, fmt.Errorf("no token matches %q", token)
	}
	return matches[0].ID, nil
}
