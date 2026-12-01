package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
	"github.com/SimonWaldherr/GopherLLM/internal/tokenizer"
)

type clipstralTowerConfig struct {
	dim, heads, headDim, hidden, layers int
	eps                                 float32
	theta                               float64
}

func (c clipstralTowerConfig) valid() bool {
	return c.dim > 0 && c.dim <= 4096 && c.heads > 0 && c.heads <= 64 &&
		c.headDim > 0 && c.headDim <= 256 && c.headDim%2 == 0 && c.heads*c.headDim == c.dim &&
		c.hidden > 0 && c.hidden <= 16384 && c.layers > 0 && c.layers <= 64 &&
		c.eps > 0 && finite32(c.eps) && c.theta > 1
}

type clipstralConfig struct {
	ModelType      string  `json:"model_type"`
	Vocab          int     `json:"text_vocab_size"`
	EOS            uint32  `json:"eos_token_id"`
	Projection     int     `json:"projection_dim"`
	TextDim        int     `json:"text_dim"`
	TextHeads      int     `json:"text_num_attention_heads"`
	TextHeadDim    int     `json:"text_head_dim"`
	TextHidden     int     `json:"text_intermediate_size"`
	TextLayers     int     `json:"text_num_hidden_layers"`
	TextEps        float32 `json:"text_norm_eps"`
	TextTheta      float64 `json:"text_rope_theta"`
	VisionDim      int     `json:"vision_dim"`
	VisionHeads    int     `json:"vision_num_attention_heads"`
	VisionHeadDim  int     `json:"vision_head_dim"`
	VisionHidden   int     `json:"vision_intermediate_size"`
	VisionLayers   int     `json:"vision_num_hidden_layers"`
	VisionEps      float32 `json:"vision_norm_eps"`
	VisionTheta    float64 `json:"vision_rope_theta"`
	Channels       int     `json:"num_channels"`
	Patch          int     `json:"patch_size"`
	Merge          int     `json:"spatial_merge_size"`
	LNPre          bool    `json:"ln_pre"`
	TemporalHeads  int     `json:"temporal_num_attention_heads"`
	TemporalLayers int     `json:"temporal_num_hidden_layers"`
	TemporalRatio  int     `json:"temporal_mlp_ratio"`
	TemporalTheta  float64 `json:"temporal_rope_theta"`
}

type clipstralBlock struct {
	norm, ffnNorm              []float32
	q, k, v, o, gate, up, down Weight
}

type clipstralTower struct {
	config clipstralTowerConfig
	blocks []clipstralBlock
	metal  clipstralMetalGraph
}

// ClipstralModel maps a Mistral Multimodal Embed checkpoint for local embeddings.
type ClipstralModel struct {
	mu                            sync.RWMutex
	mapped                        *mmapfile.File
	tokenizer                     *tokenizer.ClipstralTokenizer
	text                          clipstralTower
	textEmbedding, textProjection Weight
	textNorm                      []float32
	scratch                       sync.Pool
	vision                        clipstralVision
	temporal                      clipstralTemporal
}

type clipstralWeights struct {
	file    *safetensors.SafetensorsFile
	gguf    *GGUFFile
	raw     []byte
	tensors map[string]TensorInfo
	err     error
}

func (l *clipstralWeights) tensor(name string, shape ...int) ([]byte, GGMLType) {
	if l.err != nil {
		return nil, 0
	}
	if l.gguf != nil {
		info, ok := l.tensors[name]
		if !ok || !slices.Equal(info.Dims, clipstralGGUFDims(shape)) {
			l.err = fmt.Errorf("clipstral: tensor %s has wrong dimensions for shape %v", name, shape)
			return nil, 0
		}
		size, err := compressionTensorSize(info)
		if err != nil || !compressionRangeValid(l.raw, l.gguf.DataOffset, info.Offset, size) {
			l.err = fmt.Errorf("clipstral: invalid storage for tensor %s", name)
			return nil, 0
		}
		start := l.gguf.DataOffset + int(info.Offset)
		return l.raw[start : start+size : start+size], info.DType
	}
	info, ok := l.file.Tensors[name]
	if !ok || !slices.Equal(info.Shape, shape) {
		l.err = fmt.Errorf("clipstral: tensor %s has shape %v, want %v", name, info.Shape, shape)
		return nil, 0
	}
	data, err := l.file.Bytes(name)
	if err != nil {
		l.err = err
		return nil, 0
	}
	typ, ok := clipstralGGMLType(info.DType)
	if !ok {
		l.err = fmt.Errorf("clipstral: unsupported dtype for %s", name)
		return nil, 0
	}
	return data, typ
}

func (l *clipstralWeights) matrix(name string, shape ...int) Weight {
	raw, kind := l.tensor(name, shape...)
	if raw == nil {
		return Weight{}
	}
	switch kind {
	case GGMLTypeF32, GGMLTypeF16, GGMLTypeBF16, GGMLTypeQ8_0:
	default:
		l.err = fmt.Errorf("clipstral: unsupported matrix dtype for %s", name)
		return Weight{}
	}
	cols := 1
	for _, d := range shape[1:] {
		cols *= d
	}
	return Weight{Raw: raw, Rows: shape[0], Cols: cols, Type: kind}
}

func (l *clipstralWeights) vector(name string, n int) []float32 {
	raw, typ := l.tensor(name, n)
	if raw == nil {
		return nil
	}
	switch typ {
	case GGMLTypeF32, GGMLTypeF16, GGMLTypeBF16:
		v, _ := tensorToF32(typ, raw, n)
		return v
	default:
		l.err = fmt.Errorf("clipstral: unsupported vector dtype for %s", name)
		return nil
	}
}

func (l *clipstralWeights) tower(prefix string, c clipstralTowerConfig) clipstralTower {
	t := clipstralTower{config: c, blocks: make([]clipstralBlock, c.layers)}
	for i := range t.blocks {
		base := fmt.Sprintf("%s.layers.%d.", prefix, i)
		t.blocks[i] = clipstralBlock{
			norm:    l.vector(base+"input_layernorm.weight", c.dim),
			ffnNorm: l.vector(base+"post_attention_layernorm.weight", c.dim),
			q:       l.matrix(base+"self_attn.q_proj.weight", c.dim, c.dim),
			k:       l.matrix(base+"self_attn.k_proj.weight", c.dim, c.dim),
			v:       l.matrix(base+"self_attn.v_proj.weight", c.dim, c.dim),
			o:       l.matrix(base+"self_attn.o_proj.weight", c.dim, c.dim),
			gate:    l.matrix(base+"mlp.gate_proj.weight", c.hidden, c.dim),
			up:      l.matrix(base+"mlp.up_proj.weight", c.hidden, c.dim),
			down:    l.matrix(base+"mlp.down_proj.weight", c.dim, c.hidden),
		}
	}
	return t
}

// ClipstralOptions selects execution options for a model.
type ClipstralOptions struct {
	// INT8Activations dynamically quantizes activations for compatible Q8_0
	// projections. The zero value keeps activations in FP32.
	INT8Activations bool
	// Metal uses a device-resident encoder on unified-memory Apple GPUs.
	// Metal matrix projections use FP32 activations.
	Metal bool
}

// OpenClipstral maps an official checkpoint directory or a standalone GGUF
// created by ConvertClipstralQ8. Call Close to release the mapping.
func OpenClipstral(ctx context.Context, path string, options ...ClipstralOptions) (*ClipstralModel, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var opt ClipstralOptions
	if len(options) > 1 {
		return nil, fmt.Errorf("clipstral: expected at most one options value")
	}
	if len(options) == 1 {
		opt = options[0]
	}
	if opt.Metal && opt.INT8Activations {
		return nil, fmt.Errorf("clipstral: Metal and CPU INT8 activations are mutually exclusive")
	}
	data, tokJSON, file, l, err := openClipstralSource(path)
	if err != nil {
		return nil, err
	}
	m, err := loadClipstral(ctx, data, tokJSON, file, l, opt)
	if err != nil {
		_ = file.Close()
	}
	return m, err
}

func loadClipstral(ctx context.Context, data, tokJSON []byte, file *mmapfile.File, l clipstralWeights, opt ClipstralOptions) (*ClipstralModel, error) {
	var config clipstralConfig
	if err := json.Unmarshal(data, &config); err != nil {
		return nil, fmt.Errorf("clipstral config: %w", err)
	}
	c := clipstralTowerConfig{config.TextDim, config.TextHeads, config.TextHeadDim, config.TextHidden,
		config.TextLayers, config.TextEps, config.TextTheta}
	if config.ModelType != "mistral_contrastive" || config.EOS != 2 || config.Vocab < 256 ||
		config.Vocab > 1<<20 || config.Projection < 1 || config.Projection > 4096 || !c.valid() {
		return nil, fmt.Errorf("clipstral: invalid text configuration")
	}
	v := clipstralTowerConfig{config.VisionDim, config.VisionHeads, config.VisionHeadDim, config.VisionHidden,
		config.VisionLayers, config.VisionEps, config.VisionTheta}
	if !v.valid() || v.headDim%4 != 0 || config.Channels != 3 || config.Patch < 1 || config.Patch > 32 ||
		config.Merge < 1 || config.Merge > 4 {
		return nil, fmt.Errorf("clipstral: invalid vision configuration")
	}
	var temporal clipstralTowerConfig
	if config.TemporalLayers != 0 {
		if config.TemporalHeads < 1 || config.TemporalRatio < 1 || config.TemporalRatio > 16 {
			return nil, fmt.Errorf("clipstral: invalid temporal configuration")
		}
		temporal = clipstralTowerConfig{v.dim, config.TemporalHeads, v.dim / config.TemporalHeads,
			v.dim * config.TemporalRatio, config.TemporalLayers, 1e-5, config.TemporalTheta}
		if !temporal.valid() || temporal.headDim < 6 {
			return nil, fmt.Errorf("clipstral: invalid temporal configuration")
		}
	}
	tok, err := tokenizer.NewClipstralTokenizer(tokJSON, config.Vocab)
	if err != nil {
		return nil, err
	}
	m := &ClipstralModel{mapped: file, tokenizer: tok,
		text:           l.tower("text_model", c),
		textEmbedding:  l.matrix("text_model.embed_tokens.weight", config.Vocab, c.dim),
		textProjection: l.matrix("text_model.text_projection.weight", config.Projection, c.dim),
		textNorm:       l.vector("text_model.norm.weight", c.dim),
	}
	m.vision = l.visionTower(config, v)
	if temporal.layers > 0 {
		m.temporal = l.temporalTower(temporal)
	}
	if l.err != nil {
		return nil, l.err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if opt.Metal {
		if err := m.prepareMetal(); err != nil {
			m.text.metal.close()
			m.vision.tower.metal.close()
			m.temporal.metal.close()
			return nil, err
		}
	}
	m.scratch.New = func() any { return &clipstralScratch{int8Activations: opt.INT8Activations} }
	return m, nil
}

// Close waits for current uses of the checkpoint and releases its mapping.
func (m *ClipstralModel) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.mapped == nil {
		return nil
	}
	m.text.metal.close()
	m.vision.tower.metal.close()
	m.temporal.metal.close()
	err := m.mapped.Close()
	m.mapped = nil
	return err
}

const clipstralMaxTokens = 8192

// EmbedText returns the normalized projection of the first EOS token.
func (m *ClipstralModel) EmbedText(ctx context.Context, text string) ([]float32, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.mapped == nil {
		return nil, fmt.Errorf("clipstral: model is closed")
	}
	s := m.scratch.Get().(*clipstralScratch)
	defer m.scratch.Put(s)
	result, err := m.embedText(ctx, s, text)
	return result.Embedding, err
}

// EmbedBatch runs shared matrix projections across independent causal text
// sequences. It preserves input order and implements rag.Embedder.
func (m *ClipstralModel) EmbedBatch(ctx context.Context, texts []string) ([]EmbeddingResult, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.mapped == nil {
		return nil, fmt.Errorf("clipstral: model is closed")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s := m.scratch.Get().(*clipstralScratch)
	defer m.scratch.Put(s)
	results := make([]EmbeddingResult, len(texts))
	// Keep the projection scratch bounded even for corpus ingestion.
	const targetRows = 128
	s.textIDs = s.textIDs[:0]
	s.textEnds = s.textEnds[:0]
	first, maxLength := 0, 0
	flush := func() error {
		if len(s.textEnds) == 0 {
			return nil
		}
		err := m.embedPackedText(ctx, s, maxLength, results[first:first+len(s.textEnds)])
		s.textIDs = s.textIDs[:0]
		s.textEnds = s.textEnds[:0]
		maxLength = 0
		return err
	}
	for i, text := range texts {
		ids, count, err := m.textTokens(ctx, text)
		if err != nil {
			return nil, fmt.Errorf("clipstral: text %d: %w", i, err)
		}
		if len(s.textIDs)+len(ids) > targetRows {
			if err := flush(); err != nil {
				return nil, err
			}
			first = i
		}
		results[i].TokenCount = count
		s.textIDs = append(s.textIDs, ids...)
		s.textEnds = append(s.textEnds, uint32(len(s.textIDs)))
		maxLength = max(maxLength, len(ids))
	}
	if err := flush(); err != nil {
		return nil, err
	}
	return results, nil
}

func (m *ClipstralModel) embedPackedText(ctx context.Context, s *clipstralScratch, maxLength int, results []EmbeddingResult) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(results) == 1 {
		e, err := m.embedTextIDs(ctx, s, s.textIDs)
		results[0].Embedding = e
		return err
	}
	c := m.text.config
	x := m.clipstralTextRows(s, s.textIDs)
	rope := s.prepareRoPE(maxLength, c.headDim, c.theta, 0)

	handled, err := m.text.metal.forwardPacked(ctx, c, x, rope, s.textEnds)
	if err != nil {
		return err
	}
	if !handled {
		ensureLenNoClear(&s.sequenceStarts, len(x.rows))
		first := uint32(0)
		for _, end := range s.textEnds {
			for i := first; i < end; i++ {
				s.sequenceStarts[i] = first
			}
			first = end
		}
		rope.starts = s.sequenceStarts
		if err := m.text.forwardCPU(ctx, s, x, rope, true, s.textEnds); err != nil {
			return err
		}
	}
	pool := s.pool.resize(len(results), c.dim)
	for i, end := range s.textEnds {
		rmsNormInto(x.rows[end-1], m.textNorm, c.eps, &pool.rows[i])
	}
	var out clipstralBatch
	s.linear(m.textProjection, pool, out.resize(len(results), m.textProjection.Rows))
	for i, row := range out.rows {
		if err := normalizeClipstralProjection(row); err != nil {
			return err
		}
		results[i].Embedding = row
	}
	return ctx.Err()
}

func (m *ClipstralModel) embedText(ctx context.Context, s *clipstralScratch, text string) (EmbeddingResult, error) {
	ids, tokenCount, err := m.textTokens(ctx, text)
	if err != nil {
		return EmbeddingResult{}, err
	}
	e, err := m.embedTextIDs(ctx, s, ids)
	return EmbeddingResult{Embedding: e, TokenCount: tokenCount}, err
}

func (m *ClipstralModel) embedTextIDs(ctx context.Context, s *clipstralScratch, ids []uint32) ([]float32, error) {
	c := m.text.config
	x := m.clipstralTextRows(s, ids)
	rope := s.prepareRoPE(len(ids), c.headDim, c.theta, 0)
	if err := m.text.forward(ctx, s, x, rope, true); err != nil {
		return nil, err
	}
	last := x.rows[len(ids)-1]
	rmsNormInto(last, m.textNorm, c.eps, &last)
	return clipstralProject(m.textProjection, last, s.int8Activations)
}

func (m *ClipstralModel) clipstralTextRows(s *clipstralScratch, ids []uint32) *clipstralBatch {
	dim := m.text.config.dim
	x := s.x.resize(len(ids), dim)
	for i, id := range ids {
		m.textEmbedding.RowInto(int(id), dim, &x.rows[i])
	}
	return x
}

func (m *ClipstralModel) textTokens(ctx context.Context, text string) ([]uint32, int, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	ids, err := m.tokenizer.Encode(text)
	if err != nil {
		return nil, 0, err
	}
	tokenCount := len(ids)
	ids = ids[:slices.Index(ids, uint32(2))+1]
	if len(ids) > clipstralMaxTokens {
		return nil, 0, fmt.Errorf("clipstral: %d text tokens exceed limit %d", len(ids), clipstralMaxTokens)
	}
	return ids, tokenCount, nil
}

func clipstralProject(w Weight, x []float32, int8Activations bool) ([]float32, error) {
	out := make([]float32, w.Rows)
	if w.Type == GGMLTypeQ8_0 {
		matvecBatchWithQ8AndSlabs(w, [][]float32{x}, [][]float32{out}, int8Activations, x, out)
	} else {
		w.MatvecInto(x, &out)
	}
	if err := normalizeClipstralProjection(out); err != nil {
		return nil, err
	}
	return out, nil
}

func normalizeClipstralProjection(out []float32) error {
	norm := DotF32(out, out)
	if !finite32(norm) {
		return fmt.Errorf("clipstral: non-finite projection")
	}
	ScaleF32(out, 1/max(float32(math.Sqrt(float64(norm))), 1e-12))
	return nil
}
