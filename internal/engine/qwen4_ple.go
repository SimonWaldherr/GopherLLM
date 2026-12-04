package engine

import (
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

const (
	qwen4PLEPrefix       = "qwen4exp.ple."
	qwen4PLETableName    = "per_layer_token_embd.weight"
	qwen4PLEMaxNGram     = 8
	qwen4PLEMaxHeads     = 64
	qwen4PLEPrefetchSpan = 16
)

type qwen4PLEHead struct {
	offset, size uint64
}

type qwen4PLEWeights struct {
	layer, modelDim, streams int
	headsPerNGram, rowDim    int
	kernel, rowBytes         int
	eos, imageToken          uint32
	multipliers              []uint64
	heads                    []qwen4PLEHead

	// The multi-gigabyte table belongs to the GGUF mapping. Decode a row
	// only when a token hashes to it.
	table                        []byte
	offload                      *os.File
	offloadBase                  int64
	decodeRow                    func([]byte, []float32)
	scale                        float32
	key, value                   Weight
	normKey, normQuery, normConv []float32
	conv                         []float32
}

type qwen4PLECache struct {
	// Token predecessors are newest first. The convolution tracks its
	// own history because an EOS only resets the n-gram lookup.
	tokens       [qwen4PLEMaxNGram - 1]uint32
	tokenCount   int
	conv         []float32
	convNext     int
	convCount    int
	rowIDs       []uint32
	rows         []float32
	encodedRow   []byte
	hits, misses uint64
}

type qwen4PLEScratch struct {
	embedding, key, value, query, current []float32
	taps                                  [][]float32
}

func (p *qwen4PLEWeights) enabled() bool {
	return p.table != nil
}

func qwen4PLEUint(v MetaValue) (uint64, bool) {
	switch n := v.Value.(type) {
	case uint32:
		return uint64(n), true
	case uint64:
		return n, true
	case int32:
		return uint64(n), n >= 0
	case int64:
		return uint64(n), n >= 0
	default:
		return 0, false
	}
}

func qwen4PLEArray(gguf *GGUFFile, name string, length int) ([]uint64, error) {
	values, ok := gguf.Metadata[name].Value.([]MetaValue)
	if !ok || len(values) != length {
		return nil, fmt.Errorf("%s must contain %d integers", name, length)
	}
	out := make([]uint64, length)
	for i, v := range values {
		out[i], ok = qwen4PLEUint(v)
		if !ok {
			return nil, fmt.Errorf("%s[%d] is not an unsigned integer", name, i)
		}
	}
	return out, nil
}

func qwen4PLEInt(gguf *GGUFFile, name string, minimum, maximum int) (int, error) {
	value, ok := qwen4PLEUint(gguf.Metadata[name])
	if !ok || value < uint64(minimum) || value > uint64(maximum) {
		return 0, fmt.Errorf("%s must be an integer in [%d, %d]", name, minimum, maximum)
	}
	return int(value), nil
}

func loadQwen4PLE(gguf *GGUFFile, l *qwen4Loader, modelDim, streams, layers int) (qwen4PLEWeights, error) {
	tensors := l.tensors
	table, hasTable := tensors[qwen4PLETableName]
	layerMeta, hasLayers := gguf.Metadata[qwen4PLEPrefix+"layers"]
	if !hasTable && !hasLayers {
		return qwen4PLEWeights{}, nil
	}
	if list, ok := layerMeta.Value.([]MetaValue); !hasTable && ok && len(list) == 0 {
		return qwen4PLEWeights{}, nil
	}
	layer, err := qwen4PLEArray(gguf, qwen4PLEPrefix+"layers", 1)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	if layers <= 0 || layer[0] >= uint64(layers) {
		return qwen4PLEWeights{}, fmt.Errorf("Qwen4 Engram layer %d exceeds %d layers", layer[0], layers)
	}
	if !hasTable {
		return qwen4PLEWeights{}, fmt.Errorf("Qwen4 Engram requires %s; include its GGUF shard", qwen4PLETableName)
	}
	nGram, err := qwen4PLEInt(gguf, qwen4PLEPrefix+"ngram_size", 2, qwen4PLEMaxNGram)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	perGram, err := qwen4PLEInt(gguf, qwen4PLEPrefix+"heads_per_ngram", 1, qwen4PLEMaxHeads/(nGram-1))
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	kernel, err := qwen4PLEInt(gguf, qwen4PLEPrefix+"conv_kernel", 1, math.MaxInt)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	rowDim, err := qwen4PLEInt(gguf, "qwen4exp.embedding_length_per_layer_input", 1, math.MaxInt)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	eos, err := qwen4PLEInt(gguf, qwen4PLEPrefix+"eos_token_id", 0, math.MaxInt32)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	imageToken := eos
	if _, ok := gguf.Metadata[qwen4PLEPrefix+"image_token_id"]; ok {
		v, err := qwen4PLEInt(gguf, qwen4PLEPrefix+"image_token_id", 0, math.MaxInt32)
		if err != nil {
			return qwen4PLEWeights{}, err
		}
		if v != 0 {
			imageToken = v
		}
	}
	headCount := (nGram - 1) * perGram
	if modelDim <= 0 || streams <= 0 || streams > math.MaxInt/modelDim ||
		rowDim > math.MaxInt/headCount || rowDim*headCount != modelDim {
		return qwen4PLEWeights{}, fmt.Errorf("invalid Qwen4 Engram dimensions: model %d, streams %d, heads %d x %d", modelDim, streams, headCount, rowDim)
	}
	wide := modelDim * streams
	if kernel > math.MaxInt/wide || kernel-1 > math.MaxInt/wide/nGram {
		return qwen4PLEWeights{}, fmt.Errorf("Qwen4 Engram convolution is too large")
	}
	multipliers, err := qwen4PLEArray(gguf, qwen4PLEPrefix+"layer_multipliers", nGram)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	offsets, err := qwen4PLEArray(gguf, qwen4PLEPrefix+"head_offsets", headCount)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	sizes, err := qwen4PLEArray(gguf, qwen4PLEPrefix+"head_vocab_sizes", headCount)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	var requiredRows uint64
	heads := make([]qwen4PLEHead, headCount)
	for i, size := range sizes {
		offset := offsets[i]
		if size == 0 || offset > math.MaxInt32 || size > math.MaxInt32-offset {
			return qwen4PLEWeights{}, fmt.Errorf("invalid Qwen4 Engram row range for head %d", i)
		}
		heads[i] = qwen4PLEHead{offset: offset, size: size}
		requiredRows = max(requiredRows, offset+size)
	}
	// Transformers pads the embedding table. Only the metadata ranges
	// contribute row indices (160,003,086 out of 160,003,584 in this model).
	block := table.DType.BlockSize()
	scalarBytes := scalarBytesPerElement(table.DType)
	if block <= 0 || rowDim%block != 0 || (scalarBytes != 0 && rowDim > math.MaxInt/scalarBytes) {
		return qwen4PLEWeights{}, fmt.Errorf("invalid Qwen4 Engram row width %d for %s", rowDim, table.DType)
	}
	rowBytes, ok := table.DType.DataSize(rowDim)
	if !ok || rowBytes <= 0 || len(table.Dims) != 2 || table.Dims[0] != uint64(rowDim) ||
		table.Dims[1] < requiredRows || table.Dims[1] > uint64(math.MaxInt/rowBytes) {
		return qwen4PLEWeights{}, fmt.Errorf("invalid %s %s shape %v; expected %d columns and at least %d rows", table.Name, table.DType, table.Dims, rowDim, requiredRows)
	}
	decodeRow := compressRowDecoder(table.DType)
	if table.DType == GGMLTypeIQ4_NL {
		decodeRow = func(raw []byte, out []float32) {
			dequantRowIQ4NLInto(raw, len(out), out)
		}
	}
	if decodeRow == nil {
		return qwen4PLEWeights{}, fmt.Errorf("unsupported Qwen4 Engram row type %s", table.DType)
	}
	raw, err := l.pleTensorBytes(table, int(table.Dims[1])*rowBytes)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	p := qwen4PLEWeights{
		layer: int(layer[0]), modelDim: modelDim, streams: streams,
		headsPerNGram: perGram, rowDim: rowDim, rowBytes: rowBytes, kernel: kernel,
		eos: uint32(eos), imageToken: uint32(imageToken), multipliers: multipliers, heads: heads,
		table: raw, decodeRow: decodeRow, scale: 1,
	}
	if scaleInfo, ok := tensors["per_layer_token_embd.scale"]; ok {
		if scaleInfo.DType != GGMLTypeF32 {
			return qwen4PLEWeights{}, fmt.Errorf("per_layer_token_embd.scale must be F32")
		}
		scale, err := l.pleVector("per_layer_token_embd.scale", []uint64{1})
		if err != nil {
			return qwen4PLEWeights{}, err
		}
		p.scale = scale[0]
	}
	prefix := fmt.Sprintf("blk.%d.ple_", p.layer)
	p.key, err = l.pleProjection(prefix+"key.weight", modelDim, wide)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	p.value, err = l.pleProjection(prefix+"value.weight", modelDim, modelDim)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	flatNorm, groupedNorm := []uint64{uint64(wide)}, []uint64{uint64(modelDim), uint64(streams)}
	p.normKey, err = l.pleVector(prefix+"norm_key.weight", flatNorm, groupedNorm)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	p.normQuery, err = l.pleVector(prefix+"norm_query.weight", flatNorm, groupedNorm)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	p.normConv, err = l.pleVector(prefix+"norm_conv.weight", flatNorm, groupedNorm)
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	p.conv, err = l.pleVector(prefix+"conv1d.weight",
		[]uint64{uint64(kernel), uint64(wide)}, []uint64{uint64(kernel), 1, uint64(wide)})
	if err != nil {
		return qwen4PLEWeights{}, err
	}
	return p, nil
}

func (l *qwen4Loader) pleTensorBytes(info TensorInfo, n int) ([]byte, error) {
	if info.Offset > math.MaxInt || (info.Shard == nil && (l.offset < 0 || uint64(l.offset) > math.MaxInt-info.Offset)) {
		return nil, fmt.Errorf("invalid %s offset %d", info.Name, info.Offset)
	}
	container, offset := tensorContainer(l.data, l.offset, info)
	if offset < 0 || offset > len(container) || n > len(container)-offset {
		return nil, fmt.Errorf("truncated %s tensor", info.Name)
	}
	if n > l.sizes[info.Name] {
		return nil, fmt.Errorf("%s exceeds its GGUF tensor range", info.Name)
	}
	return container[offset : offset+n : offset+n], nil
}

func (l *qwen4Loader) pleProjection(name string, cols, rows int) (Weight, error) {
	info, ok := l.tensors[name]
	if !ok || !slices.Equal(info.Dims, []uint64{uint64(cols), uint64(rows)}) {
		return Weight{}, fmt.Errorf("%s must have shape [%d %d]", name, cols, rows)
	}
	width := scalarBytesPerElement(info.DType)
	if width == 0 {
		return Weight{}, fmt.Errorf("unsupported %s projection type %s", name, info.DType)
	}
	if cols > math.MaxInt/width || rows > math.MaxInt/(cols*width) {
		return Weight{}, fmt.Errorf("invalid %s projection size", name)
	}
	rowBytes := cols * width
	raw, err := l.pleTensorBytes(info, rows*rowBytes)
	if err != nil {
		return Weight{}, err
	}
	return Weight{Raw: raw, Type: info.DType, Rows: rows, Cols: cols}, nil
}

func (l *qwen4Loader) pleVector(name string, shapes ...[]uint64) ([]float32, error) {
	info := l.tensors[name]
	for _, shape := range shapes {
		if !slices.Equal(info.Dims, shape) {
			continue
		}
		width := scalarBytesPerElement(info.DType)
		if width == 0 {
			return nil, fmt.Errorf("unsupported %s type %s", name, info.DType)
		}
		decode := compressRowDecoder(info.DType)
		n := info.Numel()
		if n > math.MaxInt/width || decode == nil {
			return nil, fmt.Errorf("invalid %s size or type", name)
		}
		raw, err := l.pleTensorBytes(info, n*width)
		if err != nil {
			return nil, err
		}
		out := make([]float32, n)
		decode(raw, out)
		return out, nil
	}
	return nil, fmt.Errorf("%s has shape %v; expected one of %v", name, info.Dims, shapes)
}

func (p *qwen4PLEWeights) close() {
	if p.offload != nil {
		_ = p.offload.Close()
		p.offload = nil
	}
}

func qwen4PLESSDEnabled() bool {
	return os.Getenv("GOPHERLLM_QWEN4_PLE_READ_AT") == "1"
}

// openSSD selects explicit reads from the GGUF's original tensor range. The
// caller keeps the original read-only mapping for an exact fallback.
func (p *qwen4PLEWeights) openSSD(path string, offset int64, mapping *MmapFile) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open Qwen4 Engram SSD source: %w", err)
	}
	info, err := f.Stat()
	if err == nil {
		switch {
		case !mapping.SameFile(info):
			err = fmt.Errorf("%s is a different file from the original mapping", path)
		case offset < 0 || offset > info.Size() || int64(len(p.table)) > info.Size()-offset:
			err = fmt.Errorf("tensor range exceeds %s", path)
		}
	}
	if err != nil {
		_ = f.Close()
		return fmt.Errorf("Qwen4 Engram SSD source: %w", err)
	}
	p.offload, p.offloadBase = f, offset
	return nil
}

func (p *qwen4PLEWeights) newCache(cacheBudgetBytes int) qwen4PLECache {
	if !p.enabled() {
		return qwen4PLECache{}
	}
	history := (p.kernel - 1) * len(p.multipliers)
	c := qwen4PLECache{conv: make([]float32, history*p.modelDim*p.streams)}
	if p.offload != nil {
		c.encodedRow = make([]byte, p.rowBytes)
	}
	// Count both the decoded floats and the row tags against the budget.
	if p.rowDim <= (math.MaxInt-4)/4 {
		slots := min(max(0, cacheBudgetBytes)/(4*p.rowDim+4), len(p.table)/p.rowBytes)
		c.rowIDs = make([]uint32, slots)
		c.rows = make([]float32, slots*p.rowDim)
	}
	return c
}

func (c *qwen4PLECache) reset() {
	c.tokenCount = 0
	c.convNext = 0
	c.convCount = 0
	clear(c.conv)
}

func (p *qwen4PLEWeights) rowIndices(token uint32, prior []uint32, out []uint32) {
	mixed := uint64(token) * p.multipliers[0]
	cut := false
	for i, multiplier := range p.multipliers[1:] {
		prev := p.eos
		if i < len(prior) && !cut {
			prev = prior[i]
		}
		cut = cut || prev == p.eos
		mixed ^= uint64(prev) * multiplier
		base := i * p.headsPerNGram
		for j := range p.headsPerNGram {
			head := p.heads[base+j]
			out[base+j] = uint32(head.offset + mixed%head.size)
		}
	}
}

func (c *qwen4PLECache) pushToken(token uint32, limit int) {
	copy(c.tokens[1:limit], c.tokens[:limit-1])
	c.tokens[0] = token
	c.tokenCount = min(c.tokenCount+1, limit)
}

func (c *qwen4PLECache) rowSlot(id uint32) int {
	return int((uint64(id)*2654435761 ^ uint64(id>>16)) % uint64(len(c.rowIDs)))
}

func (p *qwen4PLEWeights) fillRow(id uint32, c *qwen4PLECache, out []float32) {
	start := int(id) * p.rowBytes
	raw := p.table[start : start+p.rowBytes]
	if p.offload != nil {
		// ReadAt permits different inference sessions to share the handle.
		// Discard partial reads and fall back to the same immutable GGUF bytes.
		n, err := p.offload.ReadAt(c.encodedRow, p.offloadBase+int64(start))
		if err == nil && n == p.rowBytes {
			raw = c.encodedRow
		}
	}
	p.decodeRow(raw, out)
	if p.scale != 1 {
		for i := range out {
			out[i] *= p.scale
		}
	}
}

func (p *qwen4PLEWeights) gatherRow(id uint32, c *qwen4PLECache, out []float32) {
	if len(c.rowIDs) == 0 {
		c.misses++
		p.fillRow(id, c, out)
		return
	}
	slot := c.rowSlot(id)
	cached := c.rows[slot*p.rowDim : (slot+1)*p.rowDim]
	if c.rowIDs[slot] == id+1 {
		c.hits++
	} else {
		c.misses++
		p.fillRow(id, c, cached)
		c.rowIDs[slot] = id + 1
	}
	copy(out, cached)
}

// prefetch touches the rows for the start of a known prompt chunk. The caller
// can repeat it at chunk boundaries. Decode tokens remain demand-paged.
func (p *qwen4PLEWeights) prefetch(tokens []uint32, c *qwen4PLECache) {
	if !p.enabled() || p.offload != nil || len(tokens) == 0 {
		return
	}
	var ids [qwen4PLEMaxHeads]uint32
	var ranges [qwen4PLEMaxHeads * qwen4PLEPrefetchSpan]mmapfile.ByteRange
	count := 0
	var prior qwen4PLECache
	if c != nil {
		prior.tokens, prior.tokenCount = c.tokens, c.tokenCount
	}
	for _, token := range tokens[:min(len(tokens), qwen4PLEPrefetchSpan)] {
		p.rowIndices(token, prior.tokens[:prior.tokenCount], ids[:])
		prior.pushToken(token, len(p.multipliers)-1)
		for _, id := range ids[:len(p.heads)] {
			if c != nil && len(c.rowIDs) != 0 && c.rowIDs[c.rowSlot(id)] == id+1 {
				continue
			}
			start := int(id) * p.rowBytes
			ranges[count] = mmapfile.ByteRange{Start: start, End: start + p.rowBytes}
			count++
		}
	}
	mmapfile.PrefaultRanges(p.table, ranges[:count], 8)
}

func (p *qwen4PLEWeights) embedToken(token uint32, c *qwen4PLECache, embedding *[]float32) {
	var ids [qwen4PLEMaxHeads]uint32
	p.rowIndices(token, c.tokens[:c.tokenCount], ids[:])
	c.pushToken(token, len(p.multipliers)-1)
	ensureLenNoClear(embedding, p.modelDim)
	for i, id := range ids[:len(p.heads)] {
		p.gatherRow(id, c, (*embedding)[i*p.rowDim:(i+1)*p.rowDim])
	}
}

func (p *qwen4PLEWeights) step(hidden []float32, token uint32, c *qwen4PLECache, s *qwen4PLEScratch, eps float32) {
	p.embedToken(token, c, &s.embedding)
	p.key.MatvecInto(s.embedding, &s.key)
	p.value.MatvecInto(s.embedding, &s.value)
	ensureLenNoClear(&s.query, p.modelDim)
	ensureLenNoClear(&s.current, p.modelDim*p.streams)
	invSqrt := 1 / float32(math.Sqrt(float64(p.modelDim)))
	for stream := range p.streams {
		start, end := stream*p.modelDim, (stream+1)*p.modelDim
		key, gateInput, normalized := s.key[start:end], hidden[start:end], s.current[start:end]
		rmsNormInto(key, p.normKey[start:end], eps, &key)
		rmsNormInto(gateInput, p.normQuery[start:end], eps, &s.query)
		score := DotF32(key, s.query) * invSqrt
		if score != 0 {
			magnitude := math.Sqrt(max(math.Abs(float64(score)), 1e-6))
			score = float32(math.Copysign(magnitude, float64(score)))
		}
		gate := sigmoid(score)
		for i, v := range s.value {
			key[i] = v * gate
		}
		rmsNormInto(key, p.normConv[start:end], eps, &normalized)
	}
	p.addConvolution(hidden, c, s)
}

func (p *qwen4PLEWeights) addConvolution(hidden []float32, c *qwen4PLECache, s *qwen4PLEScratch) {
	wide := p.modelDim * p.streams
	history := len(c.conv) / wide
	if len(s.taps) != p.kernel {
		s.taps = make([][]float32, p.kernel)
	}
	for i := range p.kernel - 1 {
		delay := (p.kernel - 1 - i) * len(p.multipliers)
		s.taps[i] = nil
		if delay <= c.convCount {
			slot := (c.convNext + history - delay) % history
			s.taps[i] = c.conv[slot*wide : (slot+1)*wide]
		}
	}
	s.taps[p.kernel-1] = s.current
	for channel, gated := range s.key {
		var conv float32
		weights := p.conv[channel*p.kernel : (channel+1)*p.kernel]
		for tap, frame := range s.taps {
			if frame != nil {
				conv += weights[tap] * frame[channel]
			}
		}
		hidden[channel] += gated + siluExact(conv)
	}
	if history != 0 {
		copy(c.conv[c.convNext*wide:], s.current)
		c.convNext = (c.convNext + 1) % history
		c.convCount = min(c.convCount+1, history)
	}
}
