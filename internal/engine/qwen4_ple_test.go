package engine

import (
	"bytes"
	"encoding/binary"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestQwen4PLEReferenceRows(t *testing.T) {
	// Multipliers and prime head sizes from the Unsloth IQ4_XS GGUF.
	p := qwen4PLEWeights{
		eos: 248044, headsPerNGram: 8,
		multipliers: []uint64{23703573157769, 20109073645365, 8052911324071},
	}
	var offset uint64
	for _, size := range []uint64{
		10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
		10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
	} {
		p.heads = append(p.heads, qwen4PLEHead{offset: offset, size: size})
		offset += size
	}
	tokens := []uint32{9707, 1879, 248044, 72, 98}
	// Computed independently with the Transformers signed multiplication,
	// XOR and remainder and with a general EOS-based sequence mask.
	want := [][16]uint32{
		{3759915, 10772454, 21318655, 34880915, 41145073, 52748765, 67589494, 72350923, 87531061, 97761344, 107615620, 117288475, 127746522, 135470464, 146917604, 150053842},
		{9500897, 13720999, 26560039, 37370929, 49194625, 50570887, 61151278, 77352118, 89383582, 96631444, 106335414, 118890516, 127694319, 134515877, 145110703, 154639215},
		{2027728, 13371938, 25747361, 31717575, 45563674, 50551292, 69475066, 70531920, 83256183, 98459860, 108985783, 110799581, 123011140, 131156852, 140737063, 156450764},
		{8193993, 12468058, 24766229, 34210163, 45985622, 52623178, 67458706, 71667540, 85460729, 92366293, 102505787, 119026934, 128682976, 138012457, 147403345, 154694963},
		{7734918, 10588356, 23805834, 38747524, 43713537, 59822598, 65378046, 76525401, 86964530, 97861835, 109177655, 115824453, 120256007, 134389140, 140445153, 152378750},
	}

	var cache qwen4PLECache
	for i, token := range tokens {
		var got [16]uint32
		p.rowIndices(token, cache.tokens[:cache.tokenCount], got[:])
		if got != want[i] {
			t.Fatalf("token %d: rows %v, want %v", token, got, want[i])
		}
		cache.pushToken(token, len(p.multipliers)-1)
	}
}

func qwen4PLESyntheticWeights() (*GGUFFile, map[string]TensorInfo) {
	metaUInt := func(n uint64) MetaValue { return MetaValue{Value: n} }
	metaArray := func(n ...uint64) MetaValue {
		out := make([]MetaValue, len(n))
		for i, v := range n {
			out[i] = metaUInt(v)
		}
		return MetaValue{Value: out}
	}
	gguf := &GGUFFile{Metadata: map[string]MetaValue{
		"qwen4exp.embedding_length_per_layer_input": metaUInt(1),
		qwen4PLEPrefix + "layers":                   metaArray(1),
		qwen4PLEPrefix + "ngram_size":               metaUInt(3),
		qwen4PLEPrefix + "heads_per_ngram":          metaUInt(1),
		qwen4PLEPrefix + "conv_kernel":              metaUInt(3),
		qwen4PLEPrefix + "eos_token_id":             metaUInt(99),
		qwen4PLEPrefix + "image_token_id":           metaUInt(100),
		qwen4PLEPrefix + "layer_multipliers":        metaArray(13, 7, 3),
		qwen4PLEPrefix + "head_offsets":             metaArray(0, 3),
		qwen4PLEPrefix + "head_vocab_sizes":         metaArray(3, 4),
	}}
	tensors := map[string]TensorInfo{}
	put := func(name string, dims []uint64, values ...float32) {
		raw := make([]byte, 32+4*len(values))
		for i, v := range values {
			binary.LittleEndian.PutUint32(raw[32+4*i:], math.Float32bits(v))
		}
		tensors[name] = TensorInfo{Name: name, DType: GGMLTypeF32, Dims: dims, Offset: 32, Shard: raw}
	}
	put(qwen4PLETableName, []uint64{1, 8}, -1.25, .75, .125, -.5, 1, .25, .375, 128)
	put("per_layer_token_embd.scale", []uint64{1}, .5)
	put("blk.1.ple_key.weight", []uint64{2, 4}, 1, -.5, .25, 1.5, -.75, 2, 1, .125)
	put("blk.1.ple_value.weight", []uint64{2, 2}, .5, 1, -1, .25)
	put("blk.1.ple_norm_key.weight", []uint64{4}, 1, 1.5, .75, 1.25)
	put("blk.1.ple_norm_query.weight", []uint64{2, 2}, .875, 1.25, .5, 1.25)
	put("blk.1.ple_norm_conv.weight", []uint64{4}, 1, 1.25, 1.5, .625)
	put("blk.1.ple_conv1d.weight", []uint64{3, 1, 4},
		.25, -.25, .5, -.125, .75, .25, .5, -.5, -.125, .125, -.125, .75)
	return gguf, tensors
}

func loadQwen4PLEFixture(gguf *GGUFFile, tensors map[string]TensorInfo, dim, streams, layers int) (qwen4PLEWeights, error) {
	gguf.Tensors = slices.Collect(maps.Values(tensors))
	l := qwen4Loader{offset: gguf.DataOffset, tensors: tensors, sizes: inferTensorSizes(nil, gguf)}
	return loadQwen4PLE(gguf, &l, dim, streams, layers)
}

func TestQwen4PLEForwardReference(t *testing.T) {
	gguf, tensors := qwen4PLESyntheticWeights()
	p, err := loadQwen4PLEFixture(gguf, tensors, 2, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if !p.enabled() || p.layer != 1 || p.imageToken != 100 {
		t.Fatalf("wrong PLE metadata: enabled %v layer %d image token %d", p.enabled(), p.layer, p.imageToken)
	}
	table := tensors[qwen4PLETableName]
	if &p.table[0] != &table.Shard[table.Offset] {
		t.Fatal("Engram table no longer borrows the shard mapping")
	}
	cache := p.newCache(64)
	if got := 4 * (len(cache.rows) + len(cache.rowIDs)); got != 64 {
		t.Fatalf("cache uses %d bytes, want 64", got)
	}
	tokens := []uint32{3, 7, 99, 5, 8, 2, 4, 0, 9, 10, 3}
	// Independently evaluated in float64 using full sequence history with
	// direct dilation indexing. Includes EOS and wraps the convolution ring.
	want := [][4]float32{
		{0.618364892, -0.597413635, 0.313421797, -0.136723769},
		{0.308022793, 0.032941997, 0.093444287, 1.196965718},
		{1.118270074, -0.418903042, 0.135316951, 0.866228519},
		{0.796525862, -0.407404850, -0.100406368, 1.903130716},
		{0.892308599, 1.232021177, 0.207082781, 1.986480965},
		{1.592496544, -0.584522743, 0.335188654, 1.515819941},
		{2.035586455, 0.205019815, 0.568505139, 1.592989342},
		{2.124602616, -0.135338486, 0.315817727, 1.934200825},
		{1.949342304, -0.223967628, 0.153255115, 3.365695127},
		{2.055267556, -0.461222038, -0.039021837, 3.799614241},
		{2.488662061, -0.907471311, 0.077280031, 2.891257661},
	}
	var scratch qwen4PLEScratch
	for pass := range 3 {
		cache.reset()
		if pass == 2 {
			cache = p.newCache(7)
		}
		initialMisses := cache.misses
		for i, token := range tokens {
			if pass != 2 && i%4 == 0 {
				p.prefetch(tokens[i:], &cache)
			}
			h := []float32{.2 * float32(i+1), -.4, .1, .3 * float32(i+1)}
			p.step(h, token, &cache, &scratch, 1e-5)
			for j, v := range h {
				if math.Abs(float64(v-want[i][j])) > 2e-6 {
					t.Fatalf("pass %d step %d channel %d: got %.9f, want %.9f", pass, i, j, v, want[i][j])
				}
			}
		}
		if pass == 1 && cache.misses != initialMisses {
			t.Errorf("warm pass missed %d rows", cache.misses-initialMisses)
		}
		if pass == 2 && (cache.hits != 0 || cache.misses != uint64(2*len(tokens))) {
			t.Errorf("zero-budget cache hits %d misses %d", cache.hits, cache.misses)
		}
	}
}

func TestQwen4PLEIQ4NLTable(t *testing.T) {
	gguf, tensors := qwen4PLESyntheticWeights()
	gguf.Metadata["qwen4exp.embedding_length_per_layer_input"] = MetaValue{Value: uint32(32)}
	table := tensors[qwen4PLETableName]
	table.DType = GGMLTypeIQ4_NL
	table.Dims = []uint64{32, 8}
	table.Shard = make([]byte, int(table.Offset)+iq4NLBlockBytes*8)
	for id := range 8 {
		row := table.Shard[int(table.Offset)+id*iq4NLBlockBytes:]
		binary.LittleEndian.PutUint16(row, 0x3c00)
		for j := range 16 {
			row[2+j] = 0x98
		}
	}
	tensors[table.Name] = table
	for name, dims := range map[string][]uint64{
		"blk.1.ple_key.weight":        {64, 64},
		"blk.1.ple_value.weight":      {64, 64},
		"blk.1.ple_norm_key.weight":   {64},
		"blk.1.ple_norm_query.weight": {64},
		"blk.1.ple_norm_conv.weight":  {64},
		"blk.1.ple_conv1d.weight":     {3, 64},
	} {
		info := tensors[name]
		info.Dims = dims
		info.Shard = make([]byte, int(info.Offset)+4*info.Numel())
		tensors[name] = info
	}
	p, err := loadQwen4PLEFixture(gguf, tensors, 64, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	cache := p.newCache(4 * (32 + 1))
	var values [32]float32
	p.gatherRow(4, &cache, values[:])
	want := slices.Concat(slices.Repeat([]float32{.5}, 16), slices.Repeat([]float32{6.5}, 16))
	if !slices.Equal(values[:], want) {
		t.Errorf("IQ4_NL row 4: got %v, want %v", values, want)
	}
	if cache.hits != 0 || cache.misses != 1 {
		t.Errorf("first row: hits %d misses %d", cache.hits, cache.misses)
	}
	p.gatherRow(4, &cache, values[:])
	if cache.hits != 1 || cache.misses != 1 {
		t.Errorf("repeated row: hits %d misses %d", cache.hits, cache.misses)
	}
}

func TestQwen4PLESplitSSDSource(t *testing.T) {
	gguf, tensors := qwen4PLESyntheticWeights()
	p, err := loadQwen4PLEFixture(gguf, tensors, 2, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(p.close)
	table := tensors[qwen4PLETableName]
	const dataOffset = 128
	onDisk := make([]byte, dataOffset+len(table.Shard))
	copy(onDisk[dataOffset:], table.Shard)
	path := filepath.Join(t.TempDir(), "engram-00002-of-00002.gguf")
	if err := os.WriteFile(path, onDisk, 0o600); err != nil {
		t.Fatal(err)
	}
	mapping, err := OpenMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mapping.Close() })
	replacement := filepath.Join(t.TempDir(), "engram-00002-of-00002.gguf")
	if err := os.WriteFile(replacement, onDisk, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := p.openSSD(replacement, dataOffset+int64(table.Offset), mapping); err == nil || !strings.Contains(err.Error(), "different file") {
		t.Fatalf("same-sized replacement got %v, want mismatched file identity", err)
	}
	if err := p.openSSD(path, int64(len(onDisk)), mapping); err == nil {
		t.Fatal("SSD source accepted a tensor range beyond the file")
	}
	if err := p.openSSD(path, dataOffset+int64(table.Offset), mapping); err != nil {
		t.Fatal(err)
	}
	cache := p.newCache(0)
	if len(cache.encodedRow) != p.rowBytes {
		t.Fatalf("ReadAt scratch size %d, want %d", len(cache.encodedRow), p.rowBytes)
	}
	// Change the fixture's in-memory row so it cannot produce the correct
	// value through the mmap fallback while the SSD descriptor is open.
	row := p.table[4*p.rowBytes : 5*p.rowBytes]
	binary.LittleEndian.PutUint32(row, math.Float32bits(12))
	out := make([]float32, 1)
	p.gatherRow(4, &cache, out)
	if out[0] != .5 {
		t.Fatalf("SSD row value %f, want .5", out[0])
	}
	binary.LittleEndian.PutUint32(row, math.Float32bits(1))
	if err := p.offload.Close(); err != nil {
		t.Fatal(err)
	}
	p.gatherRow(4, &cache, out)
	if out[0] != .5 {
		t.Fatalf("falling back to the mapped row yielded %f, want .5", out[0])
	}
}

func TestQwen4SplitMmapLifecycle(t *testing.T) {
	raw := tinyQwen4GGUF(t, 6)
	gguf, err := ParseGGUFQuiet(raw)
	if err != nil {
		t.Fatal(err)
	}
	prefix := filepath.Join(t.TempDir(), "checkpoint")
	var shardSizes [2]int
	for shard := range 2 {
		metadata := make(map[string]MetaValue)
		if shard == 0 {
			for key, value := range gguf.Metadata {
				metadata[key] = value
			}
		}
		metadata["split.no"] = MetaValue{Kind: "u16", Value: uint16(shard)}
		metadata["split.count"] = MetaValue{Kind: "u16", Value: uint16(2)}
		metadata["split.tensors.count"] = MetaValue{Kind: "u32", Value: uint32(len(gguf.Tensors))}
		var plan []PlannedTensor
		var payload [][]byte
		for _, info := range gguf.Tensors {
			// Give the continuation shard no architecture metadata.
			if (info.Name == "output.weight") != (shard == 1) {
				continue
			}
			plan = append(plan, PlannedTensor{Name: info.Name, Dims: info.Dims, DType: info.DType})
			offset := gguf.DataOffset + int(info.Offset)
			size, _ := info.DType.DataSize(info.Numel())
			payload = append(payload, raw[offset:offset+size])
		}
		var file bytes.Buffer
		writer, err := NewGGUFWriter(&file, metadata, plan, 32)
		if err != nil {
			t.Fatal(err)
		}
		for _, tensor := range payload {
			if err := writer.WriteTensor(tensor); err != nil {
				t.Fatal(err)
			}
		}
		if err := writer.Close(); err != nil {
			t.Fatal(err)
		}
		shardSizes[shard] = file.Len()
		if err := os.WriteFile(splitShardPath(prefix, shard+1, 2), file.Bytes(), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	r, info, err := RunnerFromPath(splitShardPath(prefix, 2, 2))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	if !r.IsMapped() || r.mappedFile.Len() != shardSizes[0] || len(r.extraMappedFiles) != 1 ||
		r.extraMappedFiles[0].Len() != shardSizes[1] || info.FileSizeBytes != shardSizes[0]+shardSizes[1] {
		t.Fatalf("Qwen4 did not report both shard mappings, main mapped=%t file bytes=%d", r.IsMapped(), info.FileSizeBytes)
	}
	mappings := []*MmapFile{r.mappedFile, r.extraMappedFiles[0]}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	if r.IsMapped() || mappings[0].IsMapped() || mappings[1].IsMapped() {
		t.Fatal("Qwen4 split closure retained a shard mapping")
	}
}

func TestQwen4PLERejectsMalformedTable(t *testing.T) {
	tests := []struct {
		name, error string
		mutate      func(*GGUFFile, map[string]TensorInfo, *TensorInfo)
	}{
		{"missing shard", "include its GGUF shard", func(_ *GGUFFile, tensors map[string]TensorInfo, _ *TensorInfo) {
			delete(tensors, qwen4PLETableName)
		}},
		{"short shard", "truncated", func(_ *GGUFFile, _ map[string]TensorInfo, table *TensorInfo) {
			table.Shard = table.Shard[:len(table.Shard)-1]
		}},
		{"overflow offset", "offset", func(_ *GGUFFile, _ map[string]TensorInfo, table *TensorInfo) {
			table.Offset = math.MaxUint64
		}},
		{"too few rows", "at least 7 rows", func(_ *GGUFFile, _ map[string]TensorInfo, table *TensorInfo) {
			table.Dims = []uint64{1, 6}
		}},
		{"unquantizable width", "row width", func(_ *GGUFFile, _ map[string]TensorInfo, table *TensorInfo) {
			table.DType = GGMLTypeIQ4_NL
		}},
		{"metadata truncation", "row range", func(gguf *GGUFFile, _ map[string]TensorInfo, _ *TensorInfo) {
			gguf.Metadata[qwen4PLEPrefix+"head_offsets"] = MetaValue{Value: []MetaValue{{Value: uint64(1 << 32)}, {Value: uint64(3)}}}
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gguf, tensors := qwen4PLESyntheticWeights()
			table := tensors[qwen4PLETableName]
			tc.mutate(gguf, tensors, &table)
			if _, ok := tensors[qwen4PLETableName]; ok {
				tensors[qwen4PLETableName] = table
			}
			if _, err := loadQwen4PLEFixture(gguf, tensors, 2, 2, 3); err == nil || !strings.Contains(err.Error(), tc.error) {
				t.Fatalf("got %v, want error containing %q", err, tc.error)
			}
		})
	}
}

func TestQwen4PLERejectsOverlappingTensor(t *testing.T) {
	for _, name := range []string{qwen4PLETableName, "blk.1.ple_key.weight", "blk.1.ple_norm_conv.weight"} {
		t.Run(name, func(t *testing.T) {
			gguf, tensors := qwen4PLESyntheticWeights()
			info := tensors[name]
			// The range is valid in the shard as a whole, but a second
			// tensor begins inside it.
			const neighbor = "test.neighbor"
			tensors[neighbor] = TensorInfo{
				Name: neighbor, Dims: []uint64{1}, DType: GGMLTypeF32,
				Shard: info.Shard, Offset: info.Offset + 4,
			}
			_, err := loadQwen4PLEFixture(gguf, tensors, 2, 2, 3)
			if err == nil || !strings.Contains(err.Error(), name+" exceeds its GGUF tensor range") {
				t.Fatalf("got %v, want overlapping %s rejected", err, name)
			}
		})
	}
}

func TestQwen4PLEPackedProjection(t *testing.T) {
	const name, cols, rows = "blk.1.ple_key.weight", 256, 2
	var input, weights [cols]float32
	for i := range input {
		input[i] = float32(math.Sin(float64(i)))
		weights[i] = float32(math.Cos(float64(i) / 5))
	}
	row := QuantizeRowQ4K(weights[:], cols)
	data := append(slices.Clone(row), row...)
	tensors := map[string]TensorInfo{name: {Name: name, DType: GGMLTypeQ4_K, Dims: []uint64{cols, rows}}}
	loader := qwen4Loader{data: data, tensors: tensors, sizes: map[string]int{name: len(data)}}
	w, err := loader.pleProjection(name, cols, rows)
	if err != nil {
		t.Fatal(err)
	}
	if w.F32 != nil || len(w.Raw) != len(data) || &w.Raw[0] != &data[0] || !w.fp32Input {
		t.Fatal("packed projection did not borrow its data with FP32 activations")
	}
	want := DotF32(DequantRowQ4K(row, cols), input[:])
	for i, got := range w.Matvec(input[:]) {
		if !finite32(got) || math.Abs(float64(got-want)) > 1e-5 {
			t.Fatalf("row %d: got %g, want %g", i, got, want)
		}
	}
	loader.sizes[name]--
	if _, err := loader.pleProjection(name, cols, rows); err == nil {
		t.Fatal("accepted a packed projection that overlaps the next tensor")
	}
	info := tensors[name]
	info.Dims = []uint64{cols - 1, rows}
	tensors[name] = info
	if _, err := loader.pleProjection(name, cols-1, rows); err == nil {
		t.Fatal("accepted a packed projection with a partial quantization block")
	}
}
