package engine

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// splitTinyLlamaGGUF returns the two shard byte blobs that, merged, decode to
// the same model as buildTinyLlamaGGUF: shard 1 carries all the metadata plus
// the first half of tensors and split.no=0; shard 2 carries the rest of the
// tensors and split.no=1. Neither shard alone is a loadable model — only the
// merge is.
func splitTinyLlamaGGUF() (shard1, shard2 []byte) {
	return splitTinyStandardGGUF("llama")
}

func splitTinyStandardGGUF(arch string) (shard1, shard2 []byte) {
	const (
		dim    = 8
		heads  = 2
		kv     = 2
		hdim   = dim / heads
		hidden = 16
		vocab  = 16
	)
	toks := make([]any, vocab)
	scores := make([]any, vocab)
	special := []string{"<unk>", "<s>", "</s>"}
	for i := 0; i < vocab; i++ {
		if i < len(special) {
			toks[i] = special[i]
		} else {
			toks[i] = string(rune('a' + (i - len(special))))
		}
		scores[i] = float32(0)
	}
	baseKVs := []ggufKV{
		{"general.architecture", ggufStr, arch},
		{"general.name", ggufStr, "tiny-split"},
		{arch + ".embedding_length", ggufU32, uint32(dim)},
		{arch + ".block_count", ggufU32, uint32(1)},
		{arch + ".attention.head_count", ggufU32, uint32(heads)},
		{arch + ".attention.head_count_kv", ggufU32, uint32(kv)},
		{arch + ".attention.key_length", ggufU32, uint32(hdim)},
		{arch + ".attention.value_length", ggufU32, uint32(hdim)},
		{arch + ".feed_forward_length", ggufU32, uint32(hidden)},
		{arch + ".context_length", ggufU32, uint32(1024)},
		{arch + ".attention.layer_norm_rms_epsilon", ggufF32, float32(1e-5)},
		{arch + ".rope.freq_base", ggufF32, float32(10000)},
		{arch + ".rope.dimension_count", ggufU32, uint32(hdim)},
		{"tokenizer.ggml.model", ggufStr, "llama"},
		{"tokenizer.ggml.tokens", ggufArr, ggufArray{ggufStr, toks}},
		{"tokenizer.ggml.scores", ggufArr, ggufArray{ggufF32, scores}},
		{"tokenizer.ggml.bos_token_id", ggufU32, uint32(1)},
		{"tokenizer.ggml.eos_token_id", ggufU32, uint32(2)},
		{"tokenizer.ggml.add_bos_token", ggufBool, true},
	}
	f32t := func(name string, rows, cols, seed int) ggufTensor {
		return ggufTensor{name: name, dims: []uint64{uint64(cols), uint64(rows)}, dtype: GGMLTypeF32, data: f32Bytes(smallWeights(rows*cols, seed))}
	}
	vec := func(name string, n int) ggufTensor {
		return ggufTensor{name: name, dims: []uint64{uint64(n)}, dtype: GGMLTypeF32, data: f32Bytes(onesF32(n))}
	}

	part1Tensors := []ggufTensor{
		f32t("token_embd.weight", vocab, dim, 1),
		vec("output_norm.weight", dim),
		f32t("output.weight", vocab, dim, 2),
		vec("blk.0.attn_norm.weight", dim),
		f32t("blk.0.attn_q.weight", heads*hdim, dim, 3),
		f32t("blk.0.attn_k.weight", kv*hdim, dim, 4),
	}
	part2Tensors := []ggufTensor{
		f32t("blk.0.attn_v.weight", kv*hdim, dim, 5),
		f32t("blk.0.attn_output.weight", dim, heads*hdim, 6),
		vec("blk.0.ffn_norm.weight", dim),
		f32t("blk.0.ffn_gate.weight", hidden, dim, 7),
		f32t("blk.0.ffn_up.weight", hidden, dim, 8),
		f32t("blk.0.ffn_down.weight", dim, hidden, 9),
	}

	shard1KVs := append(append([]ggufKV{}, baseKVs...),
		ggufKV{"split.no", ggufU16, uint16(0)},
		ggufKV{"split.count", ggufU16, uint16(2)},
	)
	shard2KVs := []ggufKV{
		{"split.no", ggufU16, uint16(1)},
		{"split.count", ggufU16, uint16(2)},
	}
	return buildGGUF(3, shard1KVs, part1Tensors), buildGGUF(3, shard2KVs, part2Tensors)
}

// splitPathPrefix is a guard as much as a parser: everything it accepts turns
// into an OpenMmap of a reconstructed sibling path, so a name it accepts too
// loosely surfaces as a confusing "failed to open shard" rather than as the
// "this file is not part of a split" error the caller wants.
func TestSplitPathPrefix(t *testing.T) {
	for _, tc := range []struct {
		path   string
		prefix string
		ok     bool
	}{
		// Accepted.
		{"tiny-split-00001-of-00002.gguf", "tiny-split", true},
		{"/models/llama-70b-00003-of-00015.gguf", "/models/llama-70b", true},
		{`C:\models\llama-70b-00003-of-00015.gguf`, `C:\models\llama-70b`, true},
		// The prefix may be empty: the suffix alone is a legal filename.
		{"-00001-of-00002.gguf", "", true},
		// The suffix is fixed-length and end-anchored, so a prefix that itself
		// looks like a shard suffix is not ambiguous — only the trailing
		// occurrence is the suffix, which is what the old greedy (.*) also did.
		{"m-00001-of-00002-00003-of-00004.gguf", "m-00001-of-00002", true},
		// Deliberately accepted where the regexp rejected it: '.' did not match
		// '\n', but a newline is a legal byte in a POSIX filename and the prefix
		// is only ever concatenated back into sibling paths.
		{"dir\nname-00001-of-00002.gguf", "dir\nname", true},

		// Rejected: wrong number of digits in either field.
		{"m-0001-of-00002.gguf", "", false},
		{"m-000001-of-00002.gguf", "", false},
		{"m-00001-of-0002.gguf", "", false},
		{"m-00001-of-000002.gguf", "", false},
		// Rejected: non-digits in either field.
		{"m-0000a-of-00002.gguf", "", false},
		{"m-00001-of-0000x.gguf", "", false},
		// Rejected: a sign is not a digit. strconv.Atoi would accept both of
		// these, which is exactly why the digits are checked by hand.
		{"m--0001-of-00002.gguf", "", false},
		{"m-+0001-of-00002.gguf", "", false},
		{"m-00001-of--0002.gguf", "", false},
		// Rejected: the fixed literals around the digits.
		{"m 00001-of-00002.gguf", "", false},
		{"m-00001-oF-00002.gguf", "", false},
		{"m-00001_of_00002.gguf", "", false},
		// Rejected: wrong extension, and the case-sensitive .gguf test. Both
		// spellings are five bytes long, so only the extension check can be
		// what rejects them.
		{"model-00001-of-00002.ggml", "", false},
		{"model-00001-of-00002.GGUF", "", false},
		// Rejected: shorter than the suffix itself, including by one byte.
		{"", "", false},
		{"model.gguf", "", false},
		{"-00001-of-0002.gguf", "", false},
	} {
		prefix, ok := splitPathPrefix(tc.path)
		if ok != tc.ok || prefix != tc.prefix {
			t.Errorf("splitPathPrefix(%q) = (%q, %v), want (%q, %v)", tc.path, prefix, ok, tc.prefix, tc.ok)
		}
	}
}

// splitPathPrefix and splitShardPath are used as a pair — the prefix parsed out
// of the path the user passed is fed straight back in to name every sibling —
// so they have to round-trip for the shard indices that actually occur.
func TestSplitShardPathRoundTrips(t *testing.T) {
	for _, prefix := range []string{"", "m", "tiny-split", "/models/llama-70b", "already-00001-of-00002"} {
		for _, count := range []int{2, 15, 99999} {
			for _, index := range []int{1, count} {
				path := splitShardPath(prefix, index, count)
				got, ok := splitPathPrefix(path)
				if !ok || got != prefix {
					t.Errorf("splitPathPrefix(splitShardPath(%q, %d, %d)) = (%q, %v), want (%q, true)",
						prefix, index, count, got, ok, prefix)
				}
			}
		}
	}
}

func TestLoadSplitGGUFBorrowsShards(t *testing.T) {
	dir := t.TempDir()
	shard1, shard2 := splitTinyLlamaGGUF()
	path1 := filepath.Join(dir, "tiny-split-00001-of-00002.gguf")
	path2 := filepath.Join(dir, "tiny-split-00002-of-00002.gguf")
	if err := os.WriteFile(path1, shard1, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path2, shard2, 0o644); err != nil {
		t.Fatal(err)
	}

	r, info, err := RunnerFromPath(path1)
	if err != nil {
		t.Fatalf("RunnerFromPath(shard 1): %v", err)
	}
	defer r.Close()

	if r.Architecture() != "llama" {
		t.Fatalf("architecture = %q", r.Architecture())
	}
	if name, _ := r.ModelName(); name != "tiny-split" {
		t.Fatalf("model name = %q, want merged metadata from shard 1", name)
	}
	for _, tensor := range r.GGUF().Tensors {
		if tensor.Shard == nil {
			t.Fatalf("tensor %s has no shard view", tensor.Name)
		}
	}
	if got := len(r.GGUF().Tensors); got != 12 {
		t.Fatalf("tensor count = %d, want 12", got)
	}
	if want := len(shard1) + len(shard2); info.FileSizeBytes != want {
		t.Fatalf("FileSizeBytes = %d, want %d", info.FileSizeBytes, want)
	}
	if info.OutOfCore || len(r.extraMappedFiles) != 2 {
		t.Fatalf("ordinary CPU load: OutOfCore=%v, mappings=%d", info.OutOfCore, len(r.extraMappedFiles))
	}

	opts := DefaultGenerationOptions()
	opts.MaxTokens = 3
	opts.SystemPrompt = ""
	opts.Sampler.Temperature = 0
	opts.Sampler.TopK = 1
	if _, err := r.Generate("a b c", opts); err != nil {
		t.Fatalf("generate on split model: %v", err)
	}
}

func TestLoadSplitGGUFMissingShardErrors(t *testing.T) {
	dir := t.TempDir()
	shard1, _ := splitTinyLlamaGGUF()
	path1 := filepath.Join(dir, "tiny-split-00001-of-00002.gguf")
	if err := os.WriteFile(path1, shard1, 0o644); err != nil {
		t.Fatal(err)
	}
	// Shard 2 deliberately not written.
	if _, _, err := RunnerFromPath(path1); err == nil {
		t.Fatal("expected an error when a sibling shard is missing")
	}
}

func TestLoadSplitGGUFRejectsNonConformingFilename(t *testing.T) {
	dir := t.TempDir()
	shard1, _ := splitTinyLlamaGGUF()
	// A file that declares split.count>1 but was renamed away from the
	// "-NNNNN-of-MMMMM.gguf" convention has no discoverable siblings.
	path := filepath.Join(dir, "not-a-split-name.gguf")
	if err := os.WriteFile(path, shard1, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := RunnerFromPath(path); err == nil {
		t.Fatal("expected an error for a non-conforming split filename")
	}
}

// Out-of-core split loading is the case that matters for genuinely large
// models: every model big enough to want demand paging ships sharded, and the
// merging path would materialise all of it in anonymous memory first.
func TestOutOfCoreSplitGGUFLoadsWithoutMerging(t *testing.T) {
	dir := t.TempDir()
	shard1, shard2 := splitTinyLlamaGGUF()
	path1 := filepath.Join(dir, "tiny-split-00001-of-00002.gguf")
	path2 := filepath.Join(dir, "tiny-split-00002-of-00002.gguf")
	if err := os.WriteFile(path1, shard1, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path2, shard2, 0o644); err != nil {
		t.Fatal(err)
	}

	// Open through a non-primary shard; the already parsed header must be
	// reused without losing the tokenizer metadata stored in shard one.
	r, info, err := RunnerFromPathWithOptions(path2, LoadOptions{OutOfCore: true})
	if err != nil {
		t.Fatalf("out-of-core split load: %v", err)
	}
	defer r.Close()

	if !info.OutOfCore {
		t.Fatal("LoadInfo.OutOfCore = false; the split path silently fell back to merging")
	}
	if len(r.GGUF().Tensors) != 12 {
		t.Fatalf("tensor count = %d, want 12 across both shards", len(r.GGUF().Tensors))
	}
	// Every tensor must resolve through its own shard view rather than a
	// merged buffer — that is the property that keeps the model off the heap.
	for _, tensor := range r.GGUF().Tensors {
		if tensor.Shard == nil {
			t.Fatalf("tensor %s has no shard view; it was merged into memory", tensor.Name)
		}
	}
	// Two distinct shard mappings must be retained, and both must still be
	// open — the weights alias them for the Runner's whole lifetime.
	if got := len(r.extraMappedFiles); got != 2 {
		t.Fatalf("retained shard mappings = %d, want 2", got)
	}

	// The model has to actually run: a wrong per-shard offset rebase would
	// still load and only show up as garbage here.
	opts := DefaultGenerationOptions()
	opts.MaxTokens = 3
	opts.SystemPrompt = ""
	opts.Sampler.Temperature = 0
	opts.Sampler.TopK = 1
	if _, err := r.Generate("a b c", opts); err != nil {
		t.Fatalf("generate on out-of-core split model: %v", err)
	}
}

func TestSplitOutOfCoreMatchesSingleGGUF(t *testing.T) {
	single, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	defer single.Close()

	shard1, shard2 := splitTinyLlamaGGUF()
	prefix := filepath.Join(t.TempDir(), "tiny-split")
	for i, data := range [][]byte{shard1, shard2} {
		if err := os.WriteFile(splitShardPath(prefix, i+1, 2), data, 0600); err != nil {
			t.Fatal(err)
		}
	}

	logits := func(r *Runner) []float32 {
		k, v, head, kv, val := r.cacheDims()
		return Forward(r.config, r.standard, NewKVCache(r.config.NLayers, k, v, 1),
			NewDecodeBuffer(r.config, head, kv, val), 3, 0)
	}
	want := logits(single)
	for _, options := range []LoadOptions{{}, {OutOfCore: true}} {
		r, _, err := RunnerFromPathWithOptions(splitShardPath(prefix, 2, 2), options)
		if err != nil {
			t.Fatal(err)
		}
		got := logits(r)
		r.Close()
		if !options.OutOfCore {
			if !slices.Equal(got, want) {
				t.Fatalf("split logits %v differ from single-file %v", got, want)
			}
			continue
		}
		// Lazy scalar weights use a different CPU dot-product kernel.
		for i, value := range got {
			if math.Abs(float64(value-want[i])) > 1e-6 {
				t.Fatalf("out-of-core split logits %v differ from single-file %v", got, want)
			}
		}
	}
}

func TestSplitGGUFAdmitsByTotalSize(t *testing.T) {
	t.Setenv("GOPHERLLM_MODEL_MEMORY_MIB", "1")
	for _, tc := range []struct {
		name      string
		arch      string
		shardSize int64
		paged     bool
	}{
		{"aggregate exceeds budget", "llama", 600 << 10, true},
		{"mapped Metal aggregate fits", "llama", 300 << 10, false},
		{"aggregate fits until Metal merges it", "qwen2", 300 << 10, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			shard1, shard2 := splitTinyStandardGGUF(tc.arch)
			prefix := filepath.Join(t.TempDir(), "tiny-split")
			for i, data := range [][]byte{shard1, shard2} {
				path := splitShardPath(prefix, i+1, 2)
				if err := os.WriteFile(path, data, 0600); err != nil {
					t.Fatal(err)
				}
				if err := os.Truncate(path, tc.shardSize); err != nil {
					t.Fatal(err)
				}
			}

			r, info, err := RunnerFromPathWithOptions(splitShardPath(prefix, 2, 2), LoadOptions{
				UseMetal: true, PrepareQuantized: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			if info.OutOfCore != tc.paged || r.OutOfCore() != tc.paged || int64(info.FileSizeBytes) != 2*tc.shardSize || len(r.extraMappedFiles) != 2 {
				t.Fatalf("incorrect split admission: %+v, runner OutOfCore=%v, mappings=%d",
					info, r.OutOfCore(), len(r.extraMappedFiles))
			}
		})
	}
}
