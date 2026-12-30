package engine

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// ReadGGUFHeader returns a parsed header and the length of its own file.
// The mapping is closed before returning. A split file describes one shard.
func ReadGGUFHeader(path string) (*GGUFFile, int64, error) {
	m, err := OpenMmap(path)
	if err != nil {
		return nil, 0, err
	}
	defer m.Close()
	g, err := ParseGGUFQuiet(m.Bytes())
	return g, int64(m.Len()), err
}

// GGUFReportOptions controls the optional parts of a header report.
// TensorFilter matches a case-insensitive substring. Offset and Limit page
// the matching tensors in descending size order (default 20, maximum 500).
// Set ContextTokens to request a KV cache estimate, or Compare to include
// changes from this header to another one.
type GGUFReportOptions struct {
	TensorFilter  string
	Offset, Limit int
	ContextTokens int
	Compare       *GGUFFile
}

// GGUFReport combines the original model analysis with a storage breakdown.
// Layout is absent for virtual models without a single backing file.
// Only the tensor list is filtered. Totals describe the entire input header.
type GGUFReport struct {
	Summary       *Analysis          `json:"summary"`
	Layout        *GGUFLayout        `json:"layout,omitempty"`
	MetadataCount int                `json:"metadata_count"`
	TensorCount   int                `json:"tensor_count"`
	Components    []GGUFStorageGroup `json:"components"`
	Blocks        []GGUFStorageGroup `json:"blocks"`
	Matches       int                `json:"matches"`
	Offset        int                `json:"offset"`
	Tensors       []GGUFTensorDetail `json:"tensors"`
	KV            *GGUFKVEstimate    `json:"kv,omitempty"`
	Comparison    *GGUFComparison    `json:"comparison,omitempty"`
}

// GGUFStorageGroup totals known payload sizes by component or block prefix.
// Components are inferred from conventional GGUF tensor names.
type GGUFStorageGroup struct {
	Name         string   `json:"name"`
	Tensors      int      `json:"tensors"`
	Bytes        int64    `json:"bytes"`
	UnknownSizes int      `json:"unknown_sizes,omitempty"`
	Types        []string `json:"types"`
}

// GGUFTensorDetail uses GGUF dimension order and a data-relative offset.
// Bytes is nil if the encoding or dimensions cannot be sized reliably.
type GGUFTensorDetail struct {
	Name     string   `json:"name"`
	Type     string   `json:"type"`
	Dims     []uint64 `json:"dims"`
	Offset   uint64   `json:"offset"`
	Elements int64    `json:"elements"`
	Bytes    *int64   `json:"bytes"`
}

// BuildGGUFReport inspects an already parsed header without reading any
// weights. Pass the original file length, or -1 for a virtual model.
// tok is optional, as in AnalyzeGGUF.
func BuildGGUFReport(g *GGUFFile, tok *Tokenizer, fileBytes int64, opts GGUFReportOptions) (*GGUFReport, error) {
	if g == nil || fileBytes < -1 {
		return nil, fmt.Errorf("invalid GGUF header or file length")
	}
	if opts.Offset < 0 || opts.Limit < 0 || opts.Limit > 500 {
		return nil, fmt.Errorf("tensor offset must be nonnegative and limit must be at most 500")
	}
	if opts.Limit == 0 {
		opts.Limit = 20
	}
	r := &GGUFReport{
		MetadataCount: len(g.Metadata), TensorCount: len(g.Tensors), Offset: opts.Offset,
	}
	if opts.ContextTokens != 0 {
		kv, err := EstimateGGUFKV(g, opts.ContextTokens)
		if err != nil {
			return nil, err
		}
		r.KV = &kv
	}
	if fileBytes >= 0 {
		layout := CheckGGUFLayout(g, fileBytes)
		r.Layout = &layout
	}
	r.Summary = AnalyzeGGUF(g, tok)
	// JSON cannot represent nonfinite metadata. Keep the rest of the
	// report available for diagnosing damaged files.
	if !finite32(r.Summary.RopeTheta) {
		r.Summary.RopeTheta = 0
		if r.Layout != nil {
			r.Layout.issue("warning", "invalid_rope", "", "nonfinite RoPE frequency reported as zero")
		}
	}
	if opts.Compare != nil {
		diff := CompareGGUF(g, opts.Compare)
		r.Comparison = &diff
	}
	r.collectTensors(g.Tensors, opts)
	return r, nil
}

func (group *GGUFStorageGroup) add(dtype string, n int64, known bool) {
	group.Tensors++
	if known && n <= math.MaxInt64-group.Bytes {
		group.Bytes += n
	} else {
		group.UnknownSizes++
	}
	if !slices.Contains(group.Types, dtype) {
		group.Types = append(group.Types, dtype)
		slices.Sort(group.Types)
	}
}

// Use a sparse map keyed by the actual block number, never an allocation
// sized by a number parsed from an untrusted tensor name.
func (r *GGUFReport) collectTensors(tensors []TensorInfo, opts GGUFReportOptions) {
	components := make(map[string]*GGUFStorageGroup)
	blocks := make(map[int]*GGUFStorageGroup)
	type match struct {
		index int
		bytes int64
	}
	filter := strings.ToLower(opts.TensorFilter)
	matches := make([]match, 0, len(tensors))
	for i, t := range tensors {
		_, size, known := ggufTensorSize(t)
		dtype := t.DType.String()
		component := ggufComponent(t.Name)
		if components[component] == nil {
			components[component] = &GGUFStorageGroup{Name: component}
		}
		components[component].add(dtype, size, known)
		index := ggufBlock(t.Name)
		if blocks[index] == nil {
			name := "global"
			if index >= 0 {
				name = "blk." + strconv.Itoa(index)
			}
			blocks[index] = &GGUFStorageGroup{Name: name}
		}
		blocks[index].add(dtype, size, known)
		if filter == "" || strings.Contains(strings.ToLower(t.Name), filter) {
			matches = append(matches, match{i, size})
		}
	}
	for _, group := range components {
		r.Components = append(r.Components, *group)
	}
	sort.Slice(r.Components, func(i, j int) bool {
		a, b := r.Components[i], r.Components[j]
		if a.Bytes != b.Bytes {
			return a.Bytes > b.Bytes
		}
		return a.Name < b.Name
	})
	indices := make([]int, 0, len(blocks))
	for i := range blocks {
		indices = append(indices, i)
	}
	slices.Sort(indices)
	for _, i := range indices {
		r.Blocks = append(r.Blocks, *blocks[i])
	}

	sort.Slice(matches, func(i, j int) bool {
		a, b := matches[i], matches[j]
		if a.bytes != b.bytes {
			return a.bytes > b.bytes
		}
		x, y := tensors[a.index], tensors[b.index]
		if x.Name != y.Name {
			return x.Name < y.Name
		}
		return a.index < b.index
	})
	r.Matches = len(matches)
	matches = matches[min(opts.Offset, len(matches)):]
	matches = matches[:min(opts.Limit, len(matches))]
	r.Tensors = make([]GGUFTensorDetail, len(matches))
	for i, m := range matches {
		t := tensors[m.index]
		elements, n, known := ggufTensorSize(t)
		detail := GGUFTensorDetail{Name: t.Name, Type: t.DType.String(), Dims: t.Dims, Offset: t.Offset, Elements: elements}
		if known {
			detail.Bytes = &n
		}
		r.Tensors[i] = detail
	}
}

func ggufBlock(name string) int {
	suffix, ok := strings.CutPrefix(name, "blk.")
	if !ok {
		return -1
	}
	id, _, ok := strings.Cut(suffix, ".")
	n, err := strconv.ParseUint(id, 10, 31)
	if !ok || err != nil {
		return -1
	}
	return int(n)
}

func ggufComponent(name string) string {
	switch {
	case strings.Contains(name, "norm"):
		return "Normalization"
	case strings.HasPrefix(name, "token_embd."), strings.HasPrefix(name, "position_embd."), strings.HasPrefix(name, "token_types."):
		return "Embeddings"
	case strings.HasPrefix(name, "output."):
		return "Output"
	case strings.Contains(name, ".attn_"):
		return "Attention"
	case strings.Contains(name, ".ffn_"):
		return "Feed-forward"
	case strings.Contains(name, ".ssm_"):
		return "State space"
	default:
		return "Other"
	}
}
