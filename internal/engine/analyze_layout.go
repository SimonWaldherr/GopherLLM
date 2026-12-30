package engine

import (
	"fmt"
	"math"
	"sort"
)

// GGUFLayout accounts for a single physical file, including its aligned
// header. When Complete is true, the five byte counts after FileBytes sum
// to FileBytes. Otherwise TensorBytes includes only sizes we could compute
// and padding, gaps and trailing data are not inferred.
type GGUFLayout struct {
	FileBytes     int64             `json:"file_bytes"`
	HeaderBytes   int64             `json:"header_bytes"`
	TensorBytes   int64             `json:"tensor_bytes"`
	PaddingBytes  int64             `json:"padding_bytes"`
	GapBytes      int64             `json:"gap_bytes"`
	TrailingBytes int64             `json:"trailing_bytes"`
	Alignment     uint32            `json:"alignment"`
	SplitIndex    uint32            `json:"split_index"` // zero-based
	SplitCount    uint32            `json:"split_count"`
	Complete      bool              `json:"complete"`
	Errors        int               `json:"errors"`
	Warnings      int               `json:"warnings"`
	Issues        []GGUFLayoutIssue `json:"issues"`
}

// GGUFLayoutIssue describes a structural error or a warning about a layout
// that requires closer inspection. File-level issues omit Tensor.
type GGUFLayoutIssue struct {
	Severity string `json:"severity"`
	Code     string `json:"code"`
	Tensor   string `json:"tensor,omitempty"`
	Message  string `json:"message"`
}

// GGMLType.DataSize assumes a valid element count and can truncate partial
// blocks. Ask it for one block, then check row width and multiply in int64.
func ggufTensorSize(t TensorInfo) (elements, bytes int64, ok bool) {
	if len(t.Dims) == 0 || len(t.Dims) > 16 {
		return 0, 0, false
	}
	elements = 1
	for _, d := range t.Dims {
		if d == 0 || d > uint64(math.MaxInt64/elements) {
			return 0, 0, false
		}
		elements *= int64(d)
	}
	block := t.DType.BlockSize()
	size, known := t.DType.DataSize(block)
	if !known || size <= 0 || t.DType == mlxAffine8 || t.Dims[0]%uint64(block) != 0 {
		return elements, 0, false
	}
	blocks := elements / int64(block)
	if blocks > math.MaxInt64/int64(size) {
		return elements, 0, false
	}
	return elements, blocks * int64(size), true
}

const ggufLayoutIssueLimit = 64

func (l *GGUFLayout) issue(severity, code, name, format string, args ...any) {
	if severity == "error" {
		l.Errors++
	} else {
		l.Warnings++
	}
	if len(l.Issues) < ggufLayoutIssueLimit {
		l.Issues = append(l.Issues, GGUFLayoutIssue{severity, code, name, fmt.Sprintf(format, args...)})
	}
}

// Unlike the loader's tolerant AsU32, a layout diagnostic must not turn
// negative or oversized metadata into valid positions by truncation.
func (l *GGUFLayout) readU32(g *GGUFFile, key string, fallback uint32) uint32 {
	v, present := g.Metadata[key]
	if !present {
		return fallback
	}
	n, ok := v.AsU32()
	switch x := v.Value.(type) {
	case int8, int16, int32:
		ok = int32(n) >= 0
	case int64:
		ok = x == int64(n)
	case uint64:
		ok = x == uint64(n)
	}
	if !ok {
		l.issue("error", "invalid_metadata", "", "%s must be an unsigned 32-bit integer", key)
		return fallback
	}
	return n
}

// CheckGGUFLayout checks a parsed header against the actual file length
// without reading tensor values or opening sibling files. Errors and Warnings
// count all findings, while Issues records at most the first 64.
func CheckGGUFLayout(g *GGUFFile, fileBytes int64) GGUFLayout {
	l := GGUFLayout{FileBytes: fileBytes, Issues: []GGUFLayoutIssue{}}
	if g == nil || fileBytes < 0 || g.DataOffset < 0 {
		l.issue("error", "invalid_header", "", "missing header or negative file size or data offset")
		return l
	}
	l.HeaderBytes = int64(g.DataOffset)
	// This parser uses the 64-bit counts and string lengths of GGUF v2/v3.
	// Never certify a different version because it happened to parse.
	if g.Version != 2 && g.Version != 3 {
		l.issue("error", "unsupported_version", "", "cannot verify GGUF version %d", g.Version)
	}
	l.Alignment = l.readU32(g, "general.alignment", 32)
	if l.Alignment == 0 {
		l.issue("error", "invalid_alignment", "", "general.alignment must be a positive integer")
		l.Alignment = 32 // match the parser's fallback
	}
	l.SplitIndex = l.readU32(g, "split.no", 0)
	l.SplitCount = l.readU32(g, "split.count", 1)
	if l.SplitIndex >= l.SplitCount {
		l.issue("error", "invalid_split", "", "split.no %d is out of range for split.count %d", l.SplitIndex, l.SplitCount)
	} else if _, ok := g.Metadata["split.no"]; l.SplitCount > 1 && !ok {
		l.issue("warning", "missing_split_index", "", "shard lacks split.no")
	}
	if l.HeaderBytes > fileBytes {
		l.issue("error", "truncated_header", "", "data begins at byte %d beyond file length %d", l.HeaderBytes, fileBytes)
		return l
	}
	alignment := int64(l.Alignment)
	if l.HeaderBytes%alignment != 0 {
		l.issue("error", "header_alignment", "", "data offset %d is not aligned to %d bytes", l.HeaderBytes, alignment)
	}

	type span struct {
		start, end int64
		name       string
	}
	spans := make([]span, 0, len(g.Tensors))
	seen := make(map[string]bool, len(g.Tensors))
	payload := fileBytes - l.HeaderBytes
	merged := false
	for _, t := range g.Tensors {
		if t.Name == "" {
			l.issue("error", "empty_name", "", "tensor has no name")
		} else if seen[t.Name] {
			l.issue("error", "duplicate_name", t.Name, "duplicate tensor name")
		}
		seen[t.Name] = true
		n, size, ok := ggufTensorSize(t)
		if !ok {
			block := t.DType.BlockSize()
			_, known := t.DType.DataSize(block)
			switch {
			case n == 0:
				l.issue("error", "invalid_dimensions", t.Name, "invalid dimensions or element count overflow")
			case !known || t.DType == mlxAffine8:
				l.issue("warning", "unknown_type", t.Name, "unsupported tensor encoding, byte size unknown")
			case t.Dims[0]%uint64(block) != 0:
				l.issue("error", "block_width", t.Name, "row width %d is not divisible by %s block size %d", t.Dims[0], t.DType, block)
			default:
				l.issue("error", "size_overflow", t.Name, "tensor byte size exceeds int64")
			}
		}
		if size > math.MaxInt64-l.TensorBytes {
			l.issue("error", "total_overflow", t.Name, "total tensor byte size exceeds int64")
		} else {
			l.TensorBytes += size
		}
		if t.Shard != nil {
			// A Runner may have assembled a virtual header. Offsets in two
			// different mapped files cannot be compared to each other.
			if !merged {
				l.issue("warning", "merged_shards", "", "check each shard separately for layout diagnostics")
				merged = true
			}
			continue
		}
		if t.Offset%uint64(alignment) != 0 {
			l.issue("error", "tensor_alignment", t.Name, "relative offset %d is not aligned to %d bytes", t.Offset, alignment)
		}
		if t.Offset >= uint64(payload) || size > payload-int64(t.Offset) {
			l.issue("error", "out_of_bounds", t.Name, "offset %d and size %d exceed the %d-byte data section", t.Offset, size, payload)
		} else if ok {
			spans = append(spans, span{int64(t.Offset), int64(t.Offset) + size, t.Name})
		}
	}

	// Keep the furthest end, since one long tensor may cover several
	// shorter ones. Sort a copy so callers keep the original header order.
	sort.SliceStable(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
	var prev span
	var padding, gaps int64
	for _, s := range spans {
		if s.start < prev.end {
			l.issue("error", "overlap", s.name, "overlaps tensor %.128q ending at relative offset %d", prev.name, prev.end)
		} else {
			pad := (alignment - prev.end%alignment) % alignment
			padding += pad
			gaps += s.start - prev.end - pad
		}
		if s.end > prev.end {
			prev = s
		}
	}
	if l.Errors == 0 && len(spans) == len(g.Tensors) {
		// GGUF writers may omit final alignment padding. Only bytes
		// beyond the next alignment boundary are necessarily extra.
		tail := payload - prev.end
		pad := min(tail, (alignment-prev.end%alignment)%alignment)
		l.Complete = true
		l.PaddingBytes = padding + pad
		l.GapBytes = gaps
		l.TrailingBytes = tail - pad
		if gaps > 0 {
			l.issue("warning", "gap", "", "%d unreferenced bytes before or between tensors", gaps)
		}
		if l.TrailingBytes > 0 {
			l.issue("warning", "trailing_data", "", "%d unreferenced bytes after final alignment", l.TrailingBytes)
		}
	}
	return l
}
