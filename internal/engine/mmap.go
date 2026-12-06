package engine

import (
	"fmt"
	"io"
	"os"

	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

// MmapFile exposes a model file as one immutable byte slice, memory-mapped
// where the platform allows so multi-gigabyte weights are paged in on demand
// rather than copied. It must stay open for the Runner's lifetime.
type MmapFile = mmapfile.File

// OpenMmap opens path through the platform's read-only file-mapping backend.
// If mapping is unavailable for a specific file, it falls back to a read copy.
func OpenMmap(path string) (*MmapFile, error) {
	return mmapfile.Open(path)
}

func openModelMapping(path string, outOfCore bool) (*MmapFile, error) {
	mapped, err := mmapfile.OpenMapped(path)
	if err == nil {
		return mapped, nil
	}
	if outOfCore {
		return nil, fmt.Errorf("out-of-core loading requires an OS memory map: %w", err)
	}
	if size, statErr := pathModelBytes(path); statErr == nil && mappedModelExceedsBudget(size, hostModelMemory()) {
		return nil, fmt.Errorf("model exceeds the memory budget and requires an OS memory map: %w", err)
	}
	if qwen4NeedsMappedModel(path) {
		return nil, fmt.Errorf("Qwen4 requires mapped weights: %w", err)
	}
	return OpenMmap(path)
}

// Inspect the GGUF header after a failed mmap, before the generic fallback
// could read a Qwen4 shard into the Go heap. Only the first shard declares
// the architecture.
func qwen4NeedsMappedModel(path string) bool {
	readHeader := func(path string) *GGUFFile {
		file, err := os.Open(path)
		if err != nil {
			return nil
		}
		defer file.Close()
		data, err := io.ReadAll(io.LimitReader(file, 16<<20))
		if err != nil {
			return nil
		}
		header, _ := ParseGGUFQuiet(data)
		return header
	}
	header := readHeader(path)
	if header == nil {
		return false
	}
	if no, count, ok := splitInfo(header); ok && no != 0 && count <= 99999 {
		if prefix, ok := splitPathPrefix(path); ok {
			header = readHeader(splitShardPath(prefix, 1, count))
		}
	}
	if header == nil {
		return false
	}
	arch, _ := header.GetString("general.architecture")
	return arch == qwen4Arch
}

type mmapByteRange struct {
	start int
	end   int
}

func prefaultPages(data []byte) {
	mmapfile.PrefaultPages(data, numThreads())
}

func prefaultRanges(data []byte, ranges []mmapByteRange) {
	mmapfile.PrefaultRanges(data, toInternalMmapRanges(ranges), numThreads())
}

func normalizeMmapRanges(dataLen int, ranges []mmapByteRange) []mmapByteRange {
	normalized := mmapfile.NormalizeRanges(dataLen, toInternalMmapRanges(ranges))
	out := make([]mmapByteRange, len(normalized))
	for i, r := range normalized {
		out[i] = mmapByteRange{start: r.Start, end: r.End}
	}
	return out
}

func toInternalMmapRanges(ranges []mmapByteRange) []mmapfile.ByteRange {
	out := make([]mmapfile.ByteRange, len(ranges))
	for i, r := range ranges {
		out[i] = mmapfile.ByteRange{Start: r.start, End: r.end}
	}
	return out
}
