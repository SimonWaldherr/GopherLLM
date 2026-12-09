package engine

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

const modelMemoryMiB = 1 << 20

// hostModelMemory is the total capacity available to this process, before
// budgeting for decoding and the rest of the system. Zero means unknown.
func hostModelMemory() uint64 {
	capacity := platformModelMemory()
	if mib, err := strconv.ParseUint(strings.TrimSpace(os.Getenv("GOPHERLLM_MODEL_MEMORY_MIB")), 10, 64); err == nil && mib > 0 && mib <= math.MaxUint64/modelMemoryMiB {
		capacity = lowerMemoryLimit(capacity, mib*modelMemoryMiB)
	}
	return capacity
}

func lowerMemoryLimit(a, b uint64) uint64 {
	if a == 0 {
		return b
	}
	if b == 0 {
		return a
	}
	return min(a, b)
}

func mappedModelExceedsBudget(modelBytes int64, capacity uint64) bool {
	// Leave room for KV, activations, the Go runtime and other processes.
	// Even on a small container, reserve at most 1/4 of its whole limit.
	headroom := min(capacity/4, max(64*modelMemoryMiB, min(capacity/16, 2048*modelMemoryMiB)))
	return modelBytes > 0 && capacity != 0 && uint64(modelBytes) > capacity-headroom
}

func admitMappedModel(options LoadOptions, modelBytes int64, capacity uint64) LoadOptions {
	if !mappedModelExceedsBudget(modelBytes, capacity) {
		return options
	}
	if !options.OutOfCore && options.LogWriter != nil {
		fmt.Fprintf(options.LogWriter, "Estimated model working set (%.2f GiB) exceeds the budget for %.2f GiB of memory; using demand-paged CPU inference\n", float64(modelBytes)/(1<<30), float64(capacity)/(1<<30))
	}
	options.OutOfCore = true
	options.UseMetal = false
	options.PrepareQuantized = false
	options.Prefault = MmapPrefaultNone
	return options
}

func modelLoadBytes(modelBytes int64, options LoadOptions) int64 {
	projectorBytes := int64(len(options.VisionProjectorBytes))
	if projectorBytes == 0 && options.VisionProjectorPath != "" {
		if info, err := os.Stat(options.VisionProjectorPath); err == nil {
			projectorBytes = info.Size()
		}
	}
	return addModelBytes(modelBytes, projectorBytes)
}

// The Qwen4 resident graph reads Engram rows through the host's mmap. Only
// discount a complete table with a range bounded by the actual file layout.
func qwen4EngramBytes(gguf *GGUFFile, fileBytes int64) int64 {
	if gguf == nil || gguf.DataOffset < 0 || int64(gguf.DataOffset) >= fileBytes {
		return 0
	}
	arch, _ := gguf.GetString("general.architecture")
	if arch != qwen4Arch {
		return 0
	}
	if _, _, split := splitInfo(gguf); split {
		return 0
	}
	region := uint64(fileBytes - int64(gguf.DataOffset))
	for i, t := range gguf.Tensors {
		if t.Name != qwen4PLETableName {
			continue
		}
		size, err := compressionTensorSize(t)
		if err != nil || len(t.Dims) != 2 || t.Offset >= region || uint64(size) > region-t.Offset {
			return 0
		}
		for j, other := range gguf.Tensors {
			if i == j {
				continue
			}
			if other.Name == qwen4PLETableName {
				return 0
			}
			if other.Offset >= t.Offset+uint64(size) {
				continue
			}
			if other.Offset >= t.Offset {
				return 0
			}
			otherSize, err := compressionTensorSize(other)
			if err != nil || uint64(otherSize) > t.Offset-other.Offset {
				return 0
			}
		}
		return int64(size)
	}
	return 0
}

func addModelBytes(a, b int64) int64 {
	if b > math.MaxInt64-a {
		return math.MaxInt64
	}
	return a + b
}

// Account for the extra bytes of widened scalar matrices on ordinary loads.
// Bound each estimate by its actual file range. A malformed dimension should
// be rejected by the tensor loader, not turned into a memory estimate here.
func mappedScalarExpansion(gguf *GGUFFile, fileBytes int) int64 {
	region := fileBytes - gguf.DataOffset
	if region <= 0 {
		return 0
	}
	var extra int64
	for _, tensor := range gguf.Tensors {
		if len(tensor.Dims) < 2 || (tensor.DType != GGMLTypeF16 && tensor.DType != GGMLTypeBF16) {
			continue
		}
		if tensor.Offset >= uint64(region) {
			continue
		}
		limit := (uint64(region) - tensor.Offset) / 2
		elements := uint64(1)
		for _, dim := range tensor.Dims {
			if dim == 0 || dim > limit/elements {
				elements = 0
				break
			}
			elements *= dim
		}
		extra = addModelBytes(extra, int64(elements*2))
	}
	return extra
}

func modelWidensMappedScalars(arch string, gguf *GGUFFile) bool {
	return arch != qwen4Arch && arch != inklingArch && !hasLittleBitGGUF(gguf)
}

// pathModelBytes is a stat-only estimate for admission before mmap succeeds or
// before Metal startup calibration. The split loader checks the actual GGUF
// metadata and accounts for every shard before loading any tensors.
func pathModelBytes(path string) (int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	if _, ok := splitPathPrefix(path); ok {
		suffix := path[len(path)-len("-00000-of-00000.gguf"):]
		count, _ := strconv.Atoi(suffix[10:15])
		if count > 1 {
			if size, err := splitModelBytes(path, info.Size(), count); err == nil {
				return size, nil
			}
		}
	}
	return info.Size(), nil
}
