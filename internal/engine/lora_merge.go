package engine

import (
	"cmp"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
	"github.com/SimonWaldherr/GopherLLM/internal/outputfile"
)

// MergeLoRA applies one dense GGUF LoRA adapter to a single-file Ministral
// model. The output preserves tensor encodings. Unchanged quantization
// blocks are copied verbatim, while changed blocks use the RTN encoders.
// The result is published at a new path only after the GGUF has been verified.
func MergeLoRA(ctx context.Context, sourcePath, adapterPath, outputPath string) error {
	if err := mergeLoRA(ctx, sourcePath, adapterPath, outputPath); err != nil {
		return fmt.Errorf("merge-lora: %w", err)
	}
	return nil
}

func mergeLoRA(ctx context.Context, sourcePath, adapterPath, outputPath string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if sourcePath == "" || adapterPath == "" || outputPath == "" {
		return fmt.Errorf("base, adapter and output paths are required")
	}
	if err := outputfile.CheckNew(outputPath); err != nil {
		return err
	}
	baseMap, err := mmapfile.OpenMapped(sourcePath)
	if err != nil {
		return fmt.Errorf("open base model: %w", err)
	}
	defer baseMap.Close()
	baseData := baseMap.Bytes()
	base, err := ParseGGUFQuiet(baseData)
	if err != nil {
		return fmt.Errorf("parse base model: %w", err)
	}
	if base.Version != 2 && base.Version != 3 {
		return fmt.Errorf("unsupported base GGUF version %d", base.Version)
	}
	arch, prefix := ResolveArchitecture(base)
	fileType, _ := base.GetString("general.type")
	if (arch != "ministral" && arch != "mistral3") ||
		(fileType != "" && fileType != "model") ||
		base.GetU32(prefix+".expert_count", 0) != 0 ||
		hasLittleBitGGUF(base) || hasWeightHadamard(base) {
		return fmt.Errorf("base must be a dense Ministral text model, got architecture %q", arch)
	}
	if shard, count, ok := splitInfo(base); ok {
		return fmt.Errorf("base is shard %d/%d; a single-file GGUF is required", shard+1, count)
	}
	adapterMap, err := mmapfile.OpenMapped(adapterPath)
	if err != nil {
		return fmt.Errorf("open adapter: %w", err)
	}
	defer adapterMap.Close()
	pairs, err := parseLoRAAdapter(ctx, adapterMap.Bytes(), base)
	if err != nil {
		return fmt.Errorf("parse adapter: %w", err)
	}
	planned, ranges, err := planLoRAMerge(baseData, base, pairs)
	if err != nil {
		return err
	}

	out, err := os.CreateTemp(filepath.Dir(outputPath), "."+filepath.Base(outputPath)+".*.tmp")
	if err != nil {
		return fmt.Errorf("create temporary output: %w", err)
	}
	tempPath := out.Name()
	defer os.Remove(tempPath)
	defer out.Close()
	alignment := int(base.GetU32("general.alignment", 32))
	writer, err := NewGGUFWriter(out, base.Metadata, planned, alignment)
	if err != nil {
		return fmt.Errorf("write header: %w", err)
	}
	for i, t := range base.Tensors {
		if err := ctx.Err(); err != nil {
			return err
		}
		src := baseData[ranges[i].start:ranges[i].end]
		if err := writer.WriteTensorStream(func(dst io.Writer) error {
			if pair, edit := pairs[t.Name]; edit {
				return writeLoRAMatrix(ctx, dst, t, src, pair)
			}
			return copyTensorChunks(ctx, dst, src)
		}); err != nil {
			return fmt.Errorf("write tensor %q: %w", t.Name, err)
		}
	}
	if err := writer.Close(); err != nil {
		return fmt.Errorf("finish GGUF: %w", err)
	}
	if err := out.Sync(); err != nil {
		return fmt.Errorf("sync GGUF: %w", err)
	}
	if err := out.Close(); err != nil {
		return fmt.Errorf("close GGUF: %w", err)
	}
	mapped, err := mmapfile.OpenMapped(tempPath)
	if err != nil {
		return fmt.Errorf("reopen GGUF: %w", err)
	}
	verifyErr := verifyGGUFLayout(mapped.Bytes(), planned)
	closeErr := mapped.Close()
	if verifyErr != nil {
		return fmt.Errorf("verify GGUF: %w", verifyErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close verified GGUF: %w", closeErr)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// A hard link publishes the complete sibling file and fails atomically if
	// any process created the destination after the preflight check.
	if err := os.Link(tempPath, outputPath); err != nil {
		return fmt.Errorf("publish GGUF: %w", err)
	}
	return nil
}

type loraTensorRange struct{ start, end int }

func planLoRAMerge(raw []byte, base *GGUFFile, pairs map[string]loraPair) ([]PlannedTensor, []loraTensorRange, error) {
	planned := make([]PlannedTensor, len(base.Tensors))
	ranges := make([]loraTensorRange, len(base.Tensors))
	for i, t := range base.Tensors {
		if len(t.Dims) > 2 {
			return nil, nil, fmt.Errorf("base tensor %q is not a dense matrix or vector", t.Name)
		}
		size, err := compressionTensorSize(t)
		if err != nil {
			return nil, nil, err
		}
		if !compressionRangeValid(raw, base.DataOffset, t.Offset, size) {
			return nil, nil, fmt.Errorf("tensor %q exceeds the base file", t.Name)
		}
		if pair, edit := pairs[t.Name]; edit {
			switch t.DType {
			case GGMLTypeF32, GGMLTypeF16, GGMLTypeBF16, GGMLTypeQ4_K, GGMLTypeQ6_K:
			default:
				return nil, nil, fmt.Errorf("cannot merge tensor %q with type %s", t.Name, t.DType)
			}
			// In the streaming fallback the work area is three weight rows
			// and one row of B. Avoid overflow or excessive scratch for a
			// malformed tensor before building the export.
			if pair.a.cols > loraFloats/3 || pair.rank > loraFloats-3*pair.a.cols {
				return nil, nil, fmt.Errorf("tensor %q exceeds the LoRA row scratch budget", t.Name)
			}
		}
		planned[i] = PlannedTensor{Name: t.Name, Dims: t.Dims, DType: t.DType}
		start := base.DataOffset + int(t.Offset)
		ranges[i] = loraTensorRange{start, start + size}
	}
	ordered := slices.Clone(ranges)
	slices.SortFunc(ordered, func(a, b loraTensorRange) int { return cmp.Compare(a.start, b.start) })
	for i := 1; i < len(ordered); i++ {
		if ordered[i-1].end > ordered[i].start {
			return nil, nil, fmt.Errorf("base contains overlapping tensor data")
		}
	}
	return planned, ranges, nil
}

// Store the decoded A factor only if it fits alongside the work rows. For
// larger ranks, decode its rows from the mapping as needed.
const loraFloats = (8 << 20) / 4

func writeLoRAMatrix(ctx context.Context, dst io.Writer, t TensorInfo, src []byte, pair loraPair) error {
	cols, rows := pair.a.cols, pair.b.rows
	rowBytes, _ := t.DType.DataSize(cols)
	block := t.DType.BlockSize()
	blockSize, _ := t.DType.DataSize(block)
	layout := loraMatrixLayout{
		block:     block,
		blockSize: blockSize,
		dtype:     t.DType,
		decode:    compressRowDecoder(t.DType),
		encode:    quantizeRowFor(t.DType),
	}
	b := make([]float32, pair.rank)
	delta := make([]float32, cols)
	weights := make([]float32, cols)
	aRows := 1
	if pair.rank <= (loraFloats-2*cols-pair.rank)/cols {
		aRows = pair.rank
	}
	a := make([]float32, aRows*cols)
	if aRows == pair.rank {
		for k := range aRows {
			pair.a.decodeRow(k, a[k*cols:(k+1)*cols])
		}
	}
	result := make([]byte, rowBytes)
	dirty := make([]bool, cols/layout.block)
	for row := range rows {
		if err := ctx.Err(); err != nil {
			return err
		}
		raw := src[row*rowBytes : (row+1)*rowBytes]
		pair.b.decodeRow(row, b)
		clear(delta)
		active := false
		for k, coefficient := range b {
			if coefficient == 0 {
				continue
			}
			active = true
			ar := a[:cols]
			if aRows == pair.rank {
				ar = a[k*cols : (k+1)*cols]
			} else {
				pair.a.decodeRow(k, ar)
			}
			axpyF32(delta, coefficient, ar)
		}
		if active {
			copy(result, raw)
			if err := layout.applyRow(result, weights, delta, dirty, pair.scale); err != nil {
				return fmt.Errorf("row %d: %w", row, err)
			}
			raw = result
		}
		n, err := dst.Write(raw)
		if err != nil {
			return err
		}
		if n != len(raw) {
			return io.ErrShortWrite
		}
	}
	return nil
}

type loraMatrixLayout struct {
	block, blockSize int
	dtype            GGMLType
	decode           func([]byte, []float32)
	encode           func([]float32, int) []byte
}

func (l loraMatrixLayout) applyRow(encoded []byte, weights, delta []float32, dirty []bool, scale float32) error {
	l.decode(encoded, weights)
	clear(dirty)
	for i, change := range delta {
		old := weights[i]
		value := old + scale*change
		if !finite32(value) {
			return fmt.Errorf("non-finite weight at column %d", i)
		}
		if value != old {
			dirty[i/l.block] = true
			weights[i] = value
		}
	}
	for start := 0; start < len(dirty); {
		if !dirty[start] {
			start++
			continue
		}
		end := start + 1
		for end < len(dirty) && dirty[end] {
			end++
		}
		updated := weights[start*l.block : end*l.block]
		out := encoded[start*l.blockSize : end*l.blockSize]
		if err := l.encodeBlocks(out, updated); err != nil {
			return err
		}
		start = end
	}
	return nil
}

func (l loraMatrixLayout) encodeBlocks(out []byte, weights []float32) error {
	switch l.dtype {
	case GGMLTypeF32:
		for i, value := range weights {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(value))
		}
	case GGMLTypeF16, GGMLTypeBF16:
		for i, value := range weights {
			var bits uint16
			if l.dtype == GGMLTypeF16 {
				bits = F32ToF16(value)
				if bits&0x7c00 == 0x7c00 {
					return fmt.Errorf("FP16 weight overflow")
				}
			} else {
				f := math.Float32bits(value)
				bits = uint16((f + 0x7fff + ((f >> 16) & 1)) >> 16)
				if bits&0x7f80 == 0x7f80 {
					return fmt.Errorf("BF16 weight overflow")
				}
			}
			binary.LittleEndian.PutUint16(out[i*2:], bits)
		}
	default:
		// Avoid non-finite intermediate scales and integer rounding in
		// the RTN encoders. Ordinary model weights are far inside this range.
		for _, value := range weights {
			if value < -65504 || value > 65504 {
				return fmt.Errorf("%s weight exceeds the FP16 scale range", l.dtype)
			}
		}
		copy(out, l.encode(weights, len(weights)))
	}
	return nil
}
