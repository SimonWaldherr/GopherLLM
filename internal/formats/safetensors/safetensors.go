// Package safetensors reads dense tensors from the safetensors container
// format. It is independent of GopherLLM's model runtime so model-specific
// loaders can share the same parser without depending on the root package.
package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"

	"github.com/SimonWaldherr/GopherLLM/internal/numeric"
)

// This file parses the safetensors container format: an 8-byte little-endian
// header length, that many bytes of JSON describing every tensor (dtype,
// shape, and a [begin,end) byte range within the data section), then the raw
// tensor data itself starting immediately after the header. Unlike GGUF,
// quantization is outside the format. A checkpoint may use dense integer
// tensors to store packed weights. Shapes are already in the row-major
// [outermost..innermost] order callers expect, needing no dims[0]/dims[1]
// swap the way GGUF's tensor metadata does.
//
// Written for loading official (non-GGUF) Hugging Face / Mistral model
// releases such as mistralai/Voxtral-Mini-4B-Realtime-2602's
// consolidated.safetensors, where GopherLLM's own GGUF-first pipeline has no
// applicable file to load.

// DType identifies the stored numeric representation of a tensor.
type DType string

const (
	F32  DType = "F32"
	F16  DType = "F16"
	BF16 DType = "BF16"
	I8   DType = "I8"
	U32  DType = "U32"
)

// SafetensorsTensorInfo is one tensor's entry in the safetensors header.
type SafetensorsTensorInfo struct {
	DType DType
	Shape []int
	Begin int // byte offset within the data section (after the header)
	End   int
	Numel int
}

// SafetensorsFile is a parsed safetensors container. Data is the raw file
// bytes (typically mmap-backed); tensor bytes are Data[DataOffset+Begin :
// DataOffset+End].
type SafetensorsFile struct {
	Tensors    map[string]SafetensorsTensorInfo
	DataOffset int
	Data       []byte
}

// ParseSafetensors reads a safetensors container's header and indexes every
// tensor's location, without copying or decoding tensor data.
func Parse(data []byte) (*SafetensorsFile, error) {
	if len(data) < 8 {
		return nil, fmt.Errorf("safetensors: file too short for header length")
	}
	headerLen := binary.LittleEndian.Uint64(data[:8])
	if headerLen == 0 || headerLen > uint64(len(data))-8 {
		return nil, fmt.Errorf("safetensors: invalid header length %d", headerLen)
	}
	dataOffset := 8 + int(headerLen)
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data[8:dataOffset], &raw); err != nil {
		return nil, fmt.Errorf("safetensors: parsing header: %w", err)
	}
	tensors := make(map[string]SafetensorsTensorInfo, len(raw))
	for name, msg := range raw {
		if name == "__metadata__" {
			continue
		}
		var entry struct {
			DType       DType `json:"dtype"`
			Shape       []int `json:"shape"`
			DataOffsets []int `json:"data_offsets"`
		}
		if err := json.Unmarshal(msg, &entry); err != nil {
			return nil, fmt.Errorf("safetensors: tensor %s: %w", name, err)
		}
		if len(entry.DataOffsets) != 2 || entry.DataOffsets[0] < 0 ||
			entry.DataOffsets[0] > entry.DataOffsets[1] || entry.DataOffsets[1] > len(data)-dataOffset {
			return nil, fmt.Errorf("safetensors: tensor %s byte range out of bounds", name)
		}
		numel := 1
		for _, d := range entry.Shape {
			if d < 0 || d != 0 && numel > math.MaxInt/d {
				return nil, fmt.Errorf("safetensors: tensor %s has invalid shape %v", name, entry.Shape)
			}
			numel *= d
		}
		tensors[name] = SafetensorsTensorInfo{
			DType: entry.DType, Shape: entry.Shape,
			Begin: entry.DataOffsets[0], End: entry.DataOffsets[1], Numel: numel,
		}
	}
	return &SafetensorsFile{Tensors: tensors, DataOffset: dataOffset, Data: data}, nil
}

// Bytes borrows a tensor's encoded data for the lifetime of the input mapping.
func (s *SafetensorsFile) Bytes(name string) ([]byte, error) {
	info, ok := s.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("safetensors: missing tensor %s", name)
	}
	if s.DataOffset < 0 || s.DataOffset > len(s.Data) ||
		info.Begin < 0 || info.Begin > info.End || info.End > len(s.Data)-s.DataOffset {
		return nil, fmt.Errorf("safetensors: tensor %s byte range [%d,%d) out of bounds", name, info.Begin, info.End)
	}
	width := 0
	switch info.DType {
	case F32, U32:
		width = 4
	case F16, BF16:
		width = 2
	case I8:
		width = 1
	}
	size := info.End - info.Begin
	if width != 0 && (size%width != 0 || size/width != info.Numel) {
		return nil, fmt.Errorf("safetensors: tensor %s has %d bytes for %d %s elements", name, size, info.Numel, info.DType)
	}
	return s.Data[s.DataOffset+info.Begin : s.DataOffset+info.End : s.DataOffset+info.End], nil
}

// F32 decodes a floating-point tensor to float32.
func (s *SafetensorsFile) F32(name string) ([]float32, error) {
	raw, err := s.Bytes(name)
	if err != nil {
		return nil, err
	}
	info := s.Tensors[name]
	switch info.DType {
	case F32, F16, BF16:
	default:
		return nil, fmt.Errorf("safetensors: tensor %s has unsupported dtype %s", name, info.DType)
	}
	out := make([]float32, info.Numel)
	switch info.DType {
	case F32:
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
	case F16:
		for i := range out {
			out[i] = numeric.F16ToF32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	case BF16:
		for i := range out {
			// bfloat16 is exactly the top 16 bits of a float32 (same sign/
			// exponent width, a truncated mantissa), so widening is a shift,
			// not a bit-pattern remap the way IEEE float16 needs.
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16)
		}
	}
	return out, nil
}
