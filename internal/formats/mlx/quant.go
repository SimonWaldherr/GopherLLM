// Package mlx converts MLX weight encodings into the formats used by GopherLLM.
package mlx

import (
	"encoding/binary"
	"fmt"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
)

const (
	q4BlockCols  = 32
	q4BlockBytes = 20
)

// PackQ4_1 repacks one MLX affine 4-bit row into little-endian GGUF Q4_1
// blocks. weights contains eight codes per U32 word, least-significant
// nibble first. Each group in scales and biases must have one finite
// F16, BF16, or F32 coefficient that is exactly representable in F16.
// The caller supplies a disjoint destination of cols/32*20 bytes.
func PackQ4_1(dst, weights, scales, biases []byte, cols, group int, coeffType safetensors.DType) error {
	switch group {
	case 32, 64, 128:
	default:
		return fmt.Errorf("mlx: unsupported affine group size %d", group)
	}
	if cols <= 0 || cols%group != 0 {
		return fmt.Errorf("mlx: row width %d must be a positive multiple of group size %d", cols, group)
	}
	var coeffBytes int
	switch coeffType {
	case safetensors.F16, safetensors.BF16:
		coeffBytes = 2
	case safetensors.F32:
		coeffBytes = 4
	default:
		return fmt.Errorf("mlx: unsupported affine coefficient dtype %q", coeffType)
	}
	groups := cols / group
	if want := groups * coeffBytes; len(scales) != want || len(biases) != want {
		return fmt.Errorf("mlx: scale and bias rows have %d and %d bytes, want %d each", len(scales), len(biases), want)
	}
	if len(weights) != cols/2 || len(dst) != cols/q4BlockCols*q4BlockBytes {
		return fmt.Errorf("mlx: invalid packed row sizes for %d columns: U32 %d bytes, Q4_1 %d bytes", cols, len(weights), len(dst))
	}
	for g := range groups {
		scale, ok := coefficientHalf(scales[g*coeffBytes:], coeffType)
		if !ok {
			return fmt.Errorf("mlx: %s scale in group %d is not exactly representable as finite F16", coeffType, g)
		}
		bias, ok := coefficientHalf(biases[g*coeffBytes:], coeffType)
		if !ok {
			return fmt.Errorf("mlx: %s bias in group %d is not exactly representable as finite F16", coeffType, g)
		}
		for range group / q4BlockCols {
			binary.LittleEndian.PutUint16(dst, scale)
			binary.LittleEndian.PutUint16(dst[2:], bias)
			// GGML pairs columns 16 apart. Merge two MLX words at a time.
			lo := expandNibbles(binary.LittleEndian.Uint32(weights))
			hi := expandNibbles(binary.LittleEndian.Uint32(weights[8:]))
			binary.LittleEndian.PutUint64(dst[4:], lo|hi<<4)
			lo = expandNibbles(binary.LittleEndian.Uint32(weights[4:]))
			hi = expandNibbles(binary.LittleEndian.Uint32(weights[12:]))
			binary.LittleEndian.PutUint64(dst[12:], lo|hi<<4)
			weights, dst = weights[q4BlockCols/2:], dst[q4BlockBytes:]
		}
	}
	return nil
}

// Spread eight consecutive 4-bit codes into the low nibble of each byte.
func expandNibbles(word uint32) uint64 {
	x := uint64(word)
	x = (x | x<<16) & 0x0000ffff0000ffff
	x = (x | x<<8) & 0x00ff00ff00ff00ff
	return (x | x<<4) & 0x0f0f0f0f0f0f0f0f
}

func coefficientHalf(src []byte, dtype safetensors.DType) (uint16, bool) {
	if dtype == safetensors.F16 {
		bits := binary.LittleEndian.Uint16(src)
		return bits, bits&0x7c00 != 0x7c00
	}
	var bits uint32
	if dtype == safetensors.BF16 {
		bits = uint32(binary.LittleEndian.Uint16(src)) << 16
	} else {
		bits = binary.LittleEndian.Uint32(src)
	}
	sign := uint16(bits>>16) & 0x8000
	if bits&0x7fffffff == 0 {
		return sign, true
	}
	exponent := int((bits>>23)&0xff) - 127
	fraction := bits & 0x7fffff
	switch {
	case exponent < -24 || exponent > 15:
		return 0, false
	case exponent < -14:
		// Half subnormals store an integer multiple of 2^-24.
		significand := fraction | 0x800000
		shift := uint(-exponent - 1)
		if significand&((1<<shift)-1) != 0 {
			return 0, false
		}
		return sign | uint16(significand>>shift), true
	default:
		if fraction&0x1fff != 0 {
			return 0, false
		}
		return sign | uint16(exponent+15)<<10 | uint16(fraction>>13), true
	}
}
