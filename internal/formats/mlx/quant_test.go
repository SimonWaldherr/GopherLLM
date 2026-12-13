package mlx

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
	"github.com/SimonWaldherr/GopherLLM/internal/numeric"
)

func TestPackQ4_1Golden(t *testing.T) {
	weights := []byte{0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01}
	want := []byte{0x00, 0x38, 0x00, 0xbc, 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f}
	for _, input := range []struct {
		dtype       safetensors.DType
		scale, bias []byte
	}{
		{safetensors.F16, []byte{0x00, 0x38}, []byte{0x00, 0xbc}},
		{safetensors.BF16, []byte{0x00, 0x3f}, []byte{0x80, 0xbf}},
		{safetensors.F32, []byte{0x00, 0x00, 0x00, 0x3f}, []byte{0x00, 0x00, 0x80, 0xbf}},
	} {
		dst := make([]byte, len(want))
		if err := PackQ4_1(dst, weights, input.scale, input.bias, 32, 32, input.dtype); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(dst, want) {
			t.Fatalf("%s: got %x, want %x", input.dtype, dst, want)
		}
	}
}

func TestPackQ4_1AffineParity(t *testing.T) {
	for _, group := range []int{32, 64, 128} {
		t.Run(fmt.Sprint(group), func(t *testing.T) {
			cols := 2 * group
			weights, dst := make([]byte, cols/2), make([]byte, cols/32*20)
			rng := rand.New(rand.NewSource(2318))
			for i := 0; i < len(weights); i += 4 {
				binary.LittleEndian.PutUint32(weights[i:], rng.Uint32())
			}
			scales := []byte{0x00, 0x38, 0x00, 0xb4} // 0.5, -0.25
			biases := []byte{0x00, 0xbc, 0x00, 0x40} // -1, 2
			if err := PackQ4_1(dst, weights, scales, biases, cols, group, safetensors.F16); err != nil {
				t.Fatal(err)
			}
			scaleValues, biasValues := [2]float32{0.5, -0.25}, [2]float32{-1, 2}
			for col := range cols {
				word := binary.LittleEndian.Uint32(weights[col/8*4:])
				inCode := word >> ((col % 8) * 4) & 15
				want := scaleValues[col/group]*float32(inCode) + biasValues[col/group]

				block := dst[col/32*20:]
				code := block[4+col%16]
				if col%32 < 16 {
					code &= 15
				} else {
					code >>= 4
				}
				d := numeric.F16ToF32(binary.LittleEndian.Uint16(block))
				m := numeric.F16ToF32(binary.LittleEndian.Uint16(block[2:]))
				if got := d*float32(code) + m; got != want {
					t.Fatalf("column %d: got %g, want %g", col, got, want)
				}
			}
		})
	}
}

func TestCoefficientHalfExact(t *testing.T) {
	// Derive the reference from every finite binary16 value. Compare all
	// bfloat16 values, including those outside the binary16 grid or range.
	finite := make(map[uint32]uint16)
	for h := range 1 << 16 {
		if h&0x7c00 == 0x7c00 {
			continue
		}
		bits := math.Float32bits(numeric.F16ToF32(uint16(h)))
		finite[bits] = uint16(h)
		var raw [4]byte
		binary.LittleEndian.PutUint32(raw[:], bits)
		if got, ok := coefficientHalf(raw[:], safetensors.F32); !ok || got != uint16(h) {
			t.Fatalf("F32 0x%08x: got 0x%04x/%t, want 0x%04x", bits, got, ok, h)
		}
	}
	for bf := range 1 << 16 {
		want, representable := finite[uint32(bf)<<16]
		var raw [2]byte
		binary.LittleEndian.PutUint16(raw[:], uint16(bf))
		if got, ok := coefficientHalf(raw[:], safetensors.BF16); ok != representable || (ok && got != want) {
			t.Fatalf("BF16 0x%04x: got 0x%04x/%t, want 0x%04x/%t", bf, got, ok, want, representable)
		}
	}
}

func TestPackQ4_1RejectsMalformedRows(t *testing.T) {
	for _, tc := range []struct {
		name         string
		cols, group  int
		weights, dst int
		dtype        safetensors.DType
		scale, bias  []byte
	}{
		{"group", 32, 16, 16, 20, safetensors.F16, []byte{0, 0}, []byte{0, 0}},
		{"columns", 96, 64, 48, 60, safetensors.F16, []byte{0, 0}, []byte{0, 0}},
		{"weight size", 32, 32, 15, 20, safetensors.F16, []byte{0, 0}, []byte{0, 0}},
		{"destination size", 32, 32, 16, 19, safetensors.F16, []byte{0, 0}, []byte{0, 0}},
		{"coefficient size", 32, 32, 16, 20, safetensors.F16, []byte{0, 0}, nil},
		{"coefficient dtype", 32, 32, 16, 20, safetensors.U32, []byte{0, 0}, []byte{0, 0}},
		{"F16 infinity", 32, 32, 16, 20, safetensors.F16, []byte{0, 0x7c}, []byte{0, 0}},
		{"F16 NaN", 32, 32, 16, 20, safetensors.F16, []byte{0, 0}, []byte{1, 0x7c}},
		{"BF16 inexact subnormal", 32, 32, 16, 20, safetensors.BF16, []byte{0xc0, 0x33}, []byte{0, 0}},
		{"F32 inexact normal", 32, 32, 16, 20, safetensors.F32, []byte{0, 0, 0, 0}, []byte{1, 0, 0x80, 0x3f}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := PackQ4_1(make([]byte, tc.dst), make([]byte, tc.weights), tc.scale, tc.bias, tc.cols, tc.group, tc.dtype); err == nil {
				t.Fatal("accepted malformed row")
			}
		})
	}
}

func BenchmarkPackQ4_1(b *testing.B) {
	const group = 64
	for _, cols := range []int{4096, 5120, 14336, 32768} {
		b.Run(fmt.Sprint(cols), func(b *testing.B) {
			weights := make([]byte, cols/2)
			rand.New(rand.NewSource(42)).Read(weights)
			scales := bytes.Repeat([]byte{0x80, 0x3c}, cols/group)
			biases := bytes.Repeat([]byte{0x00, 0xbe}, cols/group)
			dst := make([]byte, cols/q4BlockCols*q4BlockBytes)
			b.SetBytes(int64(len(dst)))
			for b.Loop() {
				if err := PackQ4_1(dst, weights, scales, biases, cols, group, safetensors.BF16); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
