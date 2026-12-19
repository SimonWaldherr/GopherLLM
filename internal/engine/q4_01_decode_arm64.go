//go:build arm64

package engine

import (
	"encoding/binary"
	"math"
)

// Keep the block-at-a-time path if the CPU lacks SDOT or if either kernel
// disagrees with the portable reduction on this machine.
var q4_01DecodeAsmOK = hasDotProd && validateQ4_01DecodeAsm()

//go:noescape
func q4_0RowDecodeAsm(row *byte, q8 *int8, scales, sums *float32, blocks int) float32

//go:noescape
func q4_1RowDecodeAsm(row *byte, q8 *int8, scales, sums *float32, blocks int) float32

func q4_01RowDecode(typ GGMLType, row []byte, q8 []int8, scales, sums []float32, blocks int) float32 {
	if blocks <= 0 {
		return 0
	}
	stride := 144
	if typ == GGMLTypeQ4_1 {
		stride = 160
	} else if typ != GGMLTypeQ4_0 {
		panic("gopherllm: invalid legacy Q4 decode type")
	}
	// Divide before comparing so a malformed block count cannot overflow.
	if blocks > len(row)/stride || blocks > len(q8)/256 || blocks > len(scales) || blocks > len(sums)/8 {
		panic("gopherllm: short legacy Q4 decode buffers")
	}
	if typ == GGMLTypeQ4_0 {
		return q4_0RowDecodeAsm(&row[0], &q8[0], &scales[0], &sums[0], blocks)
	}
	return q4_1RowDecodeAsm(&row[0], &q8[0], &scales[0], &sums[0], blocks)
}

func validateQ4_01DecodeAsm() bool {
	const blocks = 3
	var q8 [blocks * 256]int8
	var sums [blocks * 8]float32
	scales := [...]float32{0.013, 0.027, 0.019}
	for i := range q8 {
		q8[i] = int8(i*17 + i/256*13)
	}
	for i := range sums {
		sums[i] = float32(i%13-6) * 0.117
	}
	// The row kernels widen half scales directly. Include signed zero and
	// subnormals in the comparison with the portable conversion table.
	halves := [...]uint16{0x8000, 0x3461, 0xb555, 1, 0x03ff, 0xb923, 0x0400, 0x2ccc}
	for _, typ := range []GGMLType{GGMLTypeQ4_0, GGMLTypeQ4_1} {
		stride, reference := 18, q4_0DotQ8KRowPortable
		if typ == GGMLTypeQ4_1 {
			stride, reference = 20, q4_1DotQ8KRowPortable
		}
		row := q8kSelfCheckBytes(blocks*8*stride, 37, 11)
		for i := range blocks * 8 {
			binary.LittleEndian.PutUint16(row[i*stride:], halves[i%8])
			if typ == GGMLTypeQ4_1 {
				binary.LittleEndian.PutUint16(row[i*stride+2:], halves[(i+3)%8])
			}
		}
		got := q4_01RowDecode(typ, row, q8[:], scales[:], sums[:], blocks)
		want := reference(row, q8[:], scales[:], sums[:], blocks)
		if !q8kSelfCheck(typ.String()+" full row", []int32{int32(math.Float32bits(got))}, []int32{int32(math.Float32bits(want))}) {
			return false
		}
	}
	return true
}
