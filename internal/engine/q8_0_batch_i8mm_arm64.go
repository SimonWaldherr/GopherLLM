//go:build arm64

package engine

import (
	"math"
	"os"

	"github.com/SimonWaldherr/GopherLLM/internal/cpuinfo"
)

var q8_0I8MMAvailable = cpuinfo.HasI8MM() && q8_0PackedAsmOK && validateQ8_0I8MM()
var q8_0I8MMEnabled = q8_0I8MMAvailable && os.Getenv("GOPHERLLM_Q8_I8MM") == "1"

//go:noescape
func q8_0Pack4I8MMAsm(src, dst *int8, cols int)

//go:noescape
func q8_0Rows2Packed4I8MMAsm(row0, row1 *byte, packed *int8, scales, lut *float32, blocks int, out *float32)

func q8_0Rows2Packed4I8MM(row0, row1 []byte, packed []int8, scales []float32, blocks int) (out [2][4]float32) {
	q8_0Rows2Packed4I8MMAsm(&row0[0], &row1[0], &packed[0], &scales[0], &f16LUT[0], blocks, &out[0][0])
	return
}

func validateQ8_0I8MM() bool {
	const blocks, cols = 2, 512
	row0 := q8kSelfCheckBytes(272*blocks, 37, 11)
	row1 := q8kSelfCheckBytes(272*blocks, 29, 21)
	for j := range 8 * blocks {
		row0[j*34], row0[j*34+1] = byte(j%7), 0x34
		row1[j*34], row1[j*34+1] = byte(j%5), 0xb4
	}
	var q8, packed, matrix [4 * cols]int8
	var scales [4 * blocks]float32
	for i := range q8 {
		q8[i] = int8(i*17 + i/cols*13)
	}
	for i := range scales {
		scales[i] = float32(i-3) * 0.013
	}
	q8_0Pack4Asm(&q8[0], &packed[0], cols)
	q8_0Pack4I8MMAsm(&q8[0], &matrix[0], cols)
	got := q8_0Rows2Packed4I8MM(row0, row1, matrix[:], scales[:], blocks)
	var gotBits, wantBits [8]int32
	for i, row := range [][]byte{row0, row1} {
		want := q8_0RowBatch4Packed(row, packed[:], scales[:], blocks)
		for j := range want {
			gotBits[4*i+j], wantBits[4*i+j] = int32(math.Float32bits(got[i][j])), int32(math.Float32bits(want[j]))
		}
	}
	return q8kSelfCheck("Q8_0 packed I8MM batch4", gotBits[:], wantBits[:])
}
