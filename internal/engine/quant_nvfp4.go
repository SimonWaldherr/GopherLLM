package engine

import "math"

const (
	nvfp4BlockSize  = 64
	nvfp4BlockBytes = 36
)

// The E2M1 table is doubled so its values are signed integers. The matching
// UE4M3 lookup includes the inverse factor of two.
var nvfp4Values = [16]int8{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}

var nvfp4Scale = func() (out [256]float32) {
	for i := range out {
		exponent, mantissa := (i>>3)&15, i&7
		switch {
		case i == 0x7f:
			// GGML treats the reserved UE4M3 encoding as zero.
		case exponent == 0:
			out[i] = float32(mantissa) / 1024
		default:
			out[i] = float32(math.Ldexp(1+float64(mantissa)/8, exponent-8))
		}
	}
	return
}()

func dequantRowNVFP4Into(row []byte, cols int, out []float32) {
	for i := range min(cols/nvfp4BlockSize, len(row)/nvfp4BlockBytes) {
		block := row[i*nvfp4BlockBytes : (i+1)*nvfp4BlockBytes]
		dst := out[i*nvfp4BlockSize : (i+1)*nvfp4BlockSize]
		for group, code := range block[:4] {
			scale := nvfp4Scale[code]
			values := dst[group*16 : (group+1)*16]
			for j, packed := range block[4+group*8 : 4+(group+1)*8] {
				values[j] = scale * float32(nvfp4Values[packed&15])
				values[j+8] = scale * float32(nvfp4Values[packed>>4])
			}
		}
	}
}

func dotNVFP4Scalar(row []byte, x []float32, cols int) float32 {
	var sum float32
	for i := range min(cols/nvfp4BlockSize, len(row)/nvfp4BlockBytes) {
		block := row[i*nvfp4BlockBytes : (i+1)*nvfp4BlockBytes]
		src := x[i*nvfp4BlockSize : (i+1)*nvfp4BlockSize]
		for group, code := range block[:4] {
			values := src[group*16 : (group+1)*16]
			var low, high float32
			for j, packed := range block[4+group*8 : 4+(group+1)*8] {
				low += values[j] * float32(nvfp4Values[packed&15])
				high += values[j+8] * float32(nvfp4Values[packed>>4])
			}
			sum += (low + high) * nvfp4Scale[code]
		}
	}
	return sum
}

func matvecNVFP4Into(data []byte, x []float32, rows, cols int, out *[]float32) {
	matvecScalarRows(cols/nvfp4BlockSize*nvfp4BlockBytes, dotNVFP4Row)(data, x, rows, cols, out)
}
