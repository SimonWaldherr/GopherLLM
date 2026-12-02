package engine

//go:noescape
func dequantQ8_0NEON(row *byte, out, scales *float32, blocks int)

func dequantQ8_0SIMD(row []byte, out []float32, blocks int) bool {
	dequantQ8_0NEON(&row[0], &out[0], &f16LUT[0], blocks)
	return true
}
