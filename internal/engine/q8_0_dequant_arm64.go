package engine

//go:noescape
func dequantQ8_0NEON(row *byte, out, scales *float32, blocks int)

//go:noescape
func dotQ8_0F32NEON(row *byte, x, scales *float32, blocks int) float32

func dequantQ8_0SIMD(row []byte, out []float32, blocks int) bool {
	dequantQ8_0NEON(&row[0], &out[0], &f16LUT[0], blocks)
	return true
}

func dotQ8_0F32SIMD(row []byte, x []float32, blocks int) (float32, bool) {
	return dotQ8_0F32NEON(&row[0], &x[0], &f16LUT[0], blocks), true
}
