package engine

//go:noescape
func dotQ4_0F32NEON(row *byte, x *float32, blocks int) float32

func dotQ4_0F32SIMD(row []byte, x []float32, blocks int) (float32, bool) {
	return dotQ4_0F32NEON(&row[0], &x[0], blocks), true
}
