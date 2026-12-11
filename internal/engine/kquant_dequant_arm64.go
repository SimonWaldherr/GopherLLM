package engine

//go:noescape
func dequantQ4KNEON(row *byte, out, lut *float32, blocks int)

//go:noescape
func dequantQ6KNEON(row *byte, out, lut *float32, blocks int)

func dequantQ4KSIMD(row []byte, out []float32, blocks int) bool {
	dequantQ4KNEON(&row[0], &out[0], &f16LUT[0], blocks)
	return true
}

func dequantQ6KSIMD(row []byte, out []float32, blocks int) bool {
	dequantQ6KNEON(&row[0], &out[0], &f16LUT[0], blocks)
	return true
}
