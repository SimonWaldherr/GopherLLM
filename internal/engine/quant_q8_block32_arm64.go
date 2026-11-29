package engine

//go:noescape
func dotQ8_0Block32NEON(row *byte, x *int8, scales, halfLUT *float32, blocks int) float32

func useQ8_0Block32(cols int) bool {
	return cols >= 256 && cols%q8Block32Size == 0 && cols%256 != 0 && hasDotProd && useQ8Activations.Load()
}

func dotQ8_0Block32Row(row []byte, q8 []int8, scales []float32) float32 {
	return dotQ8_0Block32NEON(&row[0], &q8[0], &scales[0], &f16LUT[0], len(scales))
}
