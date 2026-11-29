package engine

var iq4NLNEONCodebook = func() (out [16]int8) {
	for i, v := range iq4NLValues {
		out[i] = int8(v)
	}
	return out
}()

//go:noescape
func dotIQ4NLNEON(row *byte, x *float32, codebook *int8, halfLUT *float32, blocks int) float32

//go:noescape
func dotIQ4NLQ8NEON(row *byte, x *int8, scales *float32, codebook *int8, halfLUT *float32, blocks int) float32

func useIQ4NLQ8(cols int) bool {
	return cols >= 256 && cols%iq4NLBlockSize == 0 && hasDotProd && useQ8Activations.Load()
}

func dotIQ4NLQ8Row(row []byte, q8 []int8, scales []float32) float32 {
	return dotIQ4NLQ8NEON(&row[0], &q8[0], &scales[0], &iq4NLNEONCodebook[0], &f16LUT[0], len(scales))
}

func dotIQ4NLRow(row []byte, x []float32, cols int) float32 {
	blocks := min(cols/iq4NLBlockSize, len(row)/iq4NLBlockBytes)
	if blocks <= 0 {
		return 0
	}
	if blocks > len(x)/iq4NLBlockSize {
		panic("gopherllm: short IQ4_NL activation row")
	}
	return dotIQ4NLNEON(&row[0], &x[0], &iq4NLNEONCodebook[0], &f16LUT[0], blocks)
}
