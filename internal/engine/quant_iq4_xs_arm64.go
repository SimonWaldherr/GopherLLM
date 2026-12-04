package engine

//go:noescape
func dotIQ4XSNEON(row *byte, x *float32, codebook *int8, halfLUT *float32, blocks int) float32

func dotIQ4XSRow(row []byte, x []float32, cols int) float32 {
	blocks := min(cols/iqBlockSize, len(row)/iq4XSBlockBytes)
	if blocks <= 0 {
		return 0
	}
	if blocks > len(x)/iqBlockSize {
		panic("gopherllm: short IQ4_XS activation row")
	}
	return dotIQ4XSNEON(&row[0], &x[0], &iq4NLNEONCodebook[0], &f16LUT[0], blocks)
}
