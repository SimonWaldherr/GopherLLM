package engine

const iq1SBlockBytes = 50

//go:noescape
func dotIQ1SNEON(row *byte, x *float32, grid *uint16, quads *float32, halfLUT *float32, blocks int) float32

//go:noescape
func dequantIQ1SNEON(row *byte, out *float32, grid *uint16, quads *float32, halfLUT *float32, blocks int)

func tryDequantIQ1SRow(row []byte, out []float32, blocks int) bool {
	if blocks <= 0 || blocks > len(row)/iq1SBlockBytes || blocks > len(out)/iqBlockSize {
		return false
	}
	dequantIQ1SNEON(&row[0], &out[0], &iq1Grid[0], &iq1Quads[0][0][0], &f16LUT[0], blocks)
	return true
}

func tryDotIQ1SRows(raw []byte, x []float32, blocks, lo, hi int, out []float32) bool {
	if blocks <= 0 || lo >= hi {
		return false
	}
	if lo < 0 || blocks > len(x)/iqBlockSize || hi > len(raw)/iq1SBlockBytes/blocks {
		panic("gopherllm: short IQ1_S row")
	}
	stride := blocks * iq1SBlockBytes
	for r := lo; r < hi; r++ {
		out[r] = dotIQ1SNEON(&raw[r*stride], &x[0], &iq1Grid[0], &iq1Quads[0][0][0], &f16LUT[0], blocks)
	}
	return true
}
