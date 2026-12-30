package engine

//go:noescape
func dotIQ1SNEON(row *byte, x *float32, grid *uint16, quads *float32, halfLUT *float32, blocks int) float32

func tryDotIQ1SRows(raw []byte, x []float32, blocks, lo, hi int, out []float32) bool {
	if blocks <= 0 || lo >= hi {
		return false
	}
	const blockBytes = 50
	if lo < 0 || blocks > len(x)/iqBlockSize || hi > len(raw)/blockBytes/blocks {
		panic("gopherllm: short IQ1_S row")
	}
	stride := blocks * blockBytes
	for r := lo; r < hi; r++ {
		out[r] = dotIQ1SNEON(&raw[r*stride], &x[0], &iq1Grid[0], &iq1Quads[0][0][0], &f16LUT[0], blocks)
	}
	return true
}
