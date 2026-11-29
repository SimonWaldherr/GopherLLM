package engine

//go:noescape
func dotNVFP4NEON(row *byte, x *float32, codes *int8, scales *float32, blocks int) float32

func dotNVFP4Row(row []byte, x []float32, cols int) float32 {
	blocks := min(cols/nvfp4BlockSize, len(row)/nvfp4BlockBytes)
	if blocks == 0 {
		return 0
	}
	if blocks > len(x)/nvfp4BlockSize {
		panic("gopherllm: short NVFP4 activation row")
	}
	return dotNVFP4NEON(&row[0], &x[0], &nvfp4Values[0], &nvfp4Scale[0], blocks)
}
