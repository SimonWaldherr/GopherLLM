package engine

//go:noescape
func q5kQDots8(q, qh *byte, x, qdots *float32)

func matvecQ5KF32Rows(data []byte, x, out []float32, rows, cols, rowBytes int) {
	if cols <= 0 || cols%256 != 0 || len(x) < cols || len(data)/rowBytes < rows {
		matvecQ5KF32Scalar(data, x, out, rows, cols, rowBytes)
		return
	}
	scratch := xsumsScratchPool.Get().(*[]float32)
	xsums := fillQ4KXSums(x, cols, scratch)
	parallelRows(rows, func(start, end int) {
		for r := start; r < end; r++ {
			off := r * rowBytes
			out[r] = dotQ5KF32NEON(data[off:off+rowBytes], x, xsums, cols/256)
		}
	})
	*scratch = xsums
	xsumsScratchPool.Put(scratch)
}

func dotQ5KF32NEON(row []byte, x, xsums []float32, blocks int) float32 {
	var qdots [8]float32
	var sum float32
	for b := range blocks {
		block := row[b*176:][:176]
		d := F16ToF32(binaryLE16(block))
		dmin := F16ToF32(binaryLE16(block[2:]))
		scales := block[4:16]
		q5kQDots8(&block[48], &block[16], &x[b*256], &qdots[0])
		groupSums := xsums[b*8:][:8]
		for i, qdot := range qdots {
			scale, minimum := getScaleMinK4(i, scales)
			sum += (d*float32(scale))*qdot - (dmin*float32(minimum))*groupSums[i]
		}
	}
	return sum
}
