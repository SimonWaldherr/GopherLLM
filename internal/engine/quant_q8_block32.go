package engine

const q8Block32Size = 32

// Q8_0 and IQ4_NL both store 32 weights per block. A per-block FP32
// activation scale works for widths that are not multiples of 256.
func acquireQ8Block32(x []float32) ([]int8, []float32, q8ScratchLease) {
	q8s := q8ScratchPool.Get().(*[]int8)
	scales := xscaleScratchPool.Get().(*[]float32)
	ensureLenNoClear(q8s, len(x))
	ensureLenNoClear(scales, len(x)/q8Block32Size)
	quantizeQ8Block32Into(x, *q8s, *scales)
	return *q8s, *scales, q8ScratchLease{q8: q8s, xscale: scales}
}

func quantizeQ8Block32Into(x []float32, q8 []int8, scales []float32) {
	blocks := len(x) / q8Block32Size
	if len(x)%q8Block32Size != 0 || len(q8) < len(x) || len(scales) < blocks {
		panic("gopherllm: invalid Q8 block-32 activation buffers")
	}
	for i := range blocks {
		start := i * q8Block32Size
		input := x[start : start+q8Block32Size]
		quantized := q8[start : start+q8Block32Size]
		var peak float32
		for _, v := range input {
			peak = max(peak, abs32(v))
		}
		scales[i] = peak / 127
		if peak == 0 {
			clear(quantized)
			continue
		}
		inverse := 127 / float64(peak)
		for j, v := range input {
			quantized[j] = int8(roundToEvenF32(float32(float64(v) * inverse)))
		}
	}
}

func dotQ8_0RowsQ8Block32(data []byte, q8 []int8, scales []float32, rowBytes, lo, hi int, out []float32) {
	for row := lo; row < hi; row++ {
		out[row] = dotQ8_0Block32Row(data[row*rowBytes:(row+1)*rowBytes], q8, scales)
	}
}

func dotQ8_0Block32Scalar(row []byte, q8 []int8, scales []float32) float32 {
	var sum float32
	for b, scale := range scales {
		block := row[b*34 : (b+1)*34]
		input := q8[b*q8Block32Size : (b+1)*q8Block32Size]
		var dot int32
		for i, v := range block[2:] {
			dot += int32(int8(v)) * int32(input[i])
		}
		sum += float32(dot) * (scale * F16ToF32(binaryLE16(block)))
	}
	return sum
}
