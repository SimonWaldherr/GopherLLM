package engine

const (
	iq4NLBlockSize  = 32
	iq4NLBlockBytes = 18
)

// IQ4_NL stores a binary16 scale followed by 16 bytes of codebook indices.
// The low nibbles encode the first 16 values and the high nibbles the next 16.
var iq4NLValues = [16]float32{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}

func dequantRowIQ4NLInto(row []byte, cols int, out []float32) {
	blocks := min(cols/iq4NLBlockSize, len(row)/iq4NLBlockBytes)
	for b := range blocks {
		block := row[b*iq4NLBlockBytes : (b+1)*iq4NLBlockBytes]
		scale := F16ToF32(binaryLE16(block))
		dst := out[b*iq4NLBlockSize : (b+1)*iq4NLBlockSize]
		for i, packed := range block[2:] {
			dst[i] = scale * iq4NLValues[packed&15]
			dst[i+16] = scale * iq4NLValues[packed>>4]
		}
	}
}

func dotIQ4NLScalar(row []byte, x []float32, cols int) float32 {
	blocks := min(cols/iq4NLBlockSize, len(row)/iq4NLBlockBytes)
	var sum float32
	for b := range blocks {
		block := row[b*iq4NLBlockBytes : (b+1)*iq4NLBlockBytes]
		xb := x[b*iq4NLBlockSize : (b+1)*iq4NLBlockSize]
		var lowDot, highDot float32
		for i, packed := range block[2:] {
			lowDot += iq4NLValues[packed&15] * xb[i]
			highDot += iq4NLValues[packed>>4] * xb[i+16]
		}
		sum += F16ToF32(binaryLE16(block)) * (lowDot + highDot)
	}
	return sum
}

func matvecIQ4NLInto(data []byte, x []float32, rows, cols int, out *[]float32) {
	matvecScalarRows(cols/iq4NLBlockSize*iq4NLBlockBytes, dotIQ4NLRow)(data, x, rows, cols, out)
}
