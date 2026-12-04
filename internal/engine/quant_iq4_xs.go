package engine

const (
	iq4XSBlockBytes = 136
	iq4XSGroupSize  = 32
	iq4XSGroupBytes = iq4XSGroupSize / 2
)

// IQ4_XS shares IQ4_NL's codebook across eight 32-value groups. Each
// superblock stores a binary16 scale, then the high two and low four bits
// of the eight group scales, then the eight groups of nibble indices.
func decodeIQ4XSBlock(block []byte, out []float32) {
	d := F16ToF32(binaryLE16(block))
	high := binaryLE16(block[2:4])
	for group := range iqBlockSize / iq4XSGroupSize {
		scale := iq4XSGroupScale(d, high, block[4+group/2], group)
		base := group * iq4XSGroupSize
		values := out[base : base+iq4XSGroupSize]
		_ = values[iq4XSGroupSize-1]
		start := 8 + group*iq4XSGroupBytes
		for lane, code := range block[start : start+iq4XSGroupBytes] {
			values[lane] = scale * iq4NLValues[code&15]
			values[lane+iq4XSGroupBytes] = scale * iq4NLValues[code>>4]
		}
	}
}

func iq4XSGroupScale(d float32, high uint16, low byte, group int) float32 {
	code := int((low >> (4 * (group % 2))) & 15)
	code |= int((high>>(2*group))&3) << 4
	return d * float32(code-32)
}

// Multiply the packed weights without materializing a float32 block. Scale
// each codebook entry before it meets the activation to match dequantization.
func dotIQ4XSScalar(row []byte, x []float32, cols int) float32 {
	blocks := min(cols/iqBlockSize, len(row)/iq4XSBlockBytes)
	var sum float32
	for b := range blocks {
		block := row[b*iq4XSBlockBytes : (b+1)*iq4XSBlockBytes]
		xb := x[b*iqBlockSize : (b+1)*iqBlockSize]
		d := F16ToF32(binaryLE16(block))
		high := binaryLE16(block[2:4])
		for group := range iqBlockSize / iq4XSGroupSize {
			scale := iq4XSGroupScale(d, high, block[4+group/2], group)
			base := group * iq4XSGroupSize
			inputs := xb[base : base+iq4XSGroupSize]
			_ = inputs[iq4XSGroupSize-1]
			start := 8 + group*iq4XSGroupBytes
			var low, highDot float32
			for lane, code := range block[start : start+iq4XSGroupBytes] {
				low += inputs[lane] * (scale * iq4NLValues[code&15])
				highDot += inputs[lane+iq4XSGroupBytes] * (scale * iq4NLValues[code>>4])
			}
			sum += low + highDot
		}
	}
	return sum
}
