//go:build arm64

package engine

import "encoding/binary"

//go:noescape
func q4kQDots8Pair(a, b *byte, x, da, db *float32)

func dotQ4KRowsPaired(data []byte, x, xsums []float32, cols, rowBytes, start, end int, out []float32) int {
	blocks := cols / 256
	if end-start < 2 || blocks <= 0 || cols%256 != 0 || len(x) < cols || len(xsums) < cols/32 ||
		rowBytes != blocks*144 || start < 0 || end > len(data)/rowBytes || end > len(out) {
		return start
	}

	for ; start+1 < end; start += 2 {
		offset := start * rowBytes
		a := data[offset : offset+rowBytes]
		b := data[offset+rowBytes : offset+2*rowBytes]
		var da, db [8]float32
		var sa, sb float32
		for block := range blocks {
			weight := block * 144
			aBlock, bBlock := a[weight:weight+144], b[weight:weight+144]
			sums := (*[8]float32)(xsums[block*8:])
			q4kQDots8Pair(&aBlock[16], &bBlock[16], &x[block*256], &da[0], &db[0])
			sa = addQ4KFP32Block(sa, aBlock, &da, sums)
			sb = addQ4KFP32Block(sb, bBlock, &db, sums)
		}
		out[start], out[start+1] = sa, sb
	}
	return start
}

// Add one block's terms in sub-block order. This preserves the row reduction
// when the activation loads are shared by two independently accumulated rows.
func addQ4KFP32Block(sum float32, block []byte, qdots, xsums *[8]float32) float32 {
	deltas := binary.LittleEndian.Uint32(block)
	d, dmin := F16ToF32(uint16(deltas)), F16ToF32(uint16(deltas>>16))
	scales := block[4:16]
	// Step 0: is = 0
	sc1_0, m1_0 := scales[0]&63, scales[4]&63
	sc2_0, m2_0 := scales[1]&63, scales[5]&63
	sum += d*byteToFloat32LUT[sc1_0]*qdots[0] - dmin*byteToFloat32LUT[m1_0]*xsums[0]
	sum += d*byteToFloat32LUT[sc2_0]*qdots[1] - dmin*byteToFloat32LUT[m2_0]*xsums[1]

	// Step 1: is = 2
	sc1_1, m1_1 := scales[2]&63, scales[6]&63
	sc2_1, m2_1 := scales[3]&63, scales[7]&63
	sum += d*byteToFloat32LUT[sc1_1]*qdots[2] - dmin*byteToFloat32LUT[m1_1]*xsums[2]
	sum += d*byteToFloat32LUT[sc2_1]*qdots[3] - dmin*byteToFloat32LUT[m2_1]*xsums[3]

	// Step 2: is = 4
	sc1_2, m1_2 := (scales[8]&0x0f)|((scales[0]>>6)<<4), (scales[8]>>4)|((scales[4]>>6)<<4)
	sc2_2, m2_2 := (scales[9]&0x0f)|((scales[1]>>6)<<4), (scales[9]>>4)|((scales[5]>>6)<<4)
	sum += d*byteToFloat32LUT[sc1_2]*qdots[4] - dmin*byteToFloat32LUT[m1_2]*xsums[4]
	sum += d*byteToFloat32LUT[sc2_2]*qdots[5] - dmin*byteToFloat32LUT[m2_2]*xsums[5]

	// Step 3: is = 6
	sc1_3, m1_3 := (scales[10]&0x0f)|((scales[2]>>6)<<4), (scales[10]>>4)|((scales[6]>>6)<<4)
	sc2_3, m2_3 := (scales[11]&0x0f)|((scales[3]>>6)<<4), (scales[11]>>4)|((scales[7]>>6)<<4)
	sum += d*byteToFloat32LUT[sc1_3]*qdots[6] - dmin*byteToFloat32LUT[m1_3]*xsums[6]
	sum += d*byteToFloat32LUT[sc2_3]*qdots[7] - dmin*byteToFloat32LUT[m2_3]*xsums[7]
	return sum
}
