package engine

import (
	"encoding/binary"
	"math/bits"
)

const iqBlockSize = 256

type iqBlockDecoder func(block []byte, out []float32)

func iqBlockDecoderFor(typ GGMLType) iqBlockDecoder {
	switch typ {
	case GGMLTypeIQ2_XS:
		return decodeIQ2XSBlock
	case GGMLTypeIQ2_S:
		return decodeIQ2SBlock
	case GGMLTypeIQ3_XXS:
		return decodeIQ3XXSBlock
	case GGMLTypeIQ3_S:
		return decodeIQ3SBlock
	}
	return nil
}

// The compressed sign mask stores seven bits. Its eighth bit makes the
// number of negative lanes even.
func iqEvenSigns(mask byte) byte {
	return mask | byte(bits.OnesCount8(mask)&1)<<7
}

var iqSignBytes = func() (masks [256]uint64) {
	for i := range masks {
		for lane := range 8 {
			if i&(1<<lane) != 0 {
				masks[i] |= 0xff << (8 * lane)
			}
		}
	}
	return
}()

func expandIQGrid(out []float32, grid uint64, signs byte, scale float32) {
	const highBits = 0x8080808080808080
	const ones = 0x0101010101010101
	mask := iqSignBytes[signs]
	// Negate each selected byte independently. Save the high bits during
	// the addition so a negated zero cannot carry into its neighboring byte.
	values := (((grid ^ mask) &^ highBits) + (mask & ones)) ^ (mask & highBits)
	_ = out[7]
	out[0] = float32(int8(values)) * scale
	out[1] = float32(int8(values>>8)) * scale
	out[2] = float32(int8(values>>16)) * scale
	out[3] = float32(int8(values>>24)) * scale
	out[4] = float32(int8(values>>32)) * scale
	out[5] = float32(int8(values>>40)) * scale
	out[6] = float32(int8(values>>48)) * scale
	out[7] = float32(int8(values>>56)) * scale
}

// IQ2_XS stores each eight-weight codebook index and sign mask together
// in a 16-bit word. Each scale nibble covers two such words.
func decodeIQ2XSBlock(block []byte, out []float32) {
	d := F16ToF32(binaryLE16(block))
	for group := range 8 {
		scales := block[66+group]
		for lane := range 4 {
			i := group*4 + lane
			index := binaryLE16(block[2+i*2:])
			scale := d * (0.5 + float32(scales>>(4*(lane/2))&15)) * 0.25
			expandIQGrid(out[i*8:], iq2XSGrid[index&511], iqEvenSigns(byte(index>>9)), scale)
		}
	}
}

// IQ2_S stores the low index bytes, full sign masks, high index bits and
// scale nibbles in separate arrays.
func decodeIQ2SBlock(block []byte, out []float32) {
	d := F16ToF32(binaryLE16(block))
	for group := range 8 {
		high, scales := block[66+group], block[74+group]
		for lane := range 4 {
			i := group*4 + lane
			index := uint16(block[2+i]) | uint16(high>>(2*lane)&3)<<8
			scale := d * (0.5 + float32(scales>>(4*(lane/2))&15)) * 0.25
			expandIQGrid(out[i*8:], iq2SGrid[index], block[34+i], scale)
		}
	}
}

// IQ3_XXS uses two four-weight codebook indices per signed eight weights.
// Each 32-weight group packs four seven-bit sign masks and a four-bit scale.
func decodeIQ3XXSBlock(block []byte, out []float32) {
	d := F16ToF32(binaryLE16(block))
	for group := range 8 {
		packed := binary.LittleEndian.Uint32(block[66+group*4:])
		scale := d * (0.5 + float32(packed>>28)) * 0.5
		for lane := range 4 {
			i := group*4 + lane
			grid := uint64(iq3XXSGrid[block[2+i*2]]) | uint64(iq3XXSGrid[block[3+i*2]])<<32
			expandIQGrid(out[i*8:], grid, iqEvenSigns(byte(packed&127)), scale)
			packed >>= 7
		}
	}
}

// IQ3_S adds one high bit to every four-weight codebook index and stores
// full eight-bit sign masks. Each scale nibble covers 32 weights.
func decodeIQ3SBlock(block []byte, out []float32) {
	d := F16ToF32(binaryLE16(block))
	for group := range 8 {
		high := uint16(block[66+group])
		scale := d * float32(1+2*(block[106+group/2]>>(4*(group%2))&15))
		for lane := range 4 {
			i := group*4 + lane
			loIndex := uint16(block[2+i*2]) | (high&1)<<8
			hiIndex := uint16(block[3+i*2]) | (high&2)<<7
			grid := uint64(iq3SGrid[loIndex]) | uint64(iq3SGrid[hiIndex])<<32
			expandIQGrid(out[i*8:], grid, block[74+i], scale)
			high >>= 2
		}
	}
}

func dequantIQRow(typ GGMLType, row []byte, cols int, out []float32) {
	decode := iqBlockDecoderFor(typ)
	blockBytes, _ := typ.DataSize(iqBlockSize)
	blocks := min(cols/iqBlockSize, len(row)/blockBytes)
	for b := range blocks {
		decode(row[b*blockBytes:(b+1)*blockBytes], out[b*iqBlockSize:(b+1)*iqBlockSize])
	}
}

func matvecIQInto(w Weight, x []float32, out *[]float32) {
	ensureLenNoClear(out, w.Rows)
	dst := *out
	parallelRows(w.Rows, func(lo, hi int) {
		dotIQRows(w, x, lo, hi, dst)
	})
}

func dotIQRows(w Weight, x []float32, lo, hi int, out []float32) {
	decode := iqBlockDecoderFor(w.Type)
	blockBytes, _ := w.Type.DataSize(iqBlockSize)
	blocks := w.Cols / iqBlockSize
	rowBytes := blocks * blockBytes
	// Keep the packed matrix in the mapping. Only one block per worker
	// is decoded at a time, and DotF32 uses the host SIMD when available.
	var scratch [iqBlockSize]float32
	for row := lo; row < hi; row++ {
		raw := w.Raw[row*rowBytes : (row+1)*rowBytes]
		var sum float32
		for b := range blocks {
			decode(raw[b*blockBytes:(b+1)*blockBytes], scratch[:])
			sum += DotF32(scratch[:], x[b*iqBlockSize:(b+1)*iqBlockSize])
		}
		out[row] = sum
	}
}
