package engine

import (
	"encoding/binary"
	"math/bits"
	"sync"
)

const iqBlockSize = 256

type iqBlockDecoder func(block []byte, out []float32)

func iqBlockDecoderFor(typ GGMLType) iqBlockDecoder {
	switch typ {
	case GGMLTypeIQ1_S:
		return decodeIQ1SBlock
	case GGMLTypeIQ1_M:
		return decodeIQ1MBlock
	case GGMLTypeIQ2_XXS:
		return decodeIQ2XXSBlock
	case GGMLTypeIQ2_XS:
		return decodeIQ2XSBlock
	case GGMLTypeIQ2_S:
		return decodeIQ2SBlock
	case GGMLTypeIQ3_XXS:
		return decodeIQ3XXSBlock
	case GGMLTypeIQ3_S:
		return decodeIQ3SBlock
	case GGMLTypeIQ4_XS:
		return decodeIQ4XSBlock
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

// One byte of an IQ1 grid holds four two-bit values. Expanding one byte
// at a time keeps both signed offsets in 8 KiB, shared by IQ1_S and IQ1_M.
var iq1Quads = func() (table [2][256][4]float32) {
	for sign, delta := range [...]float32{0.125, -0.125} {
		for code := range table[sign] {
			for i := range 4 {
				table[sign][code][i] = float32(code>>(2*i)&3) - 1 + delta
			}
		}
	}
	return
}()

func expandIQ1Grid(out []float32, grid uint16, quads *[256][4]float32, scale float32) {
	lo, hi := &quads[byte(grid)], &quads[grid>>8]
	_ = out[7]
	out[0] = scale * lo[0]
	out[1] = scale * lo[1]
	out[2] = scale * lo[2]
	out[3] = scale * lo[3]
	out[4] = scale * hi[0]
	out[5] = scale * hi[1]
	out[6] = scale * hi[2]
	out[7] = scale * hi[3]
}

// IQ1_S shares a signed offset and an odd multiplier across four
// eight-value grid entries. The lower 12 bits supply their upper indices.
func decodeIQ1SBlock(block []byte, out []float32) {
	d := F16ToF32(binaryLE16(block))
	for group := range 8 {
		header := binaryLE16(block[34+2*group:])
		scale := d * float32(2*(header>>12&7)+1)
		quads := &iq1Quads[header>>15]
		for lane := range 4 {
			index := 4*group + lane
			grid := iq1Grid[uint16(block[2+index])|(header&7)<<8]
			expandIQ1Grid(out[index*8:], grid, quads, scale)
			header >>= 3
		}
	}
}

// IQ1_M interleaves the FP16 block scale across the high nibbles of
// the four scale words. Each code selects a ternary grid and a signed offset.
func decodeIQ1MBlock(block []byte, out []float32) {
	var scales [4]uint16
	var bits uint16
	for i := range scales {
		scales[i] = binaryLE16(block[48+2*i:])
		bits |= (scales[i] >> 12) << (4 * i)
	}
	d := F16ToF32(bits)
	for group := range 8 {
		scale := scales[group/2] >> (6 * (group % 2))
		for lane := range 4 {
			index := group*4 + lane
			hi := block[32+index/2] >> (4 * (index % 2))
			grid := iq1Grid[uint16(block[index])|uint16(hi&7)<<8]
			gain := d * float32(2*(scale>>(3*(lane/2))&7)+1)
			expandIQ1Grid(out[index*8:], grid, &iq1Quads[hi>>3&1], gain)
		}
	}
}

// IQ2_XXS packs four indices, four 7-bit signs and a scale nibble in
// each little-endian 64-bit group of 32 weights.
func decodeIQ2XXSBlock(block []byte, out []float32) {
	d := F16ToF32(binaryLE16(block))
	for group := range 8 {
		packed := binary.LittleEndian.Uint64(block[2+group*8:])
		signs := uint32(packed >> 32)
		scale := d * (0.5 + float32(signs>>28)) * 0.25
		for lane := range 4 {
			grid := iq2XXSGrid[byte(packed>>(lane*8))]
			expandIQGrid(out[group*32+lane*8:], grid, iqEvenSigns(byte(signs&127)), scale)
			signs >>= 7
		}
	}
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
		i := group * 4
		lo := d * (0.5 + float32(scales&15)) * 0.25
		hi := d * (0.5 + float32(scales>>4)) * 0.25
		index0 := uint16(block[2+i]) | uint16(high&3)<<8
		index1 := uint16(block[3+i]) | uint16(high>>2&3)<<8
		index2 := uint16(block[4+i]) | uint16(high>>4&3)<<8
		index3 := uint16(block[5+i]) | uint16(high>>6)<<8
		expandIQGrid(out[i*8:], iq2SGrid[index0], block[34+i], lo)
		expandIQGrid(out[i*8+8:], iq2SGrid[index1], block[35+i], lo)
		expandIQGrid(out[i*8+16:], iq2SGrid[index2], block[36+i], hi)
		expandIQGrid(out[i*8+24:], iq2SGrid[index3], block[37+i], hi)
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

func dequantIQ1SRowInto(row []byte, cols int, out []float32) {
	dequantIQRow(GGMLTypeIQ1_S, row, cols, out)
}

func dequantIQRow(typ GGMLType, row []byte, cols int, out []float32) {
	decode := iqBlockDecoderFor(typ)
	blockBytes, _ := typ.DataSize(iqBlockSize)
	blocks := min(cols/iqBlockSize, len(row)/blockBytes)
	if typ == GGMLTypeIQ1_S && tryDequantIQ1SRow(row, out, blocks) {
		return
	}
	for b := range blocks {
		decode(row[b*blockBytes:(b+1)*blockBytes], out[b*iqBlockSize:(b+1)*iqBlockSize])
	}
}

func matvecIQInto(w Weight, x []float32, out *[]float32) {
	dispatchIQRows([]Weight{w}, x, []*[]float32{out})
}

// Passing the block through a decoder function makes it escape the stack.
// Borrow one block per worker for the whole projection. All IQ decoders
// overwrite all 256 values before the dot product reads them.
var iqBlockPool = sync.Pool{New: func() any { return new([iqBlockSize]float32) }}

func dotIQRows(w Weight, x []float32, lo, hi int, out []float32) {
	blockBytes, _ := w.Type.DataSize(iqBlockSize)
	blocks := w.Cols / iqBlockSize
	rowBytes := blocks * blockBytes
	if w.Type == GGMLTypeIQ1_S && tryDotIQ1SRows(w.Raw, x, blocks, lo, hi, out) {
		return
	}
	if w.Type == GGMLTypeIQ4_XS {
		for row := lo; row < hi; row++ {
			out[row] = dotIQ4XSRow(w.Raw[row*rowBytes:(row+1)*rowBytes], x, w.Cols)
		}
		return
	}
	decode := iqBlockDecoderFor(w.Type)
	scratch := iqBlockPool.Get().(*[iqBlockSize]float32)
	defer iqBlockPool.Put(scratch)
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
