package engine

import (
	"encoding/binary"
	"math"
)

// MLX affine blocks store two float32 coefficients and 32 unsigned codes.
// Unlike Q8_0 the zero point need not be representable as an integer.
func dequantMLX8(data []byte, cols int, dst []float32) {
	for i := 0; i < cols; i += 32 {
		d := math.Float32frombits(binary.LittleEndian.Uint32(data))
		m := math.Float32frombits(binary.LittleEndian.Uint32(data[4:]))
		for j, q := range data[8:40] {
			dst[i+j] = d*float32(q) + m
		}
		data = data[40:]
	}
}

func dotMLX8(data []byte, x []float32, cols int) float32 {
	var sum float32
	for i := 0; i < cols; i += 32 {
		d := math.Float32frombits(binary.LittleEndian.Uint32(data))
		m := math.Float32frombits(binary.LittleEndian.Uint32(data[4:]))
		for j, q := range data[8:40] {
			sum += (d*float32(q) + m) * x[i+j]
		}
		data = data[40:]
	}
	return sum
}
