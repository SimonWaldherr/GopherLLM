//go:build darwin && arm64 && cgo

#include "textflag.h"

// func dequantPrefillF16NEON(src *byte, dst *float32, cols int)
// cols is the number of elements, rounded down to a multiple of eight.
TEXT ·dequantPrefillF16NEON(SB), NOSPLIT|NOFRAME, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD cols+16(FP), R2
	LSR $3, R2, R2
	CBZ R2, done
loop:
	VLD1.P 16(R0), [V0.H8]
	WORD $0x0e217801 // FCVTL V1.4S, V0.4H
	WORD $0x4e217802 // FCVTL2 V2.4S, V0.8H
	VST1.P [V1.S4, V2.S4], 32(R1)
	SUB $1, R2, R2
	CBNZ R2, loop
done:
	RET
