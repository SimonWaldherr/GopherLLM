#include "textflag.h"
#include "arm64_fp_compat.h"

// Each 16-bit grid splits into two indices into the same signed half of
// iq1Quads as decodeIQ1SBlock. Scale before the FMA to preserve rounding.
#define IQ1_DOT16(A, B) \
	AND $255, A, R13 \
	LSR $8, A, R14 \
	AND $255, B, R15 \
	LSR $8, B, R16 \
	ADD R13<<4, R19, R13 \
	ADD R14<<4, R19, R14 \
	ADD R15<<4, R19, R15 \
	ADD R16<<4, R19, R16 \
	VLD1 (R13), [V0.S4] \
	VLD1 (R14), [V1.S4] \
	VLD1 (R15), [V2.S4] \
	VLD1 (R16), [V3.S4] \
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4] \
	FMUL4S(0, 0, 24) \
	FMUL4S(1, 1, 24) \
	FMUL4S(2, 2, 24) \
	FMUL4S(3, 3, 24) \
	VFMLA V0.S4, V4.S4, V16.S4 \
	VFMLA V1.S4, V5.S4, V17.S4 \
	VFMLA V2.S4, V6.S4, V18.S4 \
	VFMLA V3.S4, V7.S4, V19.S4

// func dotIQ1SNEON(row *byte, x *float32, grid *uint16, quads *float32, halfLUT *float32, blocks int) float32
TEXT ·dotIQ1SNEON(SB), NOSPLIT|NOFRAME, $0-52
	MOVD row+0(FP), R0
	MOVD x+8(FP), R1
	MOVD grid+16(FP), R2
	MOVD quads+24(FP), R3
	MOVD halfLUT+32(FP), R4
	MOVD blocks+40(FP), R5
	VEOR V30.B16, V30.B16, V30.B16
	FMOVS $(1.0), F31
	VDUP V31.S[0], V31.S4
iq1s_block:
	// FP16 scale, 32 low index bytes, eight 16-bit headers.
	MOVHU.P 2(R0), R6
	FMOVS (R4)(R6<<2), F23
	ADD $32, R0, R7
	MOVD $8, R6
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
iq1s_group:
	MOVHU.P 2(R7), R8
	MOVBU (R0), R9
	MOVBU 1(R0), R10
	MOVBU 2(R0), R11
	MOVBU 3(R0), R12
	ADD $4, R0
	// The low 12 bits extend the four indices to 11 bits each.
	UBFX $0, R8, $3, R13
	UBFX $3, R8, $3, R14
	UBFX $6, R8, $3, R15
	UBFX $9, R8, $3, R16
	ORR R13<<8, R9
	ORR R14<<8, R10
	ORR R15<<8, R11
	ORR R16<<8, R12
	MOVHU (R2)(R9<<1), R9
	MOVHU (R2)(R10<<1), R10
	MOVHU (R2)(R11<<1), R11
	MOVHU (R2)(R12<<1), R12
	// Bits 12..14 give the odd multiplier. Bit 15 selects the
	// negative offset table, 256 four-float entries past the first.
	UBFX $12, R8, $3, R13
	LSL $1, R13
	ADD $1, R13
	SCVTFWS R13, F24
	FMULS F23, F24, F24
	VDUP V24.S[0], V24.S4
	LSR $15, R8
	ADD R8<<12, R3, R19
	IQ1_DOT16(R9, R10)
	IQ1_DOT16(R11, R12)
	SUB $1, R6
	CBNZ R6, iq1s_group
	// Match dotF32's reduction for each block before adding it to the row.
	VFMLA V17.S4, V31.S4, V16.S4
	VFMLA V18.S4, V31.S4, V16.S4
	VFMLA V19.S4, V31.S4, V16.S4
	WORD $0x6e30d610 // FADDP V16.4S, V16.4S, V16.4S
	WORD $0x6e30d610
	FADDS F16, F30
	MOVD R7, R0
	SUB $1, R5
	CBNZ R5, iq1s_block
	FMOVS F30, ret+48(FP)
	RET
