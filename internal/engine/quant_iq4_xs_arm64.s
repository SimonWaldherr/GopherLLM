#include "textflag.h"
#include "arm64_fp_compat.h"

// Signed widening and integer-to-float vector instructions for Go 1.25.
#define SXTL8H(D, N)   WORD $(0x0f08a400 | ((N)<<5) | (D))
#define SXTL2_8H(D, N) WORD $(0x4f08a400 | ((N)<<5) | (D))
#define SXTL4S(D, N)   WORD $(0x0f10a400 | ((N)<<5) | (D))
#define SXTL2_4S(D, N) WORD $(0x4f10a400 | ((N)<<5) | (D))
#define SCVTF4S(D, N)  WORD $(0x4e21d800 | ((N)<<5) | (D))
#define FADDP4S(D, N)  WORD $(0x6e20d400 | ((N)<<16) | ((N)<<5) | (D))

// Unpack 16 codebook values, apply the current group scale, then accumulate
// against the next 16 activations. Four accumulators avoid a dependency
// between adjacent input vectors.
#define IQ4_XS_DOT16(N) \
	SXTL8H(2, N) \
	SXTL2_8H(3, N) \
	SXTL4S(4, 2) \
	SXTL2_4S(5, 2) \
	SXTL4S(6, 3) \
	SXTL2_4S(7, 3) \
	SCVTF4S(4, 4) \
	SCVTF4S(5, 5) \
	SCVTF4S(6, 6) \
	SCVTF4S(7, 7) \
	FMUL4S(4, 4, 24) \
	FMUL4S(5, 5, 24) \
	FMUL4S(6, 6, 24) \
	FMUL4S(7, 7, 24) \
	VLD1.P 64(R1), [V8.S4, V9.S4, V10.S4, V11.S4] \
	VFMLA V8.S4, V4.S4, V16.S4 \
	VFMLA V9.S4, V5.S4, V17.S4 \
	VFMLA V10.S4, V6.S4, V18.S4 \
	VFMLA V11.S4, V7.S4, V19.S4

// func dotIQ4XSNEON(row *byte, x *float32, codebook *int8, halfLUT *float32, blocks int) float32
TEXT ·dotIQ4XSNEON(SB), NOSPLIT|NOFRAME, $0-44
	MOVD row+0(FP), R0
	MOVD x+8(FP), R1
	MOVD codebook+16(FP), R2
	MOVD halfLUT+24(FP), R3
	MOVD blocks+32(FP), R4
	VLD1 (R2), [V20.B16]
	VMOVI $15, V21.B16
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
iq4xs_block:
	MOVHU (R0), R5
	FMOVS (R3)(R5<<2), F23
	MOVHU 2(R0), R6
	MOVWU 4(R0), R7
	ADD $8, R0
	MOVD $8, R8
iq4xs_group:
	AND $15, R7, R9
	AND $3, R6, R10
	ORR R10<<4, R9, R9
	SUB $32, R9
	SCVTFWS R9, F24
	FMULS F23, F24, F24
	VDUP V24.S[0], V24.S4
	LSR $4, R7
	LSR $2, R6
	VLD1.P 16(R0), [V0.B16]
	VAND V21.B16, V0.B16, V1.B16
	VUSHR $4, V0.B16, V0.B16
	VTBL V1.B16, [V20.B16], V1.B16
	VTBL V0.B16, [V20.B16], V0.B16
	IQ4_XS_DOT16(1)
	IQ4_XS_DOT16(0)
	SUB $1, R8
	CBNZ R8, iq4xs_group
	SUB $1, R4
	CBNZ R4, iq4xs_block
	FADD4S(16, 16, 17)
	FADD4S(18, 18, 19)
	FADD4S(16, 16, 18)
	FADDP4S(16, 16)
	FADDP4S(16, 16)
	FMOVS F16, ret+40(FP)
	RET
