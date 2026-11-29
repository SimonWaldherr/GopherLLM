#include "textflag.h"
#include "arm64_fp_compat.h"

// The Go 1.25 assembler does not recognize these signed widening and
// float conversion aliases. They are baseline ARMv8.0 NEON instructions.
#define SXTL8H(D, N)  WORD $(0x0f08a400 | ((N)<<5) | (D))
#define SXTL2_8H(D, N) WORD $(0x4f08a400 | ((N)<<5) | (D))
#define SXTL4S(D, N)  WORD $(0x0f10a400 | ((N)<<5) | (D))
#define SXTL2_4S(D, N) WORD $(0x4f10a400 | ((N)<<5) | (D))
#define SCVTF4S(D, N)  WORD $(0x4e21d800 | ((N)<<5) | (D))
#define FADDP4S(D, N)  WORD $(0x6e20d400 | ((N)<<16) | ((N)<<5) | (D))
#define SDOT(D, N, M) WORD $(0x4e809400 | ((M)<<16) | ((N)<<5) | (D))

// Widen 16 signed bytes into four float vectors before accumulating.
// Registers V2 through V11 are temporary. R1 streams the float activations.
#define IQ4_NL_DOT16(N) \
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
	VLD1.P 64(R1), [V8.S4, V9.S4, V10.S4, V11.S4] \
	VFMLA V8.S4, V4.S4, V16.S4 \
	VFMLA V9.S4, V5.S4, V17.S4 \
	VFMLA V10.S4, V6.S4, V16.S4 \
	VFMLA V11.S4, V7.S4, V17.S4

// func dotIQ4NLNEON(row *byte, x *float32, codebook *int8, halfLUT *float32, blocks int) float32
TEXT ·dotIQ4NLNEON(SB), NOSPLIT|NOFRAME, $0-44
	MOVD row+0(FP), R0
	MOVD x+8(FP), R1
	MOVD codebook+16(FP), R2
	MOVD halfLUT+24(FP), R3
	MOVD blocks+32(FP), R4
	VLD1 (R2), [V20.B16]
	VMOVI $15, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
iq4nl_block:
	MOVHU (R0), R5
	FMOVS (R3)(R5<<2), F23
	ADD $2, R0
	VLD1.P 16(R0), [V0.B16]
	VAND V21.B16, V0.B16, V1.B16
	VUSHR $4, V0.B16, V0.B16
	VTBL V1.B16, [V20.B16], V1.B16
	VTBL V0.B16, [V20.B16], V0.B16
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	IQ4_NL_DOT16(1)
	IQ4_NL_DOT16(0)
	FADD4S(16, 16, 17)
	VDUP V23.S[0], V23.S4
	VFMLA V23.S4, V16.S4, V22.S4
	SUB $1, R4
	CBNZ R4, iq4nl_block
	FADDP4S(22, 22)
	FADDP4S(22, 22)
	FMOVS F22, ret+40(FP)
	RET

// Each packed block has 16 low and 16 high codes. VTBL decodes each half,
// and two SDOTs produce four partial sums sharing the same product scale.
TEXT ·dotIQ4NLQ8NEON(SB), NOSPLIT|NOFRAME, $0-52
	MOVD row+0(FP), R0
	MOVD x+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD codebook+24(FP), R3
	MOVD halfLUT+32(FP), R4
	MOVD blocks+40(FP), R5
	VLD1 (R3), [V20.B16]
	VMOVI $15, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
iq4nl_q8_block:
	MOVHU (R0), R6
	FMOVS (R4)(R6<<2), F23
	FMOVS (R2), F24
	FMULS F24, F23, F23
	ADD $4, R2
	ADD $2, R0
	VLD1.P 16(R0), [V0.B16]
	VAND V21.B16, V0.B16, V1.B16
	VUSHR $4, V0.B16, V0.B16
	VTBL V1.B16, [V20.B16], V1.B16
	VTBL V0.B16, [V20.B16], V0.B16
	VLD1.P 32(R1), [V2.B16, V3.B16]
	VEOR V4.B16, V4.B16, V4.B16
	SDOT(4, 1, 2)
	SDOT(4, 0, 3)
	SCVTF4S(4, 4)
	VDUP V23.S[0], V23.S4
	VFMLA V23.S4, V4.S4, V22.S4
	SUB $1, R5
	CBNZ R5, iq4nl_q8_block
	FADDP4S(22, 22)
	FADDP4S(22, 22)
	FMOVS F22, ret+48(FP)
	RET
