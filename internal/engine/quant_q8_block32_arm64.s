#include "textflag.h"

#define SDOT(D, N, M) WORD $(0x4e809400 | ((M)<<16) | ((N)<<5) | (D))
#define SCVTF4S(D, N) WORD $(0x4e21d800 | ((N)<<5) | (D))
#define FADDP4S(D, N) WORD $(0x6e20d400 | ((N)<<16) | ((N)<<5) | (D))

// Each 34-byte weight block stores an FP16 scale and 32 int8 values.
TEXT ·dotQ8_0Block32NEON(SB), NOSPLIT|NOFRAME, $0-44
	MOVD row+0(FP), R0
	MOVD x+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD halfLUT+24(FP), R3
	MOVD blocks+32(FP), R4
	VEOR V22.B16, V22.B16, V22.B16
	CBZ R4, q8_block32_done
q8_block32:
	MOVHU (R0), R5
	FMOVS (R3)(R5<<2), F23
	FMOVS.P 4(R2), F24
	FMULS F24, F23, F23
	ADD $2, R0
	VLD1.P 32(R0), [V0.B16, V1.B16]
	VLD1.P 32(R1), [V2.B16, V3.B16]
	VEOR V4.B16, V4.B16, V4.B16
	SDOT(4, 0, 2)
	SDOT(4, 1, 3)
	SCVTF4S(4, 4)
	VDUP V23.S[0], V23.S4
	VFMLA V23.S4, V4.S4, V22.S4
	SUB $1, R4
	CBNZ R4, q8_block32
q8_block32_done:
	FADDP4S(22, 22)
	FADDP4S(22, 22)
	FMOVS F22, ret+40(FP)
	RET
