#include "textflag.h"
#include "arm64_fp_compat.h"

#define SXTL8H(D, N)  WORD $(0x0f08a400 | ((N)<<5) | (D))
#define SXTL2_8H(D, N) WORD $(0x4f08a400 | ((N)<<5) | (D))
#define SXTL4S(D, N)  WORD $(0x0f10a400 | ((N)<<5) | (D))
#define SXTL2_4S(D, N) WORD $(0x4f10a400 | ((N)<<5) | (D))
#define SCVTF4S(D, N)  WORD $(0x4e21d800 | ((N)<<5) | (D))
#define FADDP4S(D, N)  WORD $(0x6e20d400 | ((N)<<16) | ((N)<<5) | (D))

// Each weight sub-block has eight bytes. Join the low then high
// nibble lookups to match the sixteen contiguous float activations.
TEXT ·dotNVFP4NEON(SB), NOSPLIT|NOFRAME, $0-44
	MOVD row+0(FP), R0
	MOVD x+8(FP), R1
	MOVD codes+16(FP), R2
	MOVD scales+24(FP), R3
	MOVD blocks+32(FP), R4
	VLD1 (R2), [V20.B16]
	VMOVI $15, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
nvfp4_block:
	MOVD R0, R5
	ADD $4, R0
	MOVD $4, R6
nvfp4_group:
	MOVBU.P 1(R5), R7
	FMOVS (R3)(R7<<2), F23
	VLD1.P 8(R0), [V0.B8]
	VAND V21.B16, V0.B16, V1.B16
	VUSHR $4, V0.B16, V0.B16
	VTBL V1.B16, [V20.B16], V1.B16
	VTBL V0.B16, [V20.B16], V0.B16
	VZIP1 V0.D2, V1.D2, V1.D2
	SXTL8H(2, 1)
	SXTL2_8H(3, 1)
	SXTL4S(4, 2)
	SXTL2_4S(5, 2)
	SXTL4S(6, 3)
	SXTL2_4S(7, 3)
	SCVTF4S(4, 4)
	SCVTF4S(5, 5)
	SCVTF4S(6, 6)
	SCVTF4S(7, 7)
	VLD1.P 64(R1), [V8.S4, V9.S4, V10.S4, V11.S4]
	FMUL4S(4, 4, 8)
	FMUL4S(5, 5, 9)
	VFMLA V10.S4, V6.S4, V4.S4
	VFMLA V11.S4, V7.S4, V5.S4
	FADD4S(4, 4, 5)
	VDUP V23.S[0], V23.S4
	VFMLA V23.S4, V4.S4, V22.S4
	SUB $1, R6
	CBNZ R6, nvfp4_group
	SUB $1, R4
	CBNZ R4, nvfp4_block
	FADDP4S(22, 22)
	FADDP4S(22, 22)
	FMOVS F22, ret+40(FP)
	RET
