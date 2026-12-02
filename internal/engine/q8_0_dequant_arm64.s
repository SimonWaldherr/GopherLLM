#include "textflag.h"
#include "arm64_fp_compat.h"

// Use encodings for vector operations missing from the Go 1.25 assembler.
#define SXTL8H(D, N)   WORD $(0x0f08a400 | ((N)<<5) | (D))
#define SXTL2_8H(D, N) WORD $(0x4f08a400 | ((N)<<5) | (D))
#define SXTL4S(D, N)   WORD $(0x0f10a400 | ((N)<<5) | (D))
#define SXTL2_4S(D, N) WORD $(0x4f10a400 | ((N)<<5) | (D))
#define SCVTF4S(D, N)  WORD $(0x4e21d800 | ((N)<<5) | (D))

// Each Q8_0 block has one binary16 scale and 32 signed bytes. Widen
// four bytes per float vector and apply the original FP32 multiplication.
TEXT ·dequantQ8_0NEON(SB), NOSPLIT|NOFRAME, $0-32
	MOVD row+0(FP), R0
	MOVD out+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD blocks+24(FP), R3
	CBZ R3, done
block:
	MOVHU.P 2(R0), R4
	FMOVS (R2)(R4<<2), F16
	VDUP V16.S[0], V16.S4
	VLD1.P 32(R0), [V0.B16, V1.B16]
	SXTL8H(2, 0)
	SXTL2_8H(3, 0)
	SXTL8H(4, 1)
	SXTL2_8H(5, 1)
	SXTL4S(6, 2)
	SXTL2_4S(7, 2)
	SXTL4S(8, 3)
	SXTL2_4S(9, 3)
	SXTL4S(10, 4)
	SXTL2_4S(11, 4)
	SXTL4S(12, 5)
	SXTL2_4S(13, 5)
	SCVTF4S(6, 6)
	SCVTF4S(7, 7)
	SCVTF4S(8, 8)
	SCVTF4S(9, 9)
	SCVTF4S(10, 10)
	SCVTF4S(11, 11)
	SCVTF4S(12, 12)
	SCVTF4S(13, 13)
	FMUL4S(6,16,6)
	FMUL4S(7,16,7)
	FMUL4S(8,16,8)
	FMUL4S(9,16,9)
	FMUL4S(10,16,10)
	FMUL4S(11,16,11)
	FMUL4S(12,16,12)
	FMUL4S(13,16,13)
	VST1.P [V6.S4, V7.S4, V8.S4, V9.S4], 64(R1)
	VST1.P [V10.S4, V11.S4, V12.S4, V13.S4], 64(R1)
	SUB $1, R3
	CBNZ R3, block
done:
	RET
