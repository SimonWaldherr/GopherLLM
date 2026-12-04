#include "textflag.h"
#include "arm64_fp_compat.h"

// Use encodings for vector operations missing from the Go 1.25 assembler.
#define SXTL8H(D, N)   WORD $(0x0f08a400 | ((N)<<5) | (D))
#define SXTL2_8H(D, N) WORD $(0x4f08a400 | ((N)<<5) | (D))
#define SXTL4S(D, N)   WORD $(0x0f10a400 | ((N)<<5) | (D))
#define SXTL2_4S(D, N) WORD $(0x4f10a400 | ((N)<<5) | (D))
#define SCVTF4S(D, N)  WORD $(0x4e21d800 | ((N)<<5) | (D))
#define FADDP4S(D, N, M) WORD $(0x6e20d400 | ((M)<<16) | ((N)<<5) | (D))

// Read the 32 signed quants into eight float vectors, in weight order.
#define Q8_0_WIDEN_BLOCK(D) \
	VLD1.P 32(R0), [V0.B16, V1.B16] \
	SXTL8H(2, 0) \
	SXTL2_8H(3, 0) \
	SXTL8H(4, 1) \
	SXTL2_8H(5, 1) \
	SXTL4S(D, 2) \
	SXTL2_4S(D+1, 2) \
	SXTL4S(D+2, 3) \
	SXTL2_4S(D+3, 3) \
	SXTL4S(D+4, 4) \
	SXTL2_4S(D+5, 4) \
	SXTL4S(D+6, 5) \
	SXTL2_4S(D+7, 5) \
	SCVTF4S(D, D) \
	SCVTF4S(D+1, D+1) \
	SCVTF4S(D+2, D+2) \
	SCVTF4S(D+3, D+3) \
	SCVTF4S(D+4, D+4) \
	SCVTF4S(D+5, D+5) \
	SCVTF4S(D+6, D+6) \
	SCVTF4S(D+7, D+7)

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
	Q8_0_WIDEN_BLOCK(6)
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

// Dot the widened bytes directly with FP32 activations. One SIMD lane owns
// each of the scalar accumulators, and the two pairwise adds preserve
// (s0+s1)+(s2+s3). Each block contributes to the row in its original order.
TEXT ·dotQ8_0F32NEON(SB), NOSPLIT|NOFRAME, $0-36
	MOVD row+0(FP), R0
	MOVD x+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD blocks+24(FP), R3
	FMOVS ZR, F31
	CMP $2, R3
	BLT dot_tail
dot_pair:
	MOVHU.P 2(R0), R4
	FMOVS (R2)(R4<<2), F24
	Q8_0_WIDEN_BLOCK(6)
	MOVHU.P 2(R0), R4
	FMOVS (R2)(R4<<2), F25
	Q8_0_WIDEN_BLOCK(14)
	ADD $128, R1, R5
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R5), [V27.S4, V28.S4, V29.S4, V30.S4]
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	VFMLA V6.S4, V0.S4, V22.S4
	VFMLA V14.S4, V27.S4, V23.S4
	VFMLA V7.S4, V1.S4, V22.S4
	VFMLA V15.S4, V28.S4, V23.S4
	VFMLA V8.S4, V2.S4, V22.S4
	VFMLA V16.S4, V29.S4, V23.S4
	VFMLA V9.S4, V3.S4, V22.S4
	VFMLA V17.S4, V30.S4, V23.S4
	VLD1 (R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R5), [V27.S4, V28.S4, V29.S4, V30.S4]
	MOVD R5, R1
	VFMLA V10.S4, V0.S4, V22.S4
	VFMLA V18.S4, V27.S4, V23.S4
	VFMLA V11.S4, V1.S4, V22.S4
	VFMLA V19.S4, V28.S4, V23.S4
	VFMLA V12.S4, V2.S4, V22.S4
	VFMLA V20.S4, V29.S4, V23.S4
	VFMLA V13.S4, V3.S4, V22.S4
	VFMLA V21.S4, V30.S4, V23.S4
	FADDP4S(22, 22, 22)
	FADDP4S(23, 23, 23)
	FADDP4S(22, 22, 22)
	FADDP4S(23, 23, 23)
	FMADDS F24, F31, F22, F31
	FMADDS F25, F31, F23, F31
	SUB $2, R3
	CMP $2, R3
	BGE dot_pair
dot_tail:
	CBZ R3, dot_done
	MOVHU.P 2(R0), R4
	FMOVS (R2)(R4<<2), F16
	Q8_0_WIDEN_BLOCK(6)
	VLD1.P 64(R1), [V17.S4, V18.S4, V19.S4, V20.S4]
	VLD1.P 64(R1), [V21.S4, V22.S4, V23.S4, V24.S4]
	VEOR V26.B16, V26.B16, V26.B16
	VFMLA V6.S4, V17.S4, V26.S4
	VFMLA V7.S4, V18.S4, V26.S4
	VFMLA V8.S4, V19.S4, V26.S4
	VFMLA V9.S4, V20.S4, V26.S4
	VFMLA V10.S4, V21.S4, V26.S4
	VFMLA V11.S4, V22.S4, V26.S4
	VFMLA V12.S4, V23.S4, V26.S4
	VFMLA V13.S4, V24.S4, V26.S4
	FADDP4S(26, 26, 26)
	FADDP4S(26, 26, 26)
	FMADDS F16, F31, F26, F31
dot_done:
	FMOVS F31, ret+32(FP)
	RET
