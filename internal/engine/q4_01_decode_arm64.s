//go:build arm64

#include "textflag.h"
#include "arm64_fp_compat.h"
#include "kquant_arm64.h"

#define SDOT(D,N,M) WORD $(0x4E809400 | ((M)<<16) | ((N)<<5) | (D))

#define ROW_INIT() \
	MOVD row+0(FP), R0 \
	MOVD q8+8(FP), R1 \
	MOVD scales+16(FP), R2 \
	MOVD sums+24(FP), R3 \
	MOVD blocks+32(FP), R4 \
	VMOVI $15, V15.B16 \
	FMOVS ZR, F18

// Each 32-element dot combines the low and high nibble halves. Keep four
// independent integer results until the pairwise reduction packs V8.
#define ROW_DOT(D,DV) \
	VLD1.P 16(R0), [V0.B16] \
	VLD1.P 32(R1), [V3.B16, V4.B16] \
	VAND V15.B16, V0.B16, V1.B16 \
	VUSHR $4, V0.B16, V2.B16 \
	VEOR DV.B16, DV.B16, DV.B16 \
	SDOT(D,1,3) \
	SDOT(D,2,4)

// Gather four half scales (Q4_0) or four packed scale/min pairs (Q4_1)
// while streaming the quant bytes. V13 holds the original activation sums.
#define ROW_FOUR(SIZE,KIND) \
	VEOR V6.B16, V6.B16, V6.B16 \
	VLD1.P SIZE(R0), V6.KIND[0] \
	ROW_DOT(8,V8) \
	VLD1.P SIZE(R0), V6.KIND[1] \
	ROW_DOT(9,V9) \
	VLD1.P SIZE(R0), V6.KIND[2] \
	ROW_DOT(10,V10) \
	VLD1.P SIZE(R0), V6.KIND[3] \
	ROW_DOT(11,V11) \
	VLD1.P 16(R3), [V13.S4] \
	VADDP V9.S4, V8.S4, V8.S4 \
	VADDP V11.S4, V10.S4, V10.S4 \
	VADDP V10.S4, V8.S4, V8.S4 \
	WORD $0x4e21d908 // scvtf v8.4s, v8.4s

// Q4_0 rounds xscale*dot and subtracts 8*xsum before the ordered FMAs.
#define Q40_FOUR() \
	ROW_FOUR(2,H) \
	WORD $0x0e2178c7 \ // fcvtl v7.4s, v6.4h
	FMUL4S(8,8,14) \
	VFMLS V16.S4, V13.S4, V8.S4 \
	FMLAS_LANE(18,8,7,0) \
	VDUP V8.S[1], V17.S4 \
	FMLAS_LANE(18,17,7,1) \
	VDUP V8.S[2], V17.S4 \
	FMLAS_LANE(18,17,7,2) \
	VDUP V8.S[3], V17.S4 \
	FMLAS_LANE(18,17,7,3)

// Q4_1 rounds d*xscale and then the dot product before adding m*xsum.
// Each block adds to the total separately, in the same order as Go.
#define Q41_FOUR() \
	ROW_FOUR(4,S) \
	VUZP1 V6.H8, V6.H8, V7.H8 \
	VUZP2 V6.H8, V6.H8, V12.H8 \
	WORD $0x0e2178e7 \ // fcvtl v7.4s, v7.4h
	WORD $0x0e21798c \ // fcvtl v12.4s, v12.4h
	FMUL4S(7,7,14) \
	FMUL4S(8,8,7) \
	VFMLA V12.S4, V13.S4, V8.S4 \
	FADDS F8, F18, F18 \
	VDUP V8.S[1], V17.S4 \
	FADDS F17, F18, F18 \
	VDUP V8.S[2], V17.S4 \
	FADDS F17, F18, F18 \
	VDUP V8.S[3], V17.S4 \
	FADDS F17, F18, F18

// func q4_0RowDecodeAsm(row *byte, q8 *int8, scales, sums *float32, blocks int) float32
TEXT ·q4_0RowDecodeAsm(SB), NOSPLIT|NOFRAME, $0-44
	ROW_INIT()
	FMOVS $(8.0), F16
	VDUP V16.S[0], V16.S4
	CBZ R4, q40done
q40block:
	VLD1R.P 4(R2), [V14.S4]
	Q40_FOUR()
	Q40_FOUR()
	SUB $1, R4
	CBNZ R4, q40block
q40done:
	FMOVS F18, ret+40(FP)
	RET

// func q4_1RowDecodeAsm(row *byte, q8 *int8, scales, sums *float32, blocks int) float32
TEXT ·q4_1RowDecodeAsm(SB), NOSPLIT|NOFRAME, $0-44
	ROW_INIT()
	CBZ R4, q41done
q41block:
	VLD1R.P 4(R2), [V14.S4]
	Q41_FOUR()
	Q41_FOUR()
	SUB $1, R4
	CBNZ R4, q41block
q41done:
	FMOVS F18, ret+40(FP)
	RET
