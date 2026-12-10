//go:build arm64

#include "textflag.h"
#include "arm64_fp_compat.h"

// FMLA Vd.4s, Vn.4s, Vm.s[index] is unavailable in Go's assembler.
#define ATTNSCORE_FMLA(D, N, M, I) WORD $(0x4f801000 | ((M)<<16) | (((I)&1)<<21) | (((I)&2)<<10) | ((N)<<5) | (D))
#define ATTNSCORE_ADD(D, N, M) WORD $(0x4e20d400 | ((M)<<16) | ((N)<<5) | (D))
#define ATTNSCORE_ADDP(D, N, M) WORD $(0x6e20d400 | ((M)<<16) | ((N)<<5) | (D))

// One 4-channel group of the packed queries is shared by two key rows.
// Each vector lane represents one query. Advance to the same group of the
// next 16-channel tile, keeping independent accumulators per channel.
#define ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3) \
	VLD1.P (R6)(R16), [V16.S4, V17.S4, V18.S4, V19.S4] \
	VLD1.P (R7)(R17), [V20.S4] \
	VLD1.P (R12)(R17), [V21.S4] \
	ATTNSCORE_FMLA(A0,16,20,0) \
	ATTNSCORE_FMLA(B0,16,21,0) \
	ATTNSCORE_FMLA(A1,17,20,1) \
	ATTNSCORE_FMLA(B1,17,21,1) \
	ATTNSCORE_FMLA(A2,18,20,2) \
	ATTNSCORE_FMLA(B2,18,21,2) \
	ATTNSCORE_FMLA(A3,19,20,3) \
	ATTNSCORE_FMLA(B3,19,21,3)

#define ATTNSCORE_GROUP(A0,A1,A2,A3,B0,B1,B2,B3) \
	ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3) \
	ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3) \
	ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3) \
	ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3) \
	ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3) \
	ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3) \
	ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3) \
	ATTNSCORE_STEP(A0,A1,A2,A3,B0,B1,B2,B3)

// packedQ[4*channel+query] holds a transposed [4][128] tile. The key
// pointer starts at the selected head of a strided row, with stride in
// floats. Output is [4][rows], including multiplication by scale.
// func attentionScores4x128NEON(packedQ, keys, scores *float32, stride, rows int, scale float32)
TEXT ·attentionScores4x128NEON(SB), NOSPLIT|NOFRAME, $0-44
	MOVD packedQ+0(FP), R0
	MOVD keys+8(FP), R1
	MOVD scores+16(FP), R2
	MOVD stride+24(FP), R3
	MOVD rows+32(FP), R4
	CBZ R4, attnscore_done
	FMOVS scale+40(FP), F28
	VDUP V28.S[0], V28.S4
	FMOVS $(1.0), F31
	VDUP V31.S[0], V31.S4
	LSL $2, R3
	LSL $2, R4, R11
	ADD R11, R2, R8
	ADD R11, R8, R9
	ADD R11, R9, R10
	MOVD $256, R16
	MOVD $64, R17

attnscore_keys:
	ADD R3, R1, R11
	CMP $2, R4
	BGE attnscore_first
	// Pair the final row with itself. Only store the first result.
	MOVD R1, R11

attnscore_first:
	// This is dotF32x4's first accumulator for each of the four SIMD
	// channels. Finish the other three modulo-16 groups in order below.
	MOVD R0, R6
	MOVD R1, R7
	MOVD R11, R12
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	ATTNSCORE_GROUP(0,1,2,3,4,5,6,7)

	MOVD $16, R5
attnscore_next_group:
	ADD R5<<2, R0, R6
	ADD R5, R1, R7
	ADD R5, R11, R12
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16
	ATTNSCORE_GROUP(8,9,10,11,12,13,14,15)
	VFMLA V8.S4, V31.S4, V0.S4
	VFMLA V9.S4, V31.S4, V1.S4
	VFMLA V10.S4, V31.S4, V2.S4
	VFMLA V11.S4, V31.S4, V3.S4
	VFMLA V12.S4, V31.S4, V4.S4
	VFMLA V13.S4, V31.S4, V5.S4
	VFMLA V14.S4, V31.S4, V6.S4
	VFMLA V15.S4, V31.S4, V7.S4
	ADD $16, R5
	CMP $64, R5
	BLT attnscore_next_group

	// Original FADDP tree, with the original lanes now in registers.
	ATTNSCORE_ADD(0,0,1)
	ATTNSCORE_ADD(2,2,3)
	ATTNSCORE_ADD(0,0,2)
	FMUL4S(0,0,28)
	VST1.P V0.S[0], 4(R2)
	VST1.P V0.S[1], 4(R8)
	VST1.P V0.S[2], 4(R9)
	VST1.P V0.S[3], 4(R10)
	CMP $2, R4
	BLT attnscore_done
	ATTNSCORE_ADD(4,4,5)
	ATTNSCORE_ADD(6,6,7)
	ATTNSCORE_ADD(4,4,6)
	FMUL4S(4,4,28)
	VST1.P V4.S[0], 4(R2)
	VST1.P V4.S[1], 4(R8)
	VST1.P V4.S[2], 4(R9)
	VST1.P V4.S[3], 4(R10)
	ADD R3<<1, R1
	SUB $2, R4
	CBNZ R4, attnscore_keys
attnscore_done:
	RET

// Reuse each FP32 query load for two key positions while converting each
// FP16 key only once for all four heads. Low and high accumulators follow
// dotF32F16x4NEON's original chronological FMA and reduction order.
#define F16SCORE_DOT(Q, A, B, C, D) \
	VLD1.P 32(Q), [V22.S4, V23.S4] \
	VFMLA V22.S4, V17.S4, A.S4 \
	VFMLA V23.S4, V18.S4, B.S4 \
	VFMLA V22.S4, V20.S4, C.S4 \
	VFMLA V23.S4, V21.S4, D.S4

#define F16SCORE_REDUCE(A, B, C, D, E, F, G, H) \
	VFMLA B.S4, V31.S4, A.S4 \
	VFMLA D.S4, V31.S4, C.S4 \
	VFMLA F.S4, V31.S4, E.S4 \
	VFMLA H.S4, V31.S4, G.S4

#define F16SCORE_STORE(A, B, C, D) \
	ATTNSCORE_ADDP(16, A, B) \
	ATTNSCORE_ADDP(17, C, D) \
	ATTNSCORE_ADDP(18, 16, 17) \
	FMUL4S(18, 18, 28) \
	VST1.P V18.S[0], 4(R2) \
	VST1.P V18.S[1], 4(R3) \
	VST1.P V18.S[2], 4(R4) \
	VST1.P V18.S[3], 4(R5)

// func attentionScores4x128F16NEON(queries *float32, keys *uint16, scores *float32, stride, rows int, scale float32)
TEXT ·attentionScores4x128F16NEON(SB), NOSPLIT|NOFRAME, $0-44
	MOVD queries+0(FP), R0
	MOVD keys+8(FP), R1
	MOVD scores+16(FP), R2
	MOVD stride+24(FP), R6
	MOVD rows+32(FP), R7
	FMOVS scale+40(FP), F28
	VDUP V28.S[0], V28.S4
	FMOVS $(1.0), F31
	VDUP V31.S[0], V31.S4
	ADD R7<<2, R2, R3
	ADD R7<<2, R3, R4
	ADD R7<<2, R4, R5
	LSL $1, R6
	LSR $1, R7

f16score_pair:
	MOVD R0, R8
	ADD $512, R8, R9
	ADD $512, R9, R10
	ADD $512, R10, R11
	MOVD R1, R12
	ADD R6, R1, R13
	MOVD $16, R14
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

f16score_channels:
	VLD1.P 16(R12), [V16.H8]
	VLD1.P 16(R13), [V19.H8]
	WORD $0x0e217a11 // FCVTL V17.4S, V16.4H
	WORD $0x4e217a12 // FCVTL2 V18.4S, V16.8H
	WORD $0x0e217a74 // FCVTL V20.4S, V19.4H
	WORD $0x4e217a75 // FCVTL2 V21.4S, V19.8H
	F16SCORE_DOT(R8, V0, V1, V8, V9)
	F16SCORE_DOT(R9, V2, V3, V10, V11)
	F16SCORE_DOT(R10, V4, V5, V12, V13)
	F16SCORE_DOT(R11, V6, V7, V14, V15)
	SUB $1, R14
	CBNZ R14, f16score_channels

	F16SCORE_REDUCE(V0, V1, V2, V3, V4, V5, V6, V7)
	F16SCORE_REDUCE(V8, V9, V10, V11, V12, V13, V14, V15)
	F16SCORE_STORE(0, 2, 4, 6)
	F16SCORE_STORE(8, 10, 12, 14)
	ADD R6<<1, R1
	SUB $1, R7
	CBNZ R7, f16score_pair
	RET
