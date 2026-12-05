//go:build arm64

#include "textflag.h"

#define GQA4_VALUES_FMA \
	VFMLA V16.S4, V24.S4, V0.S4; \
	VFMLA V17.S4, V24.S4, V1.S4; \
	VFMLA V18.S4, V24.S4, V2.S4; \
	VFMLA V19.S4, V24.S4, V3.S4; \
	VFMLA V16.S4, V25.S4, V4.S4; \
	VFMLA V17.S4, V25.S4, V5.S4; \
	VFMLA V18.S4, V25.S4, V6.S4; \
	VFMLA V19.S4, V25.S4, V7.S4; \
	VFMLA V16.S4, V26.S4, V8.S4; \
	VFMLA V17.S4, V26.S4, V9.S4; \
	VFMLA V18.S4, V26.S4, V10.S4; \
	VFMLA V19.S4, V26.S4, V11.S4; \
	VFMLA V16.S4, V27.S4, V12.S4; \
	VFMLA V17.S4, V27.S4, V13.S4; \
	VFMLA V18.S4, V27.S4, V14.S4; \
	VFMLA V19.S4, V27.S4, V15.S4

// func gqa4WeightedValuesF32Asm(out, values, scores *float32, dim, stride, span, rows int)
TEXT ·gqa4WeightedValuesF32Asm(SB), NOSPLIT|NOFRAME, $0-56
	MOVD out+0(FP), R0
	MOVD values+8(FP), R4
	MOVD scores+16(FP), R5
	MOVD dim+24(FP), R8
	MOVD stride+32(FP), R7
	MOVD span+40(FP), R9
	MOVD rows+48(FP), R6
	LSL $2, R8, R16
	ADD R16, R0, R1
	ADD R16, R1, R2
	ADD R16, R2, R3
	LSL $2, R7
	LSL $2, R9

gqa_values_tile:
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1 (R2), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1 (R3), [V12.S4, V13.S4, V14.S4, V15.S4]
	MOVD R4, R10
	MOVD R5, R11
	ADD R9, R11, R12
	ADD R9, R12, R13
	ADD R9, R13, R14
	MOVD R6, R15

gqa_values_row:
	VLD1 (R10), [V16.S4, V17.S4, V18.S4, V19.S4]
	FMOVS.P 4(R11), F24
	FMOVS.P 4(R12), F25
	FMOVS.P 4(R13), F26
	FMOVS.P 4(R14), F27
	VDUP V24.S[0], V24.S4
	VDUP V25.S[0], V25.S4
	VDUP V26.S[0], V26.S4
	VDUP V27.S[0], V27.S4
	GQA4_VALUES_FMA
	ADD R7, R10
	SUB $1, R15
	CBNZ R15, gqa_values_row
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R1)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R2)
	VST1.P [V12.S4, V13.S4, V14.S4, V15.S4], 64(R3)
	ADD $64, R4
	SUB $16, R8
	CBNZ R8, gqa_values_tile
	RET

// func gqa4WeightedValuesF16Asm(out *float32, values *uint16, scores *float32, dim, stride, span, rows int)
TEXT ·gqa4WeightedValuesF16Asm(SB), NOSPLIT|NOFRAME, $0-56
	MOVD out+0(FP), R0
	MOVD values+8(FP), R4
	MOVD scores+16(FP), R5
	MOVD dim+24(FP), R8
	MOVD stride+32(FP), R7
	MOVD span+40(FP), R9
	MOVD rows+48(FP), R6
	LSL $2, R8, R16
	ADD R16, R0, R1
	ADD R16, R1, R2
	ADD R16, R2, R3
	LSL $1, R7
	LSL $2, R9

gqa_f16_values_tile:
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1 (R2), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1 (R3), [V12.S4, V13.S4, V14.S4, V15.S4]
	MOVD R4, R10
	MOVD R5, R11
	ADD R9, R11, R12
	ADD R9, R12, R13
	ADD R9, R13, R14
	MOVD R6, R15

gqa_f16_values_row:
	VLD1 (R10), [V20.H8, V21.H8]
	WORD $0x0e217a90 // fcvtl  v16.4s, v20.4h
	WORD $0x4e217a91 // fcvtl2 v17.4s, v20.8h
	WORD $0x0e217ab2 // fcvtl  v18.4s, v21.4h
	WORD $0x4e217ab3 // fcvtl2 v19.4s, v21.8h
	FMOVS.P 4(R11), F24
	FMOVS.P 4(R12), F25
	FMOVS.P 4(R13), F26
	FMOVS.P 4(R14), F27
	VDUP V24.S[0], V24.S4
	VDUP V25.S[0], V25.S4
	VDUP V26.S[0], V26.S4
	VDUP V27.S[0], V27.S4
	GQA4_VALUES_FMA
	ADD R7, R10
	SUB $1, R15
	CBNZ R15, gqa_f16_values_row
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R1)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R2)
	VST1.P [V12.S4, V13.S4, V14.S4, V15.S4], 64(R3)
	ADD $32, R4
	SUB $16, R8
	CBNZ R8, gqa_f16_values_tile
	RET
