//go:build arm64

#include "textflag.h"

// SMMLA multiplies two weight rows by two token columns, eight products
// per cell. The result lanes are row0/token0, row0/token1, row1/token0,
// row1/token1. As with SDOT, the sums fit in signed 32 bits.
#define SMMLA(D,N,M) WORD $(0x4e80a400 | (D) | ((N)<<5) | ((M)<<16))
#define SCVTF4(D) WORD $(0x4e21d800 | ((D)<<5) | (D))

// Pack two eight-byte token columns per SIMD vector. A four-token panel
// keeps the same byte count as the SDOT panel and changes its inner order.
TEXT ·q8_0Pack4I8MMAsm(SB), NOSPLIT|NOFRAME, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R4
	MOVD cols+16(FP), R5
	ADD R5, R0, R1
	ADD R5, R1, R2
	ADD R5, R2, R3
	LSR $4, R5
	CBZ R5, i8mm_pack_done
i8mm_pack:
	VLD1.P 16(R0), [V0.B16]
	VLD1.P 16(R1), [V1.B16]
	VLD1.P 16(R2), [V2.B16]
	VLD1.P 16(R3), [V3.B16]
	VZIP1 V1.D2, V0.D2, V4.D2
	VZIP1 V3.D2, V2.D2, V5.D2
	VZIP2 V1.D2, V0.D2, V6.D2
	VZIP2 V3.D2, V2.D2, V7.D2
	VST1.P [V4.B16, V5.B16, V6.B16, V7.B16], 64(R4)
	SUB $1, R5
	CBNZ R5, i8mm_pack
i8mm_pack_done:
	RET

// Each 32-column Q8_0 block has its own weight scale. Keep exactly the
// existing fused FP32 accumulation order within each 256-column group.
#define I8MM_BLOCK \
	MOVHU (R0), R8 \
	MOVHU (R1), R9 \
	FMOVS (R4)(R8<<2), F24 \
	FMOVS (R4)(R9<<2), F25 \
	VDUP V24.S[0], V24.S4 \
	VDUP V25.S[0], V25.S4 \
	VZIP1 V25.D2, V24.D2, V24.D2 \
	ADD $2, R0 \
	ADD $2, R1 \
	VLD1.P 32(R0), [V0.B16, V1.B16] \
	VLD1.P 32(R1), [V2.B16, V3.B16] \
	VEOR V12.B16, V12.B16, V12.B16 \
	VEOR V13.B16, V13.B16, V13.B16 \
	VLD1.P 64(R2), [V4.B16, V5.B16, V6.B16, V7.B16] \
	VZIP1 V2.D2, V0.D2, V8.D2 \
	VZIP2 V2.D2, V0.D2, V9.D2 \
	SMMLA(12,8,4) \
	SMMLA(13,8,5) \
	SMMLA(12,9,6) \
	SMMLA(13,9,7) \
	VLD1.P 64(R2), [V4.B16, V5.B16, V6.B16, V7.B16] \
	VZIP1 V3.D2, V1.D2, V8.D2 \
	VZIP2 V3.D2, V1.D2, V9.D2 \
	SMMLA(12,8,4) \
	SMMLA(13,8,5) \
	SMMLA(12,9,6) \
	SMMLA(13,9,7) \
	SCVTF4(12) \
	SCVTF4(13) \
	VFMLA V12.S4, V24.S4, V14.S4 \
	VFMLA V13.S4, V24.S4, V15.S4

// func q8_0Rows2Packed4I8MMAsm(row0, row1 *byte, packed *int8, scales, lut *float32, blocks int, out *float32)
TEXT ·q8_0Rows2Packed4I8MMAsm(SB), NOSPLIT|NOFRAME, $0-56
	MOVD row0+0(FP), R0
	MOVD row1+8(FP), R1
	MOVD packed+16(FP), R2
	MOVD scales+24(FP), R3
	MOVD lut+32(FP), R4
	MOVD blocks+40(FP), R5
	MOVD out+48(FP), R6
	LSL $2, R5, R7
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	CBZ R5, i8mm_done
i8mm_group:
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16
	I8MM_BLOCK
	I8MM_BLOCK
	I8MM_BLOCK
	I8MM_BLOCK
	I8MM_BLOCK
	I8MM_BLOCK
	I8MM_BLOCK
	I8MM_BLOCK
	FMOVS (R3), F24
	ADD R7, R3, R8
	FMOVS (R8), F25
	ADD R7, R8, R8
	FMOVS (R8), F26
	ADD R7, R8, R8
	FMOVS (R8), F27
	VZIP1 V25.S4, V24.S4, V24.S4
	VZIP1 V27.S4, V26.S4, V26.S4
	VDUP V24.D[0], V24.D2
	VDUP V26.D[0], V26.D2
	VFMLA V14.S4, V24.S4, V16.S4
	VFMLA V15.S4, V26.S4, V17.S4
	ADD $4, R3
	SUB $1, R5
	CBNZ R5, i8mm_group
i8mm_done:
	VZIP1 V17.D2, V16.D2, V24.D2
	VZIP2 V17.D2, V16.D2, V25.D2
	VST1 [V24.S4,V25.S4], (R6)
	RET
