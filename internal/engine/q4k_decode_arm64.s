//go:build arm64

#include "textflag.h"
#include "kquant_arm64.h"

#define SDOT(D,N,M) WORD $(0x4E809400 | ((M)<<16) | ((N)<<5) | (D))

// One group contains 32 packed bytes and two 32-element activation slices.
// Use distinct accumulators for all eight sub-blocks to expose independent
// SDOT work before the per-block reduction.
#define ROWQ4DOTS(A, AN, B, BN) \
	VLD1.P 32(R6), [V0.B16, V1.B16] \
	VAND V15.B16, V0.B16, V2.B16 \
	VAND V15.B16, V1.B16, V3.B16 \
	VUSHR $4, V0.B16, V4.B16 \
	VUSHR $4, V1.B16, V5.B16 \
	VLD1.P 32(R1), [V6.B16, V7.B16] \
	VLD1.P 32(R1), [V8.B16, V9.B16] \
	VMOVI $0, A.B16 \
	VMOVI $0, B.B16 \
	SDOT(AN, 2, 6) \
	SDOT(AN, 3, 7) \
	SDOT(BN, 4, 8) \
	SDOT(BN, 5, 9)

// func q4kRowDecodeAsm(row *byte, q8 *int8, scales, sums, lut *float32, blocks int) float32
// Scalar arithmetic deliberately matches the Go ARM64 compiler's reduction:
// 8 ordered FMADDS for minTerm; two FMULS then FMSUBS for the block value;
// one FADDS to the row total. No float reassociation or precision changes.
TEXT ·q4kRowDecodeAsm(SB), NOSPLIT|NOFRAME, $0-52
	MOVD row+0(FP), R0
	MOVD q8+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD sums+24(FP), R3
	MOVD blocks+40(FP), R4
	MOVD lut+32(FP), R5
	VMOVI $15, V15.B16
	FMOVS ZR, F28
	CBZ R4, rowdone
rowblock:
	ADD $16, R0, R6
	FMOVS ZR, F24
	MOVWU 4(R0), R14
	MOVWU 8(R0), R15
	MOVWU 12(R0), R16
	// Start the ordered minimum reduction before unpacking the dot scales.
	LSRW $4, R16, R17
	ROWQ4UNPACK(R15, R17, F12, V12, V13)
	WORD $0x4e21d98c // scvtf v12.4s, v12.4s
	WORD $0x4e21d9ad // scvtf v13.4s, v13.4s
	// Load the activation sums in pairs, using the scale lanes directly.
	// This keeps the original eight ordered scalar FMAs without shuffles.
	FLDPS 8(R3), (F2, F3)
	FLDPS 16(R3), (F4, F5)
	FLDPS 24(R3), (F6, F7)
	FLDPS.P 32(R3), (F0, F1)
	FMLAS_LANE(24, 0, 12, 0)
	FMLAS_LANE(24, 1, 12, 1)
	FMLAS_LANE(24, 2, 12, 2)
	FMLAS_LANE(24, 3, 12, 3)
	FMLAS_LANE(24, 4, 13, 0)
	FMLAS_LANE(24, 5, 13, 1)
	FMLAS_LANE(24, 6, 13, 2)
	FMLAS_LANE(24, 7, 13, 3)
	ROWQ4UNPACK(R14, R16, F10, V10, V11)
	ROWQ4DOTS(V16, 16, V17, 17)
	ROWQ4DOTS(V18, 18, V19, 19)
	ROWQ4DOTS(V20, 20, V21, 21)
	ROWQ4DOTS(V22, 22, V23, 23)
	// Pack four exact integer dots per vector and scale all eight in place.
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	VADDP V21.S4, V20.S4, V20.S4
	VADDP V23.S4, V22.S4, V22.S4
	VADDP V22.S4, V20.S4, V20.S4
	WORD $0x4eaa9e10 // mul v16.4s, v16.4s, v10.4s
	WORD $0x4eab9690 // mla v16.4s, v20.4s, v11.4s
	VADDV V16.S4, V29
	WORD $0x4e21dbbd // scvtf v29.4s, v29.4s
	MOVHU (R0), R10
	MOVHU 2(R0), R11
	FMOVS (R5)(R10<<2), F26
	FMOVS (R5)(R11<<2), F27
	FMOVS.P 4(R2), F25
	FMULS F26, F25, F25
	FMULS F29, F25, F25
	FMSUBS F27, F25, F24, F30
	FADDS F30, F28, F28
	ADD $144, R0
	SUB $1, R4
	CBNZ R4, rowblock
rowdone:
	FMOVS F28, ret+48(FP)
	RET
