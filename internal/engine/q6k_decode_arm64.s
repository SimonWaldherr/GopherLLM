//go:build arm64
#include "textflag.h"
#include "arm64_fp_compat.h"
#include "kquant_arm64.h"
#define SDOT(D,N,M) WORD $(0x4E809400 | ((M)<<16) | ((N)<<5) | (D))

// Q6_K x Q8_K: keep the unpack, signed scales, offset and row sum in
// registers. The scalar FMAs follow q6kDotQ8KRowBlock exactly.
// Pack four exact integer dots per vector; apply signed scales together.
#define ROWQ6EMIT(ACT, D, DST) \
	VMOVI $0, DST.B16 \
	SDOT(D, 16, ACT)

// func q6kRowDecodeAsm(row *byte, q8 *int8, scales, sums *float32, blocks int) float32
TEXT ·q6kRowDecodeAsm(SB), NOSPLIT|NOFRAME, $0-44
	MOVD row+0(FP), R8
	MOVD q8+8(FP), R2
	MOVD scales+16(FP), R6
	MOVD sums+24(FP), R5
	MOVD blocks+32(FP), R9
	FMOVS ZR, F31
	VMOVI $15, V20.B16
	VMOVI $48, V21.B16
	CBZ R9, rowdone
rowblock:
	MOVD R8, R0
	ADD $128, R8, R1
	ADD $192, R8, R3
	MOVD $2, R4
	VMOVI $0, V30.B16
	FMOVS ZR, F26
rowhalf:
	// Keep the signed integer scales in V24/V25 and float copies in
	// V27/V28. Start the ordered reduction into F26 before unpacking
	// the quants so the independent SDOT work can overlap it.
	VLD1.P 8(R3), [V24.B8]
	WORD $0x0f08a718 // sshll  v24.8h, v24.8b, #0
	WORD $0x4f10a719 // sshll2 v25.4s, v24.8h, #0
	WORD $0x0f10a718 // sshll  v24.4s, v24.4h, #0
	WORD $0x4e21db1b // scvtf v27.4s,v24.4s
	WORD $0x4e21db3c // scvtf v28.4s,v25.4s
	// Load the activation sums in pairs, using the scale lanes directly.
	// This keeps the original eight ordered scalar FMAs without shuffles.
	FLDPS 8(R5), (F2, F3)
	FLDPS 16(R5), (F4, F5)
	FLDPS 24(R5), (F6, F7)
	FLDPS.P 32(R5), (F0, F1)
	FMLAS_LANE(26, 0, 27, 0)
	FMLAS_LANE(26, 1, 27, 1)
	FMLAS_LANE(26, 2, 27, 2)
	FMLAS_LANE(26, 3, 27, 3)
	FMLAS_LANE(26, 4, 28, 0)
	FMLAS_LANE(26, 5, 28, 1)
	FMLAS_LANE(26, 6, 28, 2)
	FMLAS_LANE(26, 7, 28, 3)

	// ql[0:32] -> V0,V1 (the l and l+16 positions); ql[32:64] -> V2,V3.
	FLDPQ (R0), (F0, F1)
	FLDPQ 32(R0), (F2, F3)
	ADD $64, R0
	// qh[0:32] -> V4,V5.
	FLDPQ.P 32(R1), (F4, F5)
	// 128 activations -> V6..V13, in the order q1,q2,q3,q4 consume them.
	FLDPQ (R2), (F6, F7)
	FLDPQ 32(R2), (F8, F9)
	FLDPQ 64(R2), (F10, F11)
	FLDPQ 96(R2), (F12, F13)
	ADD $128, R2

	// group 0 (q1): low nibble of ql[l], qh field at bit 0.
	ROWQ6LO(V0, V4, 4)
	ROWQ6EMIT(6, 14, V14)
	ROWQ6LO(V1, V5, 4)
	ROWQ6EMIT(7, 15, V15)

	// group 1 (q2): low nibble of ql[l+32], qh field at bit 2.
	ROWQ6LO(V2, V4, 2)
	ROWQ6EMIT(8, 18, V18)
	ROWQ6LO(V3, V5, 2)
	ROWQ6EMIT(9, 19, V19)

	// group 2 (q3): high nibble of ql[l], qh field at bit 4.
	ROWQ6HI(V0, V4)
	ROWQ6EMIT(10, 22, V22)
	ROWQ6HI(V1, V5)
	ROWQ6EMIT(11, 23, V23)

	// group 3 (q4): high nibble of ql[l+32], qh field at bit 6.
	ROWQ6HILAST(V2, V4)
	ROWQ6EMIT(12, 27, V27)
	ROWQ6HILAST(V3, V5)
	ROWQ6EMIT(13, 28, V28)

	// Pairwise integer reductions pack four sub-block dots directly. Integer
	// addition is exact here; the offset FMA and float row reduction stay ordered.
	VADDP V15.S4, V14.S4, V14.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V14.S4, V14.S4
	VADDP V23.S4, V22.S4, V22.S4
	VADDP V28.S4, V27.S4, V27.S4
	VADDP V27.S4, V22.S4, V15.S4
	// Accumulate both sets of four scaled dots directly into V30.
	MLA4S(30, 14, 24)
	MLA4S(30, 15, 25)
	SUB $1, R4
	CBNZ R4, rowhalf
	WORD $0x7d41a11b // ldr h27, [x8, #208]
	WORD $0x1ee2437b // fcvt s27, h27
	FMOVS.P 4(R6), F28
	VADDV V30.S4, V29
	WORD $0x4e21dbbd // scvtf v29.4s,v29.4s
	FNMSUBS F29, F26, F28, F28
	FMADDS F28, F31, F27, F31
	ADD $210, R8
	SUB $1, R9
	CBNZ R9, rowblock
rowdone:
	FMOVS F31, ret+40(FP)
	RET
