#include "textflag.h"
#include "arm64_fp_compat.h"
#include "kquant_arm64.h"

#define SCVTF4S(D, N) WORD $(0x4e21d800 | ((N)<<5) | (D))

// V6 holds the current scale, V7 the minimum. Each pair of 16-byte
// vectors spans one 32-weight sub-block in the output.
#define Q4_STORE(Q) \
	QGROUP_CONVERT(Q) \
	FMUL4S(24, 6, 24) \
	FMUL4S(25, 6, 25) \
	FMUL4S(26, 6, 26) \
	FMUL4S(27, 6, 27) \
	FSUB4S(24, 24, 7) \
	FSUB4S(25, 25, 7) \
	FSUB4S(26, 26, 7) \
	FSUB4S(27, 27, 7) \
	VST1.P [V24.S4, V25.S4, V26.S4, V27.S4], 64(R1)

#define Q4_PAIR(SCALES, MINS, I, J) \
	VLD1.P 32(R0), [V0.B16, V1.B16] \
	VAND V15.B16, V0.B16, V2.B16 \
	VAND V15.B16, V1.B16, V3.B16 \
	VUSHR $4, V0.B16, V4.B16 \
	VUSHR $4, V1.B16, V5.B16 \
	VDUP SCALES.S[I], V6.S4 \
	VDUP MINS.S[I], V7.S4 \
	Q4_STORE(V2) \
	Q4_STORE(V3) \
	VDUP SCALES.S[J], V6.S4 \
	VDUP MINS.S[J], V7.S4 \
	Q4_STORE(V4) \
	Q4_STORE(V5)

TEXT ·dequantQ4KNEON(SB), NOSPLIT|NOFRAME, $0-32
	MOVD row+0(FP), R0
	MOVD out+8(FP), R1
	MOVD lut+16(FP), R2
	MOVD blocks+24(FP), R3
	VMOVI $15, V15.B16
	CBZ R3, q4_done
q4_block:
	MOVHU (R0), R4
	MOVHU 2(R0), R5
	FMOVS (R2)(R4<<2), F8
	FMOVS (R2)(R5<<2), F9
	VDUP V8.S[0], V8.S4
	VDUP V9.S[0], V9.S4
	MOVWU 4(R0), R14
	MOVWU 8(R0), R15
	MOVWU 12(R0), R16
	ADD $16, R0
	ROWQ4UNPACK(R14, R16, F10, V10, V11)
	LSRW $4, R16, R16
	ROWQ4UNPACK(R15, R16, F12, V12, V13)
	SCVTF4S(10, 10)
	SCVTF4S(11, 11)
	SCVTF4S(12, 12)
	SCVTF4S(13, 13)
	FMUL4S(10, 8, 10)
	FMUL4S(11, 8, 11)
	FMUL4S(12, 9, 12)
	FMUL4S(13, 9, 13)
	Q4_PAIR(V10, V12, 0, 1)
	Q4_PAIR(V10, V12, 2, 3)
	Q4_PAIR(V11, V13, 0, 1)
	Q4_PAIR(V11, V13, 2, 3)
	SUB $1, R3
	CBNZ R3, q4_block
q4_done:
	RET

// Each Q6_K scale applies to 16 consecutive values. Subtract the
// unsigned zero point exactly before applying the signed scale.
#define Q6_STORE(SCALES, I) \
	VDUP SCALES.S[I], V6.S4 \
	QGROUP_CONVERT(V16) \
	FSUB4S(24, 24, 7) \
	FSUB4S(25, 25, 7) \
	FSUB4S(26, 26, 7) \
	FSUB4S(27, 27, 7) \
	FMUL4S(24, 6, 24) \
	FMUL4S(25, 6, 25) \
	FMUL4S(26, 6, 26) \
	FMUL4S(27, 6, 27) \
	VST1.P [V24.S4, V25.S4, V26.S4, V27.S4], 64(R1)

TEXT ·dequantQ6KNEON(SB), NOSPLIT|NOFRAME, $0-32
	MOVD row+0(FP), R0
	MOVD out+8(FP), R1
	MOVD lut+16(FP), R2
	MOVD blocks+24(FP), R3
	VMOVI $15, V20.B16
	VMOVI $48, V21.B16
	MOVD $0x42000000, R4 // 32.0f
	VDUP R4, V7.S4
	CBZ R3, q6_done
q6_block:
	MOVHU 208(R0), R4
	FMOVS (R2)(R4<<2), F10
	VDUP V10.S[0], V10.S4
	ADD $128, R0, R5
	ADD $192, R0, R6
	MOVD $2, R7
q6_half:
	VLD1.P 64(R0), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 32(R5), [V4.B16, V5.B16]
	VLD1.P 8(R6), [V8.B8]
	WORD $0x0f08a508 // sshll  v8.8h, v8.8b, #0
	WORD $0x4f10a509 // sshll2 v9.4s, v8.8h, #0
	WORD $0x0f10a508 // sshll  v8.4s, v8.4h, #0
	SCVTF4S(8, 8)
	SCVTF4S(9, 9)
	FMUL4S(8, 10, 8)
	FMUL4S(9, 10, 9)
	ROWQ6LO(V0, V4, 4)
	Q6_STORE(V8, 0)
	ROWQ6LO(V1, V5, 4)
	Q6_STORE(V8, 1)
	ROWQ6LO(V2, V4, 2)
	Q6_STORE(V8, 2)
	ROWQ6LO(V3, V5, 2)
	Q6_STORE(V8, 3)
	ROWQ6HI(V0, V4)
	Q6_STORE(V9, 0)
	ROWQ6HI(V1, V5)
	Q6_STORE(V9, 1)
	ROWQ6HILAST(V2, V4)
	Q6_STORE(V9, 2)
	ROWQ6HILAST(V3, V5)
	Q6_STORE(V9, 3)
	SUB $1, R7
	CBNZ R7, q6_half
	ADD $82, R0 // Skip the high plane, signed scales and binary16 delta.
	SUB $1, R3
	CBNZ R3, q6_block
q6_done:
	RET
