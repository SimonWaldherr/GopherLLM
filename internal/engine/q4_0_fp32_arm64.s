#include "textflag.h"
#include "arm64_fp_compat.h"
#include "kquant_arm64.h"

// Q4_0: one vector lane per scalar accumulator s0..s3. Round the high
// product first, then fuse the low product exactly as in dotQ4_0F32Scalar.
#define Q40_BIAS() \
	FSUB4S(24,24,11) \
	FSUB4S(25,25,11) \
	FSUB4S(26,26,11) \
	FSUB4S(27,27,11)

// The fused QKV and gate/up paths use the original FP32 inputs.
TEXT ·dotQ4_0F32NEON(SB), NOSPLIT|NOFRAME, $0-28
	MOVD row+0(FP), R0
	MOVD x+8(FP), R1
	MOVD blocks+16(FP), R2
	VMOVI $15, V12.B16
	FMOVS ZR, F31
	FMOVS $(8.0), F11
	VDUP V11.S[0], V11.S4
	CBZ R2, done
block:
	WORD $0x7d400015 // ldr h21, [x0]
	ADD $2, R0
	VLD1.P 16(R0), [V8.B16]
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VAND V12.B16, V8.B16, V9.B16
	VUSHR $4, V8.B16, V10.B16
	VEOR V19.B16, V19.B16, V19.B16
	WORD $0x1ee242b5 // fcvt s21, h21
	QGROUP_CONVERT(V10)
	Q40_BIAS()
	FMUL4S(13,24,4)
	FMUL4S(14,25,5)
	FMUL4S(15,26,6)
	FMUL4S(16,27,7)
	QGROUP_CONVERT(V9)
	Q40_BIAS()
	VFMLA V0.S4, V24.S4, V13.S4
	VFMLA V1.S4, V25.S4, V14.S4
	VFMLA V2.S4, V26.S4, V15.S4
	VFMLA V3.S4, V27.S4, V16.S4
	FADD4S(19,19,13)
	FADD4S(19,19,14)
	FADD4S(19,19,15)
	FADD4S(19,19,16)
	WORD $0x6e33d673 // faddp v19.4s, v19.4s, v19.4s
	WORD $0x6e33d673 // faddp v19.4s, v19.4s, v19.4s
	FMADDS F19, F31, F21, F31
	SUB $1, R2
	CBNZ R2, block
done:
	FMOVS F31, ret+24(FP)
	RET
