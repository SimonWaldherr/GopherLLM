//go:build arm64

#include "textflag.h"
#include "kquant_arm64.h"
#include "arm64_fp_compat.h"
#define FADDP4S(D, N, M) WORD $(0x6e20d400 | ((M)<<16) | ((N)<<5) | (D))

// Float32 dot product
// func dotF32(a, b []float32) float32
TEXT ·dotF32(SB), NOSPLIT|NOFRAME, $0-52
	MOVD a_base+0(FP), R0
	MOVD a_len+8(FP), R2
	MOVD b_base+24(FP), R1
	MOVD b_len+32(FP), R3
	CMP R3, R2
	BLS min_done
	MOVD R3, R2

min_done:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	FMOVS $(1.0), F31
	VDUP V31.S[0], V31.S4
	CBZ R2, reduce
	CMP $16, R2
	BLT reduce

loop16:
	VLD1.P 16(R0), [V1.S4]
	VLD1.P 16(R1), [V2.S4]
	VFMLA V1.S4, V2.S4, V0.S4
	VLD1.P 16(R0), [V3.S4]
	VLD1.P 16(R1), [V4.S4]
	VFMLA V3.S4, V4.S4, V9.S4
	VLD1.P 16(R0), [V5.S4]
	VLD1.P 16(R1), [V6.S4]
	VFMLA V5.S4, V6.S4, V10.S4
	VLD1.P 16(R0), [V7.S4]
	VLD1.P 16(R1), [V8.S4]
	VFMLA V7.S4, V8.S4, V11.S4
	SUB $16, R2, R2
	CMP $16, R2
	BGE loop16

reduce:
	VFMLA V9.S4, V31.S4, V0.S4
	VFMLA V10.S4, V31.S4, V0.S4
	VFMLA V11.S4, V31.S4, V0.S4
	// Preserve (lane0+lane1)+(lane2+lane3), without SIMD/GPR transfers.
	// Go 1.25 requires the raw encoding for FADDP V0.4S, V0.4S, V0.4S.
	WORD $0x6e20d400
	WORD $0x6e20d400
	CBZ R2, done

tail:
	FMOVS.P 4(R0), F4
	FMOVS.P 4(R1), F5
	FMULS F5, F4, F4
	FADDS F4, F0
	SUB $1, R2, R2
	CBNZ R2, tail

done:
	FMOVS F0, ret+48(FP)
	RET

// Quantized dot products
// NEON kernels for K-quant dot products.
//
// WORD-encoded instructions (mnemonics unsupported by the Go assembler):
//   ucvtf vN.4s, vN.4s = 0x6E21D800 | N<<5 | N
//   fadd  vd.4s, vn.4s, vm.4s = 0x4E20D400 | m<<16 | n<<5 | d
//   faddp vd.4s, vn.4s, vm.4s = 0x6E20D400 | m<<16 | n<<5 | d

// QGROUP dot-multiplies one register of 16 quantized byte values (Vq)
// against 16 sequential floats streamed from R1, accumulating into the
// float accumulators Va and Vb. Temps: V22-V29.
#define QGROUP(Vq, Va, Vb) \
	QGROUP_CONVERT(Vq) \
	VLD1.P 32(R1), [V22.S4, V23.S4] \
	VLD1.P 32(R1), [V28.S4, V29.S4] \
	VFMLA  V22.S4, V24.S4, Va.S4    \
	VFMLA  V23.S4, V25.S4, Vb.S4    \
	VFMLA  V28.S4, V26.S4, Va.S4    \
	VFMLA  V29.S4, V27.S4, Vb.S4

// func q4kQDots8(q *byte, x *float32, qdots *float32)
//
// q points at the 128 packed nibble bytes of one Q4_K block, x at the 256
// matching activations. Writes 8 sub-block dot products (sum of q*x over 32
// elements, q unsigned 0..15) to qdots, in sub-block order.
TEXT ·q4kQDots8(SB), NOSPLIT|NOFRAME, $0-24
	MOVD  q+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  qdots+16(FP), R2
	VMOVI $15, V31.B16
	MOVD  $4, R3

q4k_step:
	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND   V31.B16, V16.B16, V18.B16
	VAND   V31.B16, V17.B16, V19.B16
	VUSHR  $4, V16.B16, V20.B16
	VUSHR  $4, V17.B16, V21.B16
	VEOR   V0.B16, V0.B16, V0.B16
	VEOR   V1.B16, V1.B16, V1.B16
	VEOR   V2.B16, V2.B16, V2.B16
	VEOR   V3.B16, V3.B16, V3.B16

	QGROUP(V18, V0, V1) // low nibbles, x[0:16]
	QGROUP(V19, V0, V1) // low nibbles, x[16:32]
	QGROUP(V20, V2, V3) // high nibbles, x[32:48]
	QGROUP(V21, V2, V3) // high nibbles, x[48:64]

	WORD  $0x4E21D400 // fadd  v0.4s, v0.4s, v1.4s
	WORD  $0x4E23D442 // fadd  v2.4s, v2.4s, v3.4s
	WORD  $0x6E22D400 // faddp v0.4s, v0.4s, v2.4s
	WORD  $0x6E20D400 // faddp v0.4s, v0.4s, v0.4s
	FMOVD F0, (R2)
	ADD   $8, R2
	SUB   $1, R3, R3
	CBNZ  R3, q4k_step
	RET

// A table lookup zero-extends four bytes at once. Out-of-range byte
// indices zero all but the low byte in each 32-bit lane.
DATA spreadQuants<>+0(SB)/4, $0xffffff00
DATA spreadQuants<>+4(SB)/4, $0xffffff01
DATA spreadQuants<>+8(SB)/4, $0xffffff02
DATA spreadQuants<>+12(SB)/4, $0xffffff03
DATA spreadQuants<>+16(SB)/4, $0xffffff04
DATA spreadQuants<>+20(SB)/4, $0xffffff05
DATA spreadQuants<>+24(SB)/4, $0xffffff06
DATA spreadQuants<>+28(SB)/4, $0xffffff07
DATA spreadQuants<>+32(SB)/4, $0xffffff08
DATA spreadQuants<>+36(SB)/4, $0xffffff09
DATA spreadQuants<>+40(SB)/4, $0xffffff0a
DATA spreadQuants<>+44(SB)/4, $0xffffff0b
DATA spreadQuants<>+48(SB)/4, $0xffffff0c
DATA spreadQuants<>+52(SB)/4, $0xffffff0d
DATA spreadQuants<>+56(SB)/4, $0xffffff0e
DATA spreadQuants<>+60(SB)/4, $0xffffff0f
GLOBL spreadQuants<>(SB), RODATA|NOPTR, $64

#define SPREAD_QUANTS(Q, A, B, C, D) \
	VTBL A.B16, [Q.B16], V24.B16 \
	VTBL B.B16, [Q.B16], V25.B16 \
	VTBL C.B16, [Q.B16], V26.B16 \
	VTBL D.B16, [Q.B16], V27.B16 \
	QGROUP_FLOAT()

#define Q4_PAIR_MUL(Vq, Va, Vb) \
	SPREAD_QUANTS(Vq, V20, V21, V22, V23) \
	VFMLA V4.S4, V24.S4, Va.S4 \
	VFMLA V5.S4, V25.S4, Vb.S4 \
	VFMLA V6.S4, V26.S4, Va.S4 \
	VFMLA V7.S4, V27.S4, Vb.S4

// Compute the same eight sub-block dots for two rows. Each 16-float
// activation group is loaded once and used by both rows' own accumulators.
TEXT ·q4kQDots8Pair(SB), NOSPLIT|NOFRAME, $0-40
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD x+16(FP), R2
	MOVD da+24(FP), R3
	MOVD db+32(FP), R4
	MOVD $4, R5
	VMOVI $15, V31.B16
	MOVD $spreadQuants<>(SB), R8
	VLD1 (R8), [V20.B16, V21.B16, V22.B16, V23.B16]
q4_pair_step:
	VLD1.P 32(R0), [V12.B16, V13.B16]
	VLD1.P 32(R1), [V16.B16, V17.B16]
	VUSHR $4, V12.B16, V14.B16
	VUSHR $4, V13.B16, V15.B16
	VUSHR $4, V16.B16, V18.B16
	VUSHR $4, V17.B16, V19.B16
	VAND V31.B16, V12.B16, V12.B16
	VAND V31.B16, V13.B16, V13.B16
	VAND V31.B16, V16.B16, V16.B16
	VAND V31.B16, V17.B16, V17.B16
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	Q4_PAIR_MUL(V12,V0,V1)
	Q4_PAIR_MUL(V16,V8,V9)
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	Q4_PAIR_MUL(V13,V0,V1)
	Q4_PAIR_MUL(V17,V8,V9)
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	Q4_PAIR_MUL(V14,V2,V3)
	Q4_PAIR_MUL(V18,V10,V11)
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	Q4_PAIR_MUL(V15,V2,V3)
	Q4_PAIR_MUL(V19,V10,V11)
	WORD $0x4E21D400 // fadd v0.4s, v0.4s, v1.4s
	WORD $0x4E23D442 // fadd v2.4s, v2.4s, v3.4s
	WORD $0x6E22D400 // faddp v0.4s, v0.4s, v2.4s
	WORD $0x6E20D400 // faddp v0.4s, v0.4s, v0.4s
	WORD $0x4E29D508 // fadd v8.4s, v8.4s, v9.4s
	WORD $0x4E2BD54A // fadd v10.4s, v10.4s, v11.4s
	WORD $0x6E2AD508 // faddp v8.4s, v8.4s, v10.4s
	WORD $0x6E28D508 // faddp v8.4s, v8.4s, v8.4s
	FMOVD F0, (R3)
	FMOVD F8, (R4)
	ADD $8, R3
	ADD $8, R4
	SUB $1, R5, R5
	CBNZ R5, q4_pair_step
	RET

// Eight FP32 dots for a Q5_K block. qh holds the high bit for all eight
// groups. Consume two bit planes per packed low/high-nibble pair.
TEXT ·q5kQDots8(SB), NOSPLIT|NOFRAME, $0-32
	MOVD q+0(FP), R0
	MOVD qh+8(FP), R4
	MOVD x+16(FP), R1
	MOVD qdots+24(FP), R2
	VLD1 (R4), [V4.B16, V5.B16]
	VMOVI $15, V31.B16
	VMOVI $16, V30.B16
	MOVD $4, R3

q5k_step:
	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND  V31.B16, V16.B16, V18.B16
	VAND  V31.B16, V17.B16, V19.B16
	VUSHR $4, V16.B16, V20.B16
	VUSHR $4, V17.B16, V21.B16
	VSHL  $4, V4.B16, V6.B16
	VSHL  $4, V5.B16, V7.B16
	VSHL  $3, V4.B16, V8.B16
	VSHL  $3, V5.B16, V9.B16
	VAND  V30.B16, V6.B16, V6.B16
	VAND  V30.B16, V7.B16, V7.B16
	VAND  V30.B16, V8.B16, V8.B16
	VAND  V30.B16, V9.B16, V9.B16
	VORR  V6.B16, V18.B16, V18.B16
	VORR  V7.B16, V19.B16, V19.B16
	VORR  V8.B16, V20.B16, V20.B16
	VORR  V9.B16, V21.B16, V21.B16
	VUSHR $2, V4.B16, V4.B16
	VUSHR $2, V5.B16, V5.B16
	VEOR  V0.B16, V0.B16, V0.B16
	VEOR  V1.B16, V1.B16, V1.B16
	VEOR  V2.B16, V2.B16, V2.B16
	VEOR  V3.B16, V3.B16, V3.B16

	QGROUP(V18, V0, V1)
	QGROUP(V19, V0, V1)
	QGROUP(V20, V2, V3)
	QGROUP(V21, V2, V3)

	WORD  $0x4E21D400 // fadd  v0.4s, v0.4s, v1.4s
	WORD  $0x4E23D442 // fadd  v2.4s, v2.4s, v3.4s
	WORD  $0x6E22D400 // faddp v0.4s, v0.4s, v2.4s
	WORD  $0x6E20D400 // faddp v0.4s, v0.4s, v0.4s
	FMOVD F0, (R2)
	ADD   $8, R2
	SUB   $1, R3
	CBNZ  R3, q5k_step
	RET

// func q4kDotPrepared(q *byte, x *float32, scales *float32, mins *float32, xsums *float32, blocks int) float32
//
// q points at the first block's 128 packed nibble bytes (row block + 16).
// scales/mins/xsums contain 8 floats per 256-value block.
TEXT ·q4kDotPrepared(SB), NOSPLIT|NOFRAME, $0-52
	MOVD  q+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  scales+16(FP), R2
	MOVD  mins+24(FP), R3
	MOVD  xsums+32(FP), R4
	MOVD  blocks+40(FP), R5
	VEOR  V30.B16, V30.B16, V30.B16
	VMOVI $15, V31.B16
	CBZ   R5, q4kprep_done

q4kprep_block:
	MOVD $4, R8

q4kprep_step:
	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND   V31.B16, V16.B16, V18.B16
	VAND   V31.B16, V17.B16, V19.B16
	VUSHR  $4, V16.B16, V20.B16
	VUSHR  $4, V17.B16, V21.B16
	VEOR   V0.B16, V0.B16, V0.B16
	VEOR   V1.B16, V1.B16, V1.B16
	VEOR   V2.B16, V2.B16, V2.B16
	VEOR   V3.B16, V3.B16, V3.B16

	QGROUP(V18, V0, V1)
	QGROUP(V19, V0, V1)
	QGROUP(V20, V2, V3)
	QGROUP(V21, V2, V3)

	WORD $0x4E21D400 // fadd  v0.4s, v0.4s, v1.4s
	WORD $0x4E23D442 // fadd  v2.4s, v2.4s, v3.4s
	WORD $0x6E22D400 // faddp v0.4s, v0.4s, v2.4s
	WORD $0x6E20D400 // faddp v0.4s, v0.4s, v0.4s

	VMOV      V0.S[0], R6
	VMOV      V0.S[1], R7
	FMOVS     R6, F4
	FMOVS     R7, F5
	FMOVS.P   4(R2), F6
	FMOVS.P   4(R2), F7
	FMOVS.P   4(R3), F8
	FMOVS.P   4(R3), F9
	FMOVS.P   4(R4), F10
	FMOVS.P   4(R4), F11
	FMULS     F6, F4, F4
	FMULS     F7, F5, F5
	FMULS     F10, F8, F8
	FMULS     F11, F9, F9
	FSUBS     F8, F4, F4
	FSUBS     F9, F5, F5
	FADDS     F4, F30
	FADDS     F5, F30
	SUB       $1, R8, R8
	CBNZ      R8, q4kprep_step

	ADD $16, R0
	SUB $1, R5, R5
	CBNZ R5, q4kprep_block

q4kprep_done:
	FMOVS F30, ret+48(FP)
	RET

// Each Q6_K scale covers 16 activations. Use the same two independent
// four-lane accumulators as QGROUP, then reduce four sub-blocks together.
#define Q6_DOT(A, B) \
	SPREAD_QUANTS(V16, V6, V7, V18, V19) \
	VLD1.P 64(R1), [V28.S4, V29.S4, V30.S4, V31.S4] \
	VEOR A.B16, A.B16, A.B16 \
	VEOR B.B16, B.B16, B.B16 \
	VFMLA V28.S4, V24.S4, A.S4 \
	VFMLA V29.S4, V25.S4, B.S4 \
	VFMLA V30.S4, V26.S4, A.S4 \
	VFMLA V31.S4, V27.S4, B.S4

#define Q6_REDUCE() \
	FADD4S(8, 8, 9) \
	FADD4S(10, 10, 11) \
	FADD4S(12, 12, 13) \
	FADD4S(14, 14, 15) \
	FADDP4S(8, 8, 10) \
	FADDP4S(12, 12, 14) \
	FADDP4S(8, 8, 12) \
	VST1.P [V8.S4], 16(R2)

// func q6kQDots16(ql *byte, qh *byte, x *float32, qdots *float32)
// Return unsigned dots in scale order. The caller applies the -32 offset.
TEXT ·q6kQDots16(SB), NOSPLIT|NOFRAME, $0-32
	MOVD ql+0(FP), R0
	MOVD qh+8(FP), R4
	MOVD x+16(FP), R1
	MOVD qdots+24(FP), R2
	VMOVI $15, V20.B16
	VMOVI $48, V21.B16
	MOVD $2, R3

	MOVD $spreadQuants<>(SB), R8
	VLD1.P 32(R8), [V6.B16, V7.B16]
	VLD1 (R8), [V18.B16, V19.B16]
q6k_step:
	VLD1.P 64(R0), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 32(R4), [V4.B16, V5.B16]
	ROWQ6LO(V0, V4, 4)
	Q6_DOT(V8, V9)
	ROWQ6LO(V1, V5, 4)
	Q6_DOT(V10, V11)
	ROWQ6LO(V2, V4, 2)
	Q6_DOT(V12, V13)
	ROWQ6LO(V3, V5, 2)
	Q6_DOT(V14, V15)
	Q6_REDUCE()
	ROWQ6HI(V0, V4)
	Q6_DOT(V8, V9)
	ROWQ6HI(V1, V5)
	Q6_DOT(V10, V11)
	ROWQ6HILAST(V2, V4)
	Q6_DOT(V12, V13)
	ROWQ6HILAST(V3, V5)
	Q6_DOT(V14, V15)
	Q6_REDUCE()
	SUB $1, R3
	CBNZ R3, q6k_step
	RET

// func sumF32Groups32(x *float32, out *float32, groups int)
//
// Writes out[g] = sum(x[g*32:(g+1)*32]).
TEXT ·sumF32Groups32(SB), NOSPLIT|NOFRAME, $0-24
	MOVD  x+0(FP), R0
	MOVD  out+8(FP), R1
	MOVD  groups+16(FP), R2
	CBZ   R2, sum32_done

sum32_loop:
	VEOR   V0.B16, V0.B16, V0.B16
	VLD1.P 16(R0), [V1.S4]
	WORD   $0x4E21D400 // fadd v0.4s, v0.4s, v1.4s
	VLD1.P 16(R0), [V2.S4]
	WORD   $0x4E22D400 // fadd v0.4s, v0.4s, v2.4s
	VLD1.P 16(R0), [V3.S4]
	WORD   $0x4E23D400 // fadd v0.4s, v0.4s, v3.4s
	VLD1.P 16(R0), [V4.S4]
	WORD   $0x4E24D400 // fadd v0.4s, v0.4s, v4.4s
	VLD1.P 16(R0), [V5.S4]
	WORD   $0x4E25D400 // fadd v0.4s, v0.4s, v5.4s
	VLD1.P 16(R0), [V6.S4]
	WORD   $0x4E26D400 // fadd v0.4s, v0.4s, v6.4s
	VLD1.P 16(R0), [V7.S4]
	WORD   $0x4E27D400 // fadd v0.4s, v0.4s, v7.4s
	VLD1.P 16(R0), [V8.S4]
	WORD   $0x4E28D400 // fadd v0.4s, v0.4s, v8.4s
	WORD   $0x6E20D400 // faddp v0.4s, v0.4s, v0.4s
	WORD   $0x6E20D400 // faddp v0.4s, v0.4s, v0.4s
	FMOVS  F0, (R1)
	ADD    $4, R1
	SUB    $1, R2, R2
	CBNZ   R2, sum32_loop

sum32_done:
	RET

// func sumF32Groups16(x *float32, out *float32, groups int)
//
// Writes out[g] = sum(x[g*16:(g+1)*16]).
TEXT ·sumF32Groups16(SB), NOSPLIT|NOFRAME, $0-24
	MOVD  x+0(FP), R0
	MOVD  out+8(FP), R1
	MOVD  groups+16(FP), R2
	CBZ   R2, sum16_done

sum16_loop:
	VEOR   V0.B16, V0.B16, V0.B16
	VLD1.P 16(R0), [V1.S4]
	WORD   $0x4E21D400 // fadd v0.4s, v0.4s, v1.4s
	VLD1.P 16(R0), [V2.S4]
	WORD   $0x4E22D400 // fadd v0.4s, v0.4s, v2.4s
	VLD1.P 16(R0), [V3.S4]
	WORD   $0x4E23D400 // fadd v0.4s, v0.4s, v3.4s
	VLD1.P 16(R0), [V4.S4]
	WORD   $0x4E24D400 // fadd v0.4s, v0.4s, v4.4s
	WORD   $0x6E20D400 // faddp v0.4s, v0.4s, v0.4s
	WORD   $0x6E20D400 // faddp v0.4s, v0.4s, v0.4s
	FMOVS  F0, (R1)
	ADD    $4, R1
	SUB    $1, R2, R2
	CBNZ   R2, sum16_loop

sum16_done:
	RET

// Vector operations
// func axpyF32(out []float32, alpha float32, x []float32)
TEXT ·axpyF32(SB), NOSPLIT|NOFRAME, $0-56
	MOVD out_base+0(FP), R0
	MOVD R0, R4
	MOVD out_len+8(FP), R2
	FMOVS alpha+24(FP), F31
	MOVD x_base+32(FP), R1
	MOVD x_len+40(FP), R3
	CMP R3, R2
	BLS axpy_min_done
	MOVD R3, R2

axpy_min_done:
	VDUP V31.S[0], V31.S4
	CMP $16, R2
	BLT axpy_loop4_start

axpy_loop16:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VLD1.P 16(R0), [V2.S4]
	VLD1.P 16(R1), [V3.S4]
	VLD1.P 16(R0), [V4.S4]
	VLD1.P 16(R1), [V5.S4]
	VLD1.P 16(R0), [V6.S4]
	VLD1.P 16(R1), [V7.S4]
	VFMLA V1.S4, V31.S4, V0.S4
	VFMLA V3.S4, V31.S4, V2.S4
	VFMLA V5.S4, V31.S4, V4.S4
	VFMLA V7.S4, V31.S4, V6.S4
	VST1.P [V0.S4], 16(R4)
	VST1.P [V2.S4], 16(R4)
	VST1.P [V4.S4], 16(R4)
	VST1.P [V6.S4], 16(R4)
	SUB $16, R2, R2
	CMP $16, R2
	BGE axpy_loop16

axpy_loop4_start:
	CMP $4, R2
	BLT axpy_tail

axpy_loop4:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VFMLA V1.S4, V31.S4, V0.S4
	VST1.P [V0.S4], 16(R4)
	SUB $4, R2, R2
	CMP $4, R2
	BGE axpy_loop4

axpy_tail:
	CBZ R2, axpy_done
	FMOVS.P 4(R0), F0
	FMOVS.P 4(R1), F1
	FMULS F31, F1, F1
	FADDS F1, F0
	FMOVS.P F0, 4(R4)
	SUB $1, R2, R2
	B axpy_tail

axpy_done:
	RET

// func scaleF32(out []float32, alpha float32)
TEXT ·scaleF32(SB), NOSPLIT|NOFRAME, $0-28
	MOVD out_base+0(FP), R0
	MOVD R0, R4
	MOVD out_len+8(FP), R2
	FMOVS alpha+24(FP), F31
	VDUP V31.S[0], V31.S4
	CMP $16, R2
	BLT scale_loop4_start

scale_loop16:
	VLD1.P 16(R0), [V4.S4]
	VLD1.P 16(R0), [V5.S4]
	VLD1.P 16(R0), [V6.S4]
	VLD1.P 16(R0), [V7.S4]
	WORD   $0x6E3FDC84 // fmul v4.4s, v4.4s, v31.4s
	WORD   $0x6E3FDCA5 // fmul v5.4s, v5.4s, v31.4s
	WORD   $0x6E3FDCC6 // fmul v6.4s, v6.4s, v31.4s
	WORD   $0x6E3FDCE7 // fmul v7.4s, v7.4s, v31.4s
	VST1.P [V4.S4], 16(R4)
	VST1.P [V5.S4], 16(R4)
	VST1.P [V6.S4], 16(R4)
	VST1.P [V7.S4], 16(R4)
	SUB $16, R2, R2
	CMP $16, R2
	BGE scale_loop16

scale_loop4_start:
	CMP $4, R2
	BLT scale_tail

scale_loop4:
	VLD1.P 16(R0), [V0.S4]
	WORD   $0x6E3FDC00 // fmul v0.4s, v0.4s, v31.4s
	VST1.P [V0.S4], 16(R4)
	SUB $4, R2, R2
	CMP $4, R2
	BGE scale_loop4

scale_tail:
	CBZ R2, scale_done
	FMOVS.P 4(R0), F0
	FMULS F31, F0, F0
	FMOVS.P F0, 4(R4)
	SUB $1, R2, R2
	B scale_tail

scale_done:
	RET

// func scaleAddF32(out []float32, alpha float32, x []float32)
TEXT ·scaleAddF32(SB), NOSPLIT|NOFRAME, $0-56
	MOVD out_base+0(FP), R0
	MOVD R0, R4
	MOVD out_len+8(FP), R2
	FMOVS alpha+24(FP), F31
	MOVD x_base+32(FP), R1
	MOVD x_len+40(FP), R3
	CMP R3, R2
	BLS scaleadd_min_done
	MOVD R3, R2

scaleadd_min_done:
	VDUP V31.S[0], V31.S4
	CMP $16, R2
	BLT scaleadd_loop4_start

scaleadd_loop16:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VLD1.P 16(R0), [V2.S4]
	VLD1.P 16(R1), [V3.S4]
	VLD1.P 16(R0), [V4.S4]
	VLD1.P 16(R1), [V5.S4]
	VLD1.P 16(R0), [V6.S4]
	VLD1.P 16(R1), [V7.S4]
	VFMLA V0.S4, V31.S4, V1.S4
	VFMLA V2.S4, V31.S4, V3.S4
	VFMLA V4.S4, V31.S4, V5.S4
	VFMLA V6.S4, V31.S4, V7.S4
	VST1.P [V1.S4], 16(R4)
	VST1.P [V3.S4], 16(R4)
	VST1.P [V5.S4], 16(R4)
	VST1.P [V7.S4], 16(R4)
	SUB $16, R2, R2
	CMP $16, R2
	BGE scaleadd_loop16

scaleadd_loop4_start:
	CMP $4, R2
	BLT scaleadd_tail

scaleadd_loop4:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VFMLA V0.S4, V31.S4, V1.S4
	VST1.P [V1.S4], 16(R4)
	SUB $4, R2, R2
	CMP $4, R2
	BGE scaleadd_loop4

scaleadd_tail:
	CBZ R2, scaleadd_done
	FMOVS.P 4(R0), F0
	FMOVS.P 4(R1), F1
	FMULS F31, F0, F0
	FADDS F1, F0
	FMOVS.P F0, 4(R4)
	SUB $1, R2, R2
	B scaleadd_tail

scaleadd_done:
	RET

// func mulScaleF32(x []float32, weight []float32, scale float32, out []float32)
TEXT ·mulScaleF32(SB), NOSPLIT|NOFRAME, $0-80
	MOVD x_base+0(FP), R0
	MOVD x_len+8(FP), R2
	MOVD weight_base+24(FP), R1
	MOVD weight_len+32(FP), R3
	FMOVS scale+48(FP), F31
	MOVD out_base+56(FP), R4
	MOVD out_len+64(FP), R5
	CMP R3, R2
	BLS mulscale_weight_min_done
	MOVD R3, R2

mulscale_weight_min_done:
	CMP R5, R2
	BLS mulscale_out_min_done
	MOVD R5, R2

mulscale_out_min_done:
	VDUP V31.S[0], V31.S4
	VEOR V30.B16, V30.B16, V30.B16
	CMP $16, R2
	BLT mulscale_loop4_start

mulscale_loop16:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VMOV V30.B16, V2.B16
	VFMLA V1.S4, V0.S4, V2.S4
	VMOV V30.B16, V3.B16
	VFMLA V2.S4, V31.S4, V3.S4
	VST1.P [V3.S4], 16(R4)

	VLD1.P 16(R0), [V4.S4]
	VLD1.P 16(R1), [V5.S4]
	VMOV V30.B16, V6.B16
	VFMLA V5.S4, V4.S4, V6.S4
	VMOV V30.B16, V7.B16
	VFMLA V6.S4, V31.S4, V7.S4
	VST1.P [V7.S4], 16(R4)

	VLD1.P 16(R0), [V8.S4]
	VLD1.P 16(R1), [V9.S4]
	VMOV V30.B16, V10.B16
	VFMLA V9.S4, V8.S4, V10.S4
	VMOV V30.B16, V11.B16
	VFMLA V10.S4, V31.S4, V11.S4
	VST1.P [V11.S4], 16(R4)

	VLD1.P 16(R0), [V12.S4]
	VLD1.P 16(R1), [V13.S4]
	VMOV V30.B16, V14.B16
	VFMLA V13.S4, V12.S4, V14.S4
	VMOV V30.B16, V15.B16
	VFMLA V14.S4, V31.S4, V15.S4
	VST1.P [V15.S4], 16(R4)

	SUB $16, R2, R2
	CMP $16, R2
	BGE mulscale_loop16

mulscale_loop4_start:
	CMP $4, R2
	BLT mulscale_tail

mulscale_loop4:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VMOV V30.B16, V2.B16
	VFMLA V1.S4, V0.S4, V2.S4
	VMOV V30.B16, V3.B16
	VFMLA V2.S4, V31.S4, V3.S4
	VST1.P [V3.S4], 16(R4)
	SUB $4, R2, R2
	CMP $4, R2
	BGE mulscale_loop4

mulscale_tail:
	CBZ R2, mulscale_done
	FMOVS.P 4(R0), F0
	FMOVS.P 4(R1), F1
	FMULS F1, F0, F0
	FMULS F31, F0, F0
	FMOVS.P F0, 4(R4)
	SUB $1, R2, R2
	B mulscale_tail

mulscale_done:
	RET
