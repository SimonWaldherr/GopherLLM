//go:build amd64

#include "textflag.h"

// The unsigned magnitude of a weight can be 128, while quantized
// activations are in [-127,127]. Applying the weight sign to the activation
// preserves the exact product and keeps an AVX2 pair sum within int16.
#define Q80PAIR_AVX2 \
	VPMADDUBSW Y3, Y2, Y4 \
	VPMADDWD Y14, Y4, Y4

// VPDPBUSD Y3, Y2, Y4 with VEX.256 and EVEX.256 respectively.
// Y2 is the unsigned operand and Y3 is the signed operand.
#define Q80PAIR_VNNI \
	VPXOR Y4, Y4, Y4 \
	BYTE $0xc4; BYTE $0xe2; BYTE $0x6d; BYTE $0x50; BYTE $0xe3

#define Q80PAIR_VNNI512 \
	VPXOR Y4, Y4, Y4 \
	BYTE $0x62; BYTE $0xf2; BYTE $0x6d; BYTE $0x28; BYTE $0x50; BYTE $0xe3

#define Q80PAIR_ACCUMULATE(DOT, OFFSET, INPUT, SUM) \
	VMOVDQU (OFFSET)(INPUT), Y1 \
	VPSIGNB Y0, Y1, Y3 \
	DOT \
	VCVTDQ2PS Y4, Y4 \
	VFMADD231PS Y8, Y4, SUM

#define Q80PAIR_CHUNK(DOT, WEIGHT, ACTIVATION) \
	VCVTPH2PS (WEIGHT)(SI), X8 \
	VBROADCASTSS X8, Y8 \
	VMOVDQU (WEIGHT+2)(SI), Y0 \
	VPABSB Y0, Y2 \
	Q80PAIR_ACCUMULATE(DOT, ACTIVATION, DI, Y12) \
	Q80PAIR_ACCUMULATE(DOT, ACTIVATION, R10, Y15)

#define Q80PAIR_BLOCK(DOT, LOOP) \
	VXORPS Y12, Y12, Y12 \
	VXORPS Y15, Y15, Y15 \
	Q80PAIR_CHUNK(DOT, 0, 0) \
	Q80PAIR_CHUNK(DOT, 34, 32) \
	Q80PAIR_CHUNK(DOT, 68, 64) \
	Q80PAIR_CHUNK(DOT, 102, 96) \
	Q80PAIR_CHUNK(DOT, 136, 128) \
	Q80PAIR_CHUNK(DOT, 170, 160) \
	Q80PAIR_CHUNK(DOT, 204, 192) \
	Q80PAIR_CHUNK(DOT, 238, 224) \
	VBROADCASTSS (R8), Y6 \
	VFMADD231PS Y6, Y12, Y11 \
	VBROADCASTSS (R9), Y6 \
	VFMADD231PS Y6, Y15, Y13 \
	ADDQ $272, SI \
	ADDQ $256, DI \
	ADDQ $256, R10 \
	ADDQ $4, R8 \
	ADDQ $4, R9 \
	DECQ CX \
	JNZ LOOP

#define Q80PAIR_REDUCE(Y, X, OFFSET) \
	VEXTRACTF128 $1, Y, X1 \
	VADDPS X1, X, X \
	VHADDPS X, X, X \
	VHADDPS X, X, X \
	VMOVSS X, (OFFSET)(R11)

// func q8_0DotQ8KPair(row *byte, q8 *int8, scales *float32, blocks, mode int, out *float32)
TEXT ·q8_0DotQ8KPair(SB), NOSPLIT, $0-48
	MOVQ row+0(FP), SI
	MOVQ q8+8(FP), DI
	MOVQ scales+16(FP), R8
	MOVQ blocks+24(FP), CX
	MOVQ mode+32(FP), R12
	MOVQ out+40(FP), R11
	MOVQ CX, R10
	SHLQ $8, R10
	ADDQ DI, R10
	LEAQ (R8)(CX*4), R9
	VXORPS Y11, Y11, Y11
	VXORPS Y13, Y13, Y13
	TESTQ CX, CX
	JLE q80pair_done
	CMPQ R12, $1
	JEQ q80pair_vnni
	CMPQ R12, $2
	JEQ q80pair_vnni512
	MOVL $0x00010001, AX
	MOVQ AX, X14
	VPBROADCASTD X14, Y14
q80pair_avx2:
	Q80PAIR_BLOCK(Q80PAIR_AVX2, q80pair_avx2)
	JMP q80pair_done
q80pair_vnni:
	Q80PAIR_BLOCK(Q80PAIR_VNNI, q80pair_vnni)
	JMP q80pair_done
q80pair_vnni512:
	Q80PAIR_BLOCK(Q80PAIR_VNNI512, q80pair_vnni512)
q80pair_done:
	Q80PAIR_REDUCE(Y11, X11, 0)
	Q80PAIR_REDUCE(Y13, X13, 4)
	VZEROUPPER
	RET
