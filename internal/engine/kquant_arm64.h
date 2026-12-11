// Scalar FMLA with the second factor in lane L of register M.
#define FMLAS_LANE(D,N,M,L) WORD $(0x5F801000 | ((M)<<16) | ((N)<<5) | (D) | (((L)&1)<<21) | (((L)&2)<<10))

#define QGROUP_FLOAT() \
	WORD   $0x6E21DB18       \ // ucvtf v24.4s, v24.4s
	WORD   $0x6E21DB39       \ // ucvtf v25.4s, v25.4s
	WORD   $0x6E21DB5A       \ // ucvtf v26.4s, v26.4s
	WORD   $0x6E21DB7B          // ucvtf v27.4s, v27.4s

// Widen 16 unsigned quants into FP32 vectors V24..V27 using V22 and V23.
#define QGROUP_CONVERT(Vq) \
	VUXTL  Vq.B8, V22.H8     \
	VUXTL2 Vq.B16, V23.H8    \
	VUXTL  V22.H4, V24.S4    \
	VUXTL2 V22.H8, V25.S4    \
	VUXTL  V23.H4, V26.S4    \
	VUXTL2 V23.H8, V27.S4    \
	QGROUP_FLOAT()

// The first four scales/minima use the low six bits of each byte.
// The other four combine the top two bits with a nibble from R16.
// R23, R24 and R25 are scratch. DST and LO name the same register.
#define ROWQ4UNPACK(PACKED, NIBBLES, DST, LO, HI) \
	ANDW $0x3f3f3f3f, PACKED, R23 \
	ANDW $0xc0c0c0c0, PACKED, R24 \
	ANDW $0x0f0f0f0f, NIBBLES, R25 \
	ORR R24>>2, R25, R25 \
	ORR R25<<32, R23, R23 \
	FMOVD R23, DST \
	VUXTL LO.B8, LO.H8 \
	VUXTL2 LO.H8, HI.S4 \
	VUXTL LO.H4, LO.S4

// Move the high plane directly into bits 4..5 before masking, avoiding
// separate field extraction and left shifts for each of the four groups.
// V20 and V21 hold the masks 15 and 48. V16 is the result, V17 scratch.
#define ROWQ6LO(Vql, Vqh, SHIFT) \
	VAND V20.B16, Vql.B16, V16.B16 \
	VSHL $SHIFT, Vqh.B16, V17.B16 \
	VAND V21.B16, V17.B16, V17.B16 \
	VORR V17.B16, V16.B16, V16.B16

#define ROWQ6HI(Vql, Vqh) \
	VUSHR $4, Vql.B16, V16.B16 \
	VAND V21.B16, Vqh.B16, V17.B16 \
	VORR V17.B16, V16.B16, V16.B16

#define ROWQ6HILAST(Vql, Vqh) \
	VUSHR $4, Vql.B16, V16.B16 \
	VUSHR $2, Vqh.B16, V17.B16 \
	VAND V21.B16, V17.B16, V17.B16 \
	VORR V17.B16, V16.B16, V16.B16
