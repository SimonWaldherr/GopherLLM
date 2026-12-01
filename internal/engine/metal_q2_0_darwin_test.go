//go:build darwin && cgo && metal

package engine

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func TestMetalQ2_0WithHadamard(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	const cols, batch = 640, 5
	rng := rand.New(rand.NewSource(416))
	h := &weightHadamard{signs: make([]float32, cols), block: 128, scale: float32(1 / math.Sqrt(128))}
	for i := range h.signs {
		h.signs[i] = float32(2*rng.Intn(2) - 1)
	}
	weight := func(rows int) Weight {
		data := make([]byte, rows*(cols/64*18))
		_, _ = rng.Read(data)
		for i := 0; i < len(data); i += 18 {
			// Alternate the sign of a finite, exactly represented scale.
			binary.LittleEndian.PutUint16(data[i:], 0x3000|uint16(i/18%2)<<15)
		}
		handle := metalbackend.PrepareQ2_0(data, rows, cols, false)
		if handle == nil {
			t.Fatal(MetalError())
		}
		t.Cleanup(func() { metalbackend.Release(handle) })
		return Weight{Raw: data, Type: GGMLTypeQ2_0, Rows: rows, Cols: cols, hadamard: h,
			Metal: &MetalWeight{packed: handle, typ: GGMLTypeQ2_0, rows: rows, cols: cols}}
	}
	q, k, v := weight(19), weight(7), weight(9)
	cpu := func(w Weight, x []float32) []float32 {
		w.Metal = nil
		return w.Matvec(x)
	}
	input := randomExpertInput(batch*cols, 21813)
	x := input[:cols]
	rotated := h.rotate(x)
	checkMetalPackedGroup(t, q, k, v, *rotated)
	hadamardScratchPool.Put(rotated)
	var a, b, c, sums []float32
	if !tryMatvec3Into(q, k, v, x, &sums, &a, &b, &c) {
		t.Fatal("Q2_0 triple declined a shared Hadamard transform")
	}
	assertMetalMatvecClose(t, a, cpu(q, x))
	assertMetalMatvecClose(t, b, cpu(k, x))
	assertMetalMatvecClose(t, c, cpu(v, x))
	if !tryMatvec2Into(q, v, x, &sums, &a, &c) {
		t.Fatal("Q2_0 pair declined a shared Hadamard transform")
	}
	assertMetalMatvecClose(t, a, cpu(q, x))
	assertMetalMatvecClose(t, c, cpu(v, x))
	delta := Qwen35DeltaNetWeights{QKVConv: q, Gate: v}
	var decode DecodeBuffer
	if !tryQwen35DeltaQKVGate(delta, x, &decode) {
		t.Fatal("DeltaNet skipped the packed Q2_0 projection pair")
	}
	assertMetalMatvecClose(t, decode.MambaIn, a)
	assertMetalMatvecClose(t, decode.MambaZ, c)
	delta.Gate.Metal = nil
	if tryQwen35DeltaQKVGate(delta, x, &decode) {
		t.Fatal("DeltaNet accepted a direct GPU QKV with a CPU gate as a packed pair")
	}

	xs := make([][]float32, batch)
	for i := range xs {
		xs[i] = input[i*cols : (i+1)*cols]
	}
	var qFlat, kFlat, vFlat []float32
	var qOut, kOut, vOut [][]float32
	reuseBatchViews(&qFlat, &qOut, batch, q.Rows)
	reuseBatchViews(&kFlat, &kOut, batch, k.Rows)
	reuseBatchViews(&vFlat, &vOut, batch, v.Rows)
	matvecBatch3Slabs(q, k, v, xs, qOut, kOut, vOut, input, qFlat, kFlat, vFlat)
	for i := range xs {
		assertMetalMatvecClose(t, qOut[i], cpu(q, xs[i]))
		assertMetalMatvecClose(t, kOut[i], cpu(k, xs[i]))
		assertMetalMatvecClose(t, vOut[i], cpu(v, xs[i]))
	}
	if token, ok := q.ArgmaxMatvec(x); !ok || token != argmaxFiniteToken(cpu(q, x)) {
		t.Fatalf("Q2_0 greedy projection: token %d, ok %t", token, ok)
	}
	recent := []uint32{0, 3, 10, 3}
	want := cpu(q, x)
	applyRepeatPenalty(want, recent, 1.2)
	if token, ok := argmaxMetalPackedWeight(q, x, recent, 1.2); !ok || token != argmaxFiniteToken(want) {
		t.Fatalf("Q2_0 penalized greedy projection: token %d, ok %t", token, ok)
	}
}

func TestMetalBonsaiFFN(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	if !metalFusedFFNEnabled {
		t.Skip("Metal FFN fusion is disabled")
	}
	const dim, hidden, block, batch = 1024, 1536, 512, 5
	rng := rand.New(rand.NewSource(167))
	transform := func(cols int) *weightHadamard {
		h := &weightHadamard{signs: make([]float32, cols), block: block, scale: float32(1 / math.Sqrt(block))}
		for i := range h.signs {
			h.signs[i] = float32(2*rng.Intn(2) - 1)
		}
		return h
	}
	makeWeight := func(rows int, h *weightHadamard) Weight {
		cols := len(h.signs)
		raw := make([]byte, rows*(cols/64*18))
		_, _ = rng.Read(raw)
		for i := 0; i < len(raw); i += 18 {
			binary.LittleEndian.PutUint16(raw[i:], F32ToF16(1.0/64))
		}
		handle := metalbackend.PrepareQ2_0(raw, rows, cols, false)
		if handle == nil {
			t.Fatal(MetalError())
		}
		return Weight{Raw: raw, Rows: rows, Cols: cols, Type: GGMLTypeQ2_0, hadamard: h,
			Metal: &MetalWeight{packed: handle, typ: GGMLTypeQ2_0, rows: rows, cols: cols}}
	}
	a, b := transform(dim), transform(hidden)
	w := Qwen35FFNWeights{Gate: makeWeight(hidden, a), Up: makeWeight(hidden, a), Down: makeWeight(dim, b)}
	var releaser weightResourceReleaser
	t.Cleanup(func() {
		releaser.release(&w.Gate)
		releaser.release(&w.Up)
		releaser.release(&w.Down)
		if a.metal != nil || b.metal != nil {
			t.Error("close retained Hadamard buffers")
		}
	})
	prepareMetalQwen35HadamardFFN(w)
	ref := w
	ref.Gate.Metal, ref.Up.Metal, ref.Down.Metal = nil, nil, nil
	x := randomExpertInput(batch*dim, 55)
	var got []float32
	if !matvecMetalQwen35HadamardFFN(w, x, batch, &got) {
		t.Fatalf("Metal rejected fused FFN batch: %s", MetalError())
	}
	var buf DecodeBuffer
	for i := range batch {
		qwen35FFNForward(ref, x[i*dim:(i+1)*dim], &buf)
		assertMetalMatvecClose(t, got[i*dim:(i+1)*dim], buf.Proj)
	}
	var decode DecodeBuffer
	qwen35FFNForward(w, x[:dim], &decode)
	if len(decode.Hidden) != 0 {
		t.Fatal("fused decode fell back to the CPU SwiGLU activation")
	}
	assertMetalMatvecClose(t, decode.Proj, got[:dim])
}
