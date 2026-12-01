//go:build darwin && cgo && metal

package engine

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func testMetalQ4_1Weight(t *testing.T, data []byte, rows, cols int, borrow bool) Weight {
	t.Helper()
	handle := metalbackend.PrepareQ4_1(data, rows, cols, borrow)
	if handle == nil {
		t.Fatal(MetalError())
	}
	t.Cleanup(func() { metalbackend.Release(handle) })
	return Weight{Raw: data, Type: GGMLTypeQ4_1, Rows: rows, Cols: cols,
		Metal: &MetalWeight{packed: handle, typ: GGMLTypeQ4_1, rows: rows, cols: cols}}
}

func testQ4_1Rows(rng *rand.Rand, rows, cols int) []byte {
	raw := make([]byte, 0, rows*(cols/32*20))
	for range rows {
		raw = append(raw, randomQ4_1Row(rng, cols)...)
	}
	return raw
}

func TestMetalQ4_1Projection(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	const rows, cols = 37, 288
	rng := rand.New(rand.NewSource(432))
	const offset = 32
	path := filepath.Join(t.TempDir(), "q4_1.weights")
	if err := os.WriteFile(path, append(make([]byte, offset), testQ4_1Rows(rng, rows, cols)...), 0600); err != nil {
		t.Fatal(err)
	}
	mapped, err := OpenMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mapped.Close() })
	w := testMetalQ4_1Weight(t, mapped.Bytes()[offset:], rows, cols, true)
	cpu := w
	cpu.Metal = nil
	for _, batch := range []int{1, 3, 8, 17} {
		input := randomExpertInput(batch*cols, int64(batch))
		got := make([]float32, batch*rows)
		if !matvecMetalPackedBatch(w.Metal, input, got, batch) {
			t.Fatal("Q4_1 batch projection failed:", MetalError())
		}
		for i := range batch {
			x := input[i*cols : (i+1)*cols]
			want := cpu.Matvec(x)
			assertMetalMatvecClose(t, got[i*rows:(i+1)*rows], want)
			assertMetalMatvecClose(t, w.Matvec(x), want)
		}
	}
}

func checkMetalPackedGroup(t *testing.T, q, k, v Weight, x []float32) {
	t.Helper()
	q.hadamard, k.hadamard, v.hadamard = nil, nil, nil
	qRef, kRef, vRef := q.Matvec(x), k.Matvec(x), v.Matvec(x)
	exact := func(got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("group projection length %d, want %d", len(got), len(want))
		}
		for i, value := range want {
			if !finite32(value) || math.Float32bits(value) != math.Float32bits(got[i]) {
				t.Fatalf("projection %d: grouped=%g, single=%g", i, got[i], value)
			}
		}
	}
	var a, b, c []float32
	if !matvecMetalPackedGroup(q.Metal, k.Metal, nil, x, &a, &b, nil) {
		t.Fatal("packed pair did not run:", MetalError())
	}
	exact(a, qRef)
	exact(b, kRef)
	if !matvecMetalPackedGroup(q.Metal, k.Metal, v.Metal, x, &a, &b, &c) {
		t.Fatal("packed triple did not run:", MetalError())
	}
	exact(a, qRef)
	exact(b, kRef)
	exact(c, vRef)

	const batch = 5
	var input []float32
	var xs [][]float32
	reuseBatchViews(&input, &xs, batch, q.Cols)
	copy(input, randomExpertInput(len(input), 4243))
	weights := []Weight{q, k, v}
	slabs := make([][]float32, len(weights))
	outs := make([][][]float32, len(weights))
	for i, w := range weights {
		reuseBatchViews(&slabs[i], &outs[i], batch, w.Rows)
	}
	for _, count := range []int{2, 3} {
		if !tryMatvecMetalPackedBatchGroup(weights[:count], xs, outs[:count], input, slabs[:count]) {
			t.Fatalf("packed group of %d did not batch project: %s", count, MetalError())
		}
		for i, w := range weights[:count] {
			want := make([]float32, batch*w.Rows)
			if !matvecMetalPackedBatch(w.Metal, input, want, batch) {
				t.Fatal("individual packed batch did not run:", MetalError())
			}
			exact(slabs[i], want)
		}
	}
}

func TestMetalQ4_1ProjectionGroup(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	const cols = 96
	rng := rand.New(rand.NewSource(613))
	q := testMetalQ4_1Weight(t, testQ4_1Rows(rng, 27, cols), 27, cols, false)
	k := testMetalQ4_1Weight(t, testQ4_1Rows(rng, 9, cols), 9, cols, false)
	v := testMetalQ4_1Weight(t, testQ4_1Rows(rng, 11, cols), 11, cols, false)
	checkMetalPackedGroup(t, q, k, v, randomExpertInput(cols, 4242))
}

func TestMetalQ4_1SwiGLU(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	const batch, dim, hidden = 5, 96, 64
	rng := rand.New(rand.NewSource(314))
	gate := testMetalQ4_1Weight(t, testQ4_1Rows(rng, hidden, dim), hidden, dim, false)
	up := testMetalQ4_1Weight(t, testQ4_1Rows(rng, hidden, dim), hidden, dim, false)
	down := testMetalQ4_1Weight(t, testQ4_1Rows(rng, dim, hidden), dim, hidden, false)
	x := randomExpertInput(batch*dim, 4441)
	var out []float32
	if !matvecMetalSwiGLUDecodeBatchInto(gate.Metal, up.Metal, down.Metal, x, batch, &out) {
		t.Fatal("Q4_1 SwiGLU declined:", MetalError())
	}
	gate.Metal, up.Metal, down.Metal = nil, nil, nil
	activation, want := make([]float32, hidden), make([]float32, dim)
	for i := range batch {
		input := x[i*dim : (i+1)*dim]
		ga, ua := gate.Matvec(input), up.Matvec(input)
		for j := range activation {
			activation[j] = ga[j] / float32(1+math.Exp(-float64(ga[j]))) * ua[j]
		}
		down.MatvecInto(activation, &want)
		assertMetalMatvecClose(t, out[i*dim:(i+1)*dim], want)
	}
}

func TestMetalQ4_1TiedGreedyHead(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	const rows, cols = 4, 32
	raw := make([]byte, rows*20)
	for i, bias := range []uint16{0x4000, 0x4000, 0x3c00, 0xbc00} {
		binary.LittleEndian.PutUint16(raw[i*20+2:], bias)
	}
	w := testMetalQ4_1Weight(t, raw, rows, cols, false)
	weights := ModelWeights{Output: w, TokenEmbd: w}
	buf := DecodeBuffer{XN: make([]float32, cols)}
	for i := range buf.XN {
		buf.XN[i] = 1
	}
	for _, tc := range []struct {
		recent []uint32
		want   uint32
	}{
		{nil, 0},
		{[]uint32{0}, 1},
		{[]uint32{0, 0, 1, 999}, 1},
	} {
		got, ok := argmaxOutputTokenPenalizedInto(Config{LogitScale: 1}, weights, &buf, tc.recent, 2, nil)
		if !ok || got != tc.want {
			t.Fatalf("recent %v: got %d/%t, want %d", tc.recent, got, ok, tc.want)
		}
	}
}
