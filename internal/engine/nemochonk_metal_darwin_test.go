//go:build darwin && cgo && metal

package engine

import (
	"bytes"
	"encoding/binary"
	"math/rand"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func TestNemoChonkMetalExperts(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	device := newNemoDevice()
	if device == nil {
		t.Fatal(MetalError())
	}
	defer device.close()

	const n = 10
	rng := rand.New(rand.NewSource(95))
	bank := func(typ GGMLType, in, out int) ExpertWeight {
		stride, ok := typ.DataSize(256)
		if !ok {
			t.Fatalf("unknown type %v", typ)
		}
		raw := make([]byte, n*in*out/256*stride)
		rng.Read(raw)
		for off := 0; off < len(raw); off += stride {
			// Keep the two projections finite and away from the soft cap.
			binary.LittleEndian.PutUint16(raw[off:], 0x1000)
		}
		return ExpertWeight{Weight: Weight{Raw: raw, Type: typ, Rows: out, Cols: in}, Input: in, Output: out, Experts: n}
	}
	b := &DecodeBuffer{MoELatent: randomExpertInput(nemoLatent, 7)}
	var s nemoState
	s.planes.down = make([]float32, n*nemoLatent)
	got := make([]float32, len(s.planes.down))
	for i, typ := range []GGMLType{GGMLTypeIQ1_S, GGMLTypeIQ2_XXS, GGMLTypeIQ2_XS, GGMLTypeIQ2_S} {
		selected := make([]ExpertScore, n)
		for j := range selected {
			selected[j].Index = n - 1 - j
		}
		up := []GGMLType{GGMLTypeIQ2_XXS, GGMLTypeIQ2_XS}[i%2]
		m := &nemoExperts{up: bank(up, nemoLatent, 4096), down: bank(typ, 4096, nemoLatent)}
		s.projectExperts(m, selected, b)
		if !device.project(m, selected, b.MoELatent, got) {
			t.Fatalf("IQ %v, %v: %s", up, typ, MetalError())
		}
		assertMetalFiniteClose(t, got, s.planes.down)
		if DotF32(got, got) < 1e-4 {
			t.Fatal("empty projection")
		}
		if i == 0 {
			testNemoMetalRouted(t, device, m, selected)
		}
		selected[0].Index = m.up.Experts
		if device.project(m, selected, b.MoELatent, got) {
			t.Fatal("accepted out-of-range expert")
		}
	}
}

// Exercise both full projections and the reduction in the same submission.
// Nonuniform weights and reverse expert indices expose mix/order errors.
func testNemoMetalRouted(t *testing.T, device nemoDevice, m *nemoExperts, selected []ExpertScore) {
	const dim = 256
	compress, a := metalQ8Fixture(t, nemoLatent, dim, 32)
	expand, b := metalQ8Fixture(t, dim, nemoLatent, 33)
	compress.fp32Input, expand.fp32Input = true, true
	m.routedNorm = randomExpertInput(nemoLatent, 6)
	x := randomExpertInput(dim, 4)
	ScaleF32(x, 0.01)
	weights := []float32{0.25, 0.2, 0.15, 0.13, 0.1, 0.07, 0.04, 0.03, 0.02, 0.01}
	var s nemoState
	s.planes.down = make([]float32, len(selected)*nemoLatent)
	buf := &DecodeBuffer{MoELatent: compress.Matvec(x)}
	s.projectExperts(m, selected, buf)
	sum := make([]float32, nemoLatent)
	for i, w := range weights {
		AxpyF32(sum, w, s.planes.down[i*nemoLatent:(i+1)*nemoLatent])
	}
	rmsNormInto(sum, m.routedNorm, 1e-5, &sum)
	want := expand.Matvec(sum)
	m.compress, m.expand = compress, expand
	m.compress.Metal = &MetalWeight{q8: a}
	m.expand.Metal = &MetalWeight{q8: b}
	var got []float32
	if !device.routed(m, selected, weights, 1e-5, x, &got) {
		t.Fatal(MetalError())
	}
	assertMetalFiniteClose(t, got, want)
	// Cross both staging banks, reuse the first, and mix old and new
	// planes within one row. Compare a full batch with single-token runs.
	const count = 64
	for _, bank := range []*ExpertWeight{&m.up, &m.down} {
		bank.Weight.Raw = bytes.Repeat(bank.Weight.Raw, 7)
		bank.Experts = 70
	}
	var ids []uint32
	var mix, inputs, expected []float32
	for i := range count {
		row := randomExpertInput(dim, int64(i+1))
		ScaleF32(row, 0.01)
		weights[0] = 0.1 * float32(i%5+1)
		for j := range selected {
			selected[j].Index = (j + 7*i) % 70
			ids = append(ids, uint32(selected[j].Index))
		}
		mix = append(mix, weights...)
		inputs = append(inputs, row...)
		if !device.routed(m, selected, weights, 1e-5, row, &got) {
			t.Fatal(MetalError())
		}
		expected = append(expected, got...)
	}
	batch := make([]float32, len(expected))
	d := device.(*nemoMetal)
	if !d.eval(m, ids, inputs, batch, mix, 1e-5) {
		t.Fatal(MetalError())
	}
	assertMetalFiniteClose(t, batch, expected)
	invalid := *m
	invalid.down.Input /= 2
	if d.eval(&invalid, ids, inputs, batch, mix, 1e-5) {
		t.Fatal("accepted a mismatched expert width")
	}
}

func TestNemoChonkMetalFFN(t *testing.T) {
	if !metalFusedFFNEnabled {
		t.Skip("Metal FFN fusion disabled")
	}
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	d := newNemoDevice()
	if d == nil {
		t.Fatal(MetalError())
	}
	defer d.close()
	rng := rand.New(rand.NewSource(27))
	for _, pair := range [][2]GGMLType{
		{GGMLTypeQ4_K, GGMLTypeQ4_K}, {GGMLTypeQ5_K, GGMLTypeQ5_K},
		{GGMLTypeIQ4_XS, GGMLTypeQ4_K}, {GGMLTypeQ4_K, GGMLTypeIQ4_XS},
	} {
		matrix := func(typ GGMLType, rows, cols int) Weight {
			if typ == GGMLTypeIQ4_XS {
				size, _ := typ.DataSize(rows * cols)
				data := make([]byte, size)
				rng.Read(data)
				for i := 0; i < size; i += 136 {
					binary.LittleEndian.PutUint16(data[i:], 0x0100)
				}
				w := Weight{Raw: data, Rows: rows, Cols: cols, Type: typ, fp32Input: true}
				w.Metal = prepareNemoIQ4XS(w, false)
				t.Cleanup(func() { releaseMetalWeight(w.Metal) })
				return w
			}
			var data []byte
			for range rows {
				if typ == GGMLTypeQ4_K {
					data = append(data, randomQ4KRow(rng, cols)...)
				} else {
					data = append(data, randomQ5KRow(rng, cols)...)
				}
			}
			stride, _ := typ.DataSize(256)
			for i := 0; i < len(data); i += stride {
				data[i+1] = 0x08
				data[i+3] = 0x0c
			}
			mw := &MetalWeight{typ: typ, rows: rows, cols: cols}
			if typ == GGMLTypeQ4_K {
				mw.q4 = metalbackend.PrepareQ4K(data, rows, cols, false)
			} else {
				mw.q5 = metalbackend.PrepareQ5K(data, rows, cols, false)
			}
			t.Cleanup(func() { releaseMetalWeight(mw) })
			return Weight{Raw: data, Rows: rows, Cols: cols, Type: typ, Metal: mw, fp32Input: true}
		}
		l := &nemoLayer{up: matrix(pair[0], 1024, 256), down: matrix(pair[1], 256, 1024)}
		buf := &DecodeBuffer{XN: randomVec(rng, 256)}
		if !d.feedForward(l, buf) {
			t.Fatalf("FFN %v failed: %s", pair, MetalError())
		}
		up, down := nemoMatrix(l.up.Metal), nemoMatrix(l.down.Metal)
		l.up.Metal, l.down.Metal = nil, nil
		h := l.up.Matvec(buf.XN)
		nemoActivation(h)
		assertMetalFiniteClose(t, buf.Proj, l.down.Matvec(h))
		// Cover vector tails, short and full SIMD matrix tiles.
		for _, count := range []int{3, 8, 17, 64} {
			x := randomVec(rng, 256*count)
			out := make([]float32, len(x))
			if !d.(*nemoMetal).banks.FeedForward(up, down, x, out) {
				t.Fatalf("FFN %v, batch %d failed", pair, count)
			}
			for _, row := range []int{0, count - 1} {
				hidden := l.up.Matvec(nemoRow(x, row, 256))
				nemoActivation(hidden)
				assertMetalFiniteClose(t, nemoRow(out, row, 256), l.down.Matvec(hidden))
			}
		}
	}
}

// Use the single-position projection kernels and the CPU recurrence as
// the oracle. Start from nonzero state and cross two chunk boundaries.
func TestNemoChonkMetalDelta(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	device := newNemoDevice()
	if device == nil {
		t.Fatal(MetalError())
	}
	defer device.close()
	d := device.(*nemoMetal)
	rng := rand.New(rand.NewSource(95))
	const dim = 3072
	matrix := func(rows, cols int) *metalbackend.Weight {
		data := make([]byte, rows*cols/32*34)
		rng.Read(data)
		for j := 0; j < len(data); j += 34 {
			binary.LittleEndian.PutUint16(data[j:], 0x0c00)
		}
		w := metalbackend.PrepareQ8_0(data, rows, cols, false)
		if w == nil {
			t.Fatal(MetalError())
		}
		t.Cleanup(func() { metalbackend.Release(w) })
		return w
	}
	g := &metalAttentionGroup{count: 6, rows: [6]int{3072, 9216, 4608, 1536, 24, 72}}
	for i, rows := range g.rows {
		g.types[i] = uint32(GGMLTypeQ8_0)
		g.weights[i] = matrix(rows, dim)
	}
	output := matrix(3072, 1536)
	l := nemoLayer{group: g, gdp: &nemoGDP{
		conv: randomExpertInput(4*nemoChannels, 3), norm: randomExpertInput(1536, 4),
		dt: randomExpertInput(24, 5), a: randomExpertInput(24, 6),
	}}
	shared := metalbackend.NewNemoState(2)
	if shared == nil {
		t.Fatal("cannot allocate shared recurrent state")
	}
	defer shared.Close()
	otherH, otherR := shared.Layer(0)
	otherH[0], otherR[0] = 42, 17
	var gpu nemoState
	gpu.history, gpu.recurrent = shared.Layer(1)
	copy(gpu.recurrent, randomExpertInput(1536*128, 7))
	copy(gpu.history, randomExpertInput(3*nemoChannels, 8))
	cpu := nemoState{recurrent: append([]float32(nil), gpu.recurrent...), history: append([]float32(nil), gpu.history...)}
	var weights [7]*metalbackend.Weight
	copy(weights[:], g.weights[:])
	weights[6] = output
	delta := func(x, out []float32, state *metalbackend.NemoState, layer int, ffn *metalbackend.NemoFFN) bool {
		gdp := l.gdp
		return d.banks.Delta(weights, x, out, state, layer, gdp.conv, gdp.a, gdp.dt, gdp.norm, 1e-5, -2, ffn)
	}
	var b DecodeBuffer
	for _, count := range []int{1, 5, 17, 1} {
		x := randomVec(rng, dim*count)
		want, got := make([]float32, len(x)), make([]float32, len(x))
		for i := range count {
			if !g.project(nemoRow(x, i, dim), nil, nil, [6]*[]float32{&b.Q, &b.K, &b.V, &cpu.gate, &cpu.alpha, &cpu.beta}) {
				t.Fatal("input projection")
			}
			cpu.delta(&l, &b, 1e-5, -2)
			if !d.banks.Project(weights[6:], b.AttnOut, nemoRow(want, i, dim)) {
				t.Fatal("output projection")
			}
		}
		if !delta(x, got, shared, 1, nil) {
			t.Fatal("recurrent projection")
		}
		previous := gpu.recurrent
		gpu.history, gpu.recurrent = shared.Layer(1)
		if &previous[0] == &gpu.recurrent[0] {
			t.Fatal("overwrote the input state")
		}
		assertMetalFiniteClose(t, gpu.history, cpu.history)
		assertMetalFiniteClose(t, gpu.recurrent, cpu.recurrent)
		assertMetalFiniteClose(t, got, want)
	}
	// A fused step must advance exactly the same recurrent state and
	// residual streams as a separate projection, write, read and FFN.
	link := nemoLink{mix: randomExpertInput(9, 21), write: randomExpertInput(3, 22)}
	ffn := metalbackend.NemoFFN{
		Up: matrix(1024, dim), Down: matrix(dim, 1024), Mix: link.mix, Write: link.write,
		Read: randomExpertInput(3, 23), Norm: randomExpertInput(dim, 24),
	}
	reference := metalbackend.NewNemoState(1)
	if reference == nil {
		t.Fatal("reference state")
	}
	defer reference.Close()
	historyRef, matrixRef := reference.Layer(0)
	copy(historyRef, gpu.history)
	copy(matrixRef, gpu.recurrent)
	for _, count := range []int{1, 5, 17, 64, 1} {
		input := randomVec(rng, dim*count)
		projection, normalized := make([]float32, len(input)), make([]float32, len(input))
		if !delta(input, projection, reference, 0, nil) {
			t.Fatal("reference projection")
		}
		var residual [3][]float32
		for j := range residual {
			residual[j] = randomVec(rng, len(input))
			ffn.Streams[j] = append([]float32(nil), residual[j]...)
		}
		for i := range count {
			var step nemoState
			for j := range residual {
				step.streams[j] = nemoRow(residual[j], i, dim)
			}
			step.write(link, nemoRow(projection, i, dim))
			row := nemoRow(normalized, i, dim)
			step.read(ffn.Read, ffn.Norm, 1e-5, &row)
		}
		expected, actual := make([]float32, len(input)), make([]float32, len(input))
		if !d.banks.FeedForward(ffn.Up, ffn.Down, normalized, expected) {
			t.Fatalf("separate FFN failed for %d rows", count)
		}
		if !delta(input, actual, shared, 1, &ffn) {
			t.Fatalf("fused FFN failed for %d rows", count)
		}
		for i := range residual {
			assertMetalFiniteClose(t, ffn.Streams[i], residual[i])
		}
		assertMetalFiniteClose(t, actual, expected)
		cpu.history, cpu.recurrent = reference.Layer(0)
		gpu.history, gpu.recurrent = shared.Layer(1)
		assertMetalFiniteClose(t, gpu.history, cpu.history)
		assertMetalFiniteClose(t, gpu.recurrent, cpu.recurrent)
	}
	// A rejected projection must leave the last committed slot visible to the CPU.
	x := make([]float32, dim)
	ffn.Streams[2] = ffn.Streams[2][:dim-1]
	if delta(x, x, shared, 1, &ffn) {
		t.Fatal("accepted a truncated residual stream")
	}
	weights[6] = nil
	if delta(x, x, shared, 1, nil) {
		t.Fatal("accepted a missing output projection")
	}
	history, recurrent := shared.Layer(1)
	assertMetalFiniteClose(t, history, cpu.history)
	assertMetalFiniteClose(t, recurrent, cpu.recurrent)
	h, r := shared.Layer(0)
	if h[0] != 42 || r[0] != 17 {
		t.Fatal("delta overwrote another layer")
	}
	shared.Reset()
	for i := range 2 {
		h, r := shared.Layer(i)
		if !metalDenseZero(h, r) {
			t.Fatal("state not cleared on reuse")
		}
	}
}

func TestNemoChonkMetalWorkspace(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	device := newNemoDevice()
	if device == nil {
		t.Fatal(MetalError())
	}
	defer device.close()
	w := &nemoWeights{device: device, layers: make([]nemoLayer, 3), attentionLayers: 1, topK: 2048}
	cache := newKVCacheWithFormat(1, 256, 256, 32, kvF16)
	cache.nemo = w.newState()
	defer releaseNemoState(cache)
	if cache.nemo.shared == nil {
		t.Fatal("missing shared state")
	}
	if got, want := kvCacheStorageBytes(cache), kvCacheBytes(1, 256, 256, 32, kvF16)+w.stateBytes(32, kvF16); got != want {
		t.Fatalf("workspace size = %d, want %d", got, want)
	}
	history, recurrent := cache.nemo.shared.Layer(1)
	history[0], recurrent[0] = 1, 2
	releaseTransientMetalCache(nil, cache, cache)
	cache.nemo.reset()
	if history[0] != 0 || recurrent[0] != 0 {
		t.Fatal("workspace reset retained recurrent state")
	}
	releaseTransientMetalCache(nil, cache, nil)
}
