//go:build darwin && cgo && metal

package engine

import (
	"encoding/binary"
	"math/rand"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func TestNemoChonkMetalExperts(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	device := newNemoExpertDevice()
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
	selected := make([]ExpertScore, n)
	for i := range selected {
		selected[i].Index = n - 1 - i
	}
	b := &DecodeBuffer{MoELatent: randomExpertInput(nemoLatent, 7)}
	var s nemoState
	s.planes.down = make([]float32, n*nemoLatent)
	got := make([]float32, len(s.planes.down))
	for i, typ := range []GGMLType{GGMLTypeIQ1_S, GGMLTypeIQ2_XXS, GGMLTypeIQ2_XS, GGMLTypeIQ2_S} {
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
		selected[0].Index = n
		if device.project(m, selected, b.MoELatent, got) {
			t.Fatal("accepted out-of-range expert")
		}
		selected[0].Index = n - 1
	}
}

// Exercise both full projections and the reduction in the same submission.
// Nonuniform weights and reverse expert indices expose mix/order errors.
func testNemoMetalRouted(t *testing.T, device nemoExpertDevice, m *nemoExperts, selected []ExpertScore) {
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
}

func TestNemoChonkMetalFFN(t *testing.T) {
	if !metalFusedFFNEnabled {
		t.Skip("Metal FFN fusion disabled")
	}
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	d := newNemoExpertDevice()
	if d == nil {
		t.Fatal(MetalError())
	}
	defer d.close()
	rng := rand.New(rand.NewSource(27))
	for _, typ := range []GGMLType{GGMLTypeQ4_K, GGMLTypeQ5_K} {
		matrix := func(rows, cols int) Weight {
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
		l := &nemoLayer{up: matrix(1024, 256), down: matrix(256, 1024)}
		buf := &DecodeBuffer{XN: randomVec(rng, 256)}
		if !d.feedForward(l, buf) {
			t.Fatalf("FFN %v failed: %s", typ, MetalError())
		}
		l.up.Metal, l.down.Metal = nil, nil
		h := l.up.Matvec(buf.XN)
		nemoActivation(h)
		assertMetalFiniteClose(t, buf.Proj, l.down.Matvec(h))
	}
}
