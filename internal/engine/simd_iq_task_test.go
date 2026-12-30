package engine

import (
	"math/rand"
	"testing"
)

func iqProjectionWeight(typ GGMLType, rows, cols int, seed int64) Weight {
	size, _ := typ.DataSize(rows * cols)
	block, _ := typ.DataSize(iqBlockSize)
	raw := make([]byte, size)
	rand.New(rand.NewSource(seed)).Read(raw)
	for i := 0; i < size; i += block {
		if typ == GGMLTypeIQ1_M {
			raw[i+55] = 0x30 // High nibble of the distributed FP16 scale.
		} else {
			raw[i], raw[i+1] = 0, 0x30
		}
	}
	return Weight{Type: typ, Rows: rows, Cols: cols, Raw: raw}
}

func TestIQProjectionDispatch(t *testing.T) {
	const cols = 512
	x := randomExpertInput(cols, 42)
	for _, typ := range []GGMLType{GGMLTypeIQ1_S, GGMLTypeIQ1_M, GGMLTypeIQ2_XXS, GGMLTypeIQ2_XS,
		GGMLTypeIQ2_S, GGMLTypeIQ3_XXS, GGMLTypeIQ3_S, GGMLTypeIQ4_XS} {
		t.Run(typ.String(), func(t *testing.T) {
			q := iqProjectionWeight(typ, 71, cols, 1)
			k := iqProjectionWeight(typ, 17, cols, 2)
			v := iqProjectionWeight(typ, 19, cols, 3)
			check := func(w Weight, got []float32) {
				t.Helper()
				want := make([]float32, w.Rows)
				dotIQRows(w, x, 0, w.Rows, want)
				requireMoEPrefillExact(t, got, want)
			}
			var a, b, c, sums []float32
			if !tryMatvec3Into(q, k, v, x, &sums, &a, &b, &c) {
				t.Fatal("QKV declined")
			}
			check(q, a)
			check(k, b)
			check(v, c)
			if !tryMatvec2Into(v, q, x, &sums, &a, &b) {
				t.Fatal("pair declined")
			}
			check(v, a)
			check(q, b)
			k.MatvecInto(x, &a)
			check(k, a)
		})
	}
}

func TestIQProjectionDeclinesWithoutWrites(t *testing.T) {
	good := iqProjectionWeight(GGMLTypeIQ1_S, 4, 256, 1)
	x := make([]float32, good.Cols)
	for _, kind := range []string{"truncated", "rows", "prepared", "mixed"} {
		bad := good
		switch kind {
		case "truncated":
			bad.Raw = bad.Raw[:len(bad.Raw)-1]
		case "rows":
			bad.Rows = -1
		case "prepared":
			bad.Prepared = new(PreparedQuantizedWeight)
		case "mixed":
			bad = iqProjectionWeight(GGMLTypeIQ1_M, 4, 256, 2)
		}
		a, b, c := []float32{1}, []float32{2}, []float32{3}
		if tryMatvec2Into(good, bad, x, nil, &a, &b) || tryMatvec3Into(good, good, bad, x, nil, &a, &b, &c) {
			t.Fatalf("accepted %s", kind)
		}
		if len(a) != 1 || len(b) != 1 || len(c) != 1 || a[0] != 1 || b[0] != 2 || c[0] != 3 {
			t.Fatalf("changed outputs for %s", kind)
		}
	}
}

func BenchmarkIQProjectionDispatch(b *testing.B) {
	const cols = 3072
	x := randomExpertInput(cols, 42)
	q := iqProjectionWeight(GGMLTypeIQ1_S, 64, cols, 1)
	k := iqProjectionWeight(GGMLTypeIQ1_S, 64, cols, 2)
	v := iqProjectionWeight(GGMLTypeIQ1_S, 64, cols, 3)
	for n, name := range []string{"single", "pair", "triple"} {
		b.Run(name, func(b *testing.B) {
			qOut, kOut, vOut := make([]float32, q.Rows), make([]float32, k.Rows), make([]float32, v.Rows)
			var sums []float32
			b.ReportAllocs()
			for b.Loop() {
				switch n {
				case 0:
					q.MatvecInto(x, &qOut)
				case 1:
					if !tryMatvec2Into(q, k, x, &sums, &qOut, &kOut) {
						q.MatvecInto(x, &qOut)
						k.MatvecInto(x, &kOut)
					}
				case 2:
					tryMatvecAttentionInto(q, k, v, x, &sums, &qOut, &kOut, &vOut)
				}
			}
		})
	}
}
