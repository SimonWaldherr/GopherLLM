package engine

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestAttentionScores4x128F16BitExact(t *testing.T) {
	const dim, scale, start = 128, float32(0.08838835), 3
	rng := rand.New(rand.NewSource(193))
	q := randomVec(rng, 4*dim)
	for _, stride := range []int{dim, 161, 8 * dim} {
		for _, rows := range []int{2, 3, 32, 513} {
			// Use a shifted head with a clipped final stride.
			keys := make([]uint16, 5+(start+rows-1)*stride+dim)[5:]
			for i := range keys {
				keys[i] = F32ToF16(rng.Float32()*2 - 1)
			}
			got, want := make([]float32, 4*rows), make([]float32, 4*rows)
			f16AttentionScoresByRow(q, keys, want, stride, start, rows, scale)
			if !attentionScores4x128F16(q, keys, got, stride, start, rows, scale) {
				t.Fatalf("stride=%d rows=%d: bulk kernel unavailable", stride, rows)
			}
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("stride=%d rows=%d score=%d: bulk %.9g, per row %.9g", stride, rows, i, got[i], want[i])
				}
			}
			if attentionScores4x128F16(q, keys[:len(keys)-1], got, stride, start, rows, scale) ||
				attentionScores4x128F16(q, keys, got[:len(got)-1], stride, start, rows, scale) ||
				attentionScores4x128F16(q[:len(q)-1], keys, got, stride, start, rows, scale) {
				t.Fatalf("stride=%d rows=%d: short tensor accepted", stride, rows)
			}
		}
	}
}

func f16AttentionScoresByRow(q []float32, keys []uint16, out []float32, stride, start, rows int, scale float32) {
	const dim = 128
	for i := range rows {
		a, b, c, d := dotF32F16x4(&q[0], &q[dim], &q[2*dim], &q[3*dim], &keys[(start+i)*stride], dim)
		out[i], out[rows+i], out[2*rows+i], out[3*rows+i] = a*scale, b*scale, c*scale, d*scale
	}
}

func BenchmarkAttentionScores4x128F16(b *testing.B) {
	const dim, stride, scale = 128, 1024, float32(0.08838835)
	for _, rows := range []int{64, 512, 2048, 8192} {
		rng := rand.New(rand.NewSource(194))
		q := randomVec(rng, 4*dim)
		keys := make([]uint16, rows*stride)
		for i := range keys {
			keys[i] = F32ToF16(rng.Float32()*2 - 1)
		}
		out := make([]float32, 4*rows)
		b.Run(fmt.Sprintf("rows=%d/per_row", rows), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				f16AttentionScoresByRow(q, keys, out, stride, 0, rows, scale)
			}
		})
		b.Run(fmt.Sprintf("rows=%d/paired", rows), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if !attentionScores4x128F16(q, keys, out, stride, 0, rows, scale) {
					b.Fatal("bulk kernel unavailable")
				}
			}
		})
	}
}

func TestAttentionScores4x128BitExact(t *testing.T) {
	const dim = 128
	const scale float32 = 0.08838835
	rng := rand.New(rand.NewSource(192))
	q0, q1, q2, q3 := randomVec(rng, dim), randomVec(rng, dim), randomVec(rng, dim), randomVec(rng, dim)
	queries := [][]float32{q0, q1, q2, q3}
	for _, stride := range []int{dim, 161, 8 * dim} {
		for _, rows := range []int{1, 2, 7, 129, 257} {
			// Start at a nonzero head offset with no room after the last key.
			keys := randomVec(rng, 3+(rows-1)*stride+dim)[3:]
			scores := make([]float32, 4*rows)
			if !attentionScores4x128(scores, keys, stride, rows, scale, q0, q1, q2, q3) {
				t.Fatalf("shape declined: stride=%d rows=%d", stride, rows)
			}
			for q, query := range queries {
				for row := range rows {
					want := DotF32(query, keys[row*stride:][:dim]) * scale
					if got := scores[q*rows+row]; math.Float32bits(got) != math.Float32bits(want) {
						t.Fatalf("stride=%d rows=%d query=%d key=%d: bulk %.9g, scalar %.9g", stride, rows, q, row, got, want)
					}
				}
			}
			if attentionScores4x128(scores, keys[:len(keys)-1], stride, rows, scale, q0, q1, q2, q3) {
				t.Fatalf("accepted clipped key rows: stride=%d rows=%d", stride, rows)
			}
			if attentionScores4x128(scores[:len(scores)-1], keys, stride, rows, scale, q0, q1, q2, q3) {
				t.Fatalf("accepted short output: stride=%d rows=%d", stride, rows)
			}
		}
	}
}

func TestGQA4BulkAttentionBitExact(t *testing.T) {
	const dim, stride, start, end = 128, 1024, 3, 4099
	previous := bulkAttentionScoreMode
	t.Cleanup(func() { bulkAttentionScoreMode = previous })
	bulkAttentionScoreMode = "1"
	rng := rand.New(rand.NewSource(236))
	q := randomVec(rng, 4*dim)
	keys := randomVec(rng, end*stride+dim)
	values := randomVec(rng, end*stride+dim)
	for _, k := range [][]float32{keys, keys[:len(keys)-1]} {
		for _, v := range [][]float32{values, values[:len(values)-stride]} {
			for _, softcap := range []float32{0, 2.5} {
				got := randomVec(rng, 4*dim)
				want := append([]float32(nil), got...)
				gqa4PriorAttention(q, k, v, stride, dim, start, end, .08838, softcap, want)
				onlineAttentionGroup4(q, k, v, stride, stride, dim, dim, start, end, .08838, softcap, got)
				for i, value := range got {
					if math.Float32bits(value) != math.Float32bits(want[i]) {
						t.Fatalf("K=%d V=%d softcap=%g output=%d: got %g want %g", len(k), len(v), softcap, i, value, want[i])
					}
				}
			}
		}
	}
}

func attentionExpWeightsScalarTest(scores []float32, max float32) float32 {
	var denom float32
	for i, v := range scores {
		w := fastExpF32(v - max)
		scores[i] = w
		denom += w
	}
	return denom
}

func TestAttentionExpWeightsNEONBitExact(t *testing.T) {
	old := bulkAttentionScoreMode
	bulkAttentionScoreMode = "1"
	t.Cleanup(func() { bulkAttentionScoreMode = old })
	rng := rand.New(rand.NewSource(62047))
	scores := []float32{-100, -87.33654, 0, math.Float32frombits(0x80000000), float32(math.Inf(-1))}
	for k := -126; k < 0; k++ {
		b := float32((float64(k) + .5) * math.Ln2)
		scores = append(scores, b, math.Nextafter32(b, float32(math.Inf(-1))), math.Nextafter32(b, float32(math.Inf(1))))
	}
	for range 6000 {
		scores = append(scores, -rng.Float32()*120)
	}
	for _, max := range []float32{0, 3.319} {
		for offset := range 5 {
			original := scores[offset : len(scores)-offset]
			want, got := slices.Clone(original), slices.Clone(original)
			sum := attentionExpWeightsScalarTest(want, max)
			candidate, ok := attentionExpWeights(got, max)
			if !ok {
				t.Fatal("vector weights declined finite maximum")
			}
			for i, x := range got {
				if math.Float32bits(x) != math.Float32bits(want[i]) {
					t.Fatalf("offset=%d maximum=%g i=%d argument=%g: got=%g want=%g", offset, max, i, original[i]-max, x, want[i])
				}
			}
			if math.Float32bits(candidate) != math.Float32bits(sum) {
				t.Fatalf("offset=%d maximum=%g: sum=%g want=%g", offset, max, candidate, sum)
			}
		}
	}
	withNaN := []float32{-2, float32(math.NaN()), -3, -1, 0}
	denom, ok := attentionExpWeights(withNaN, 0)
	if !ok || !math.IsNaN(float64(withNaN[1])) || !math.IsNaN(float64(denom)) {
		t.Fatal("vector weights did not propagate a NaN score")
	}
}

func TestWeightedVSumWithSinkNEONBitExact(t *testing.T) {
	old := bulkAttentionScoreMode
	t.Cleanup(func() { bulkAttentionScoreMode = old })
	const dim, stride, start = 128, 1024, 3
	rng := rand.New(rand.NewSource(62048))
	values := randomVec(rng, (start+131)*stride)
	for _, tc := range []struct {
		rows          int
		softcap, sink float32
		hasSink       bool
	}{
		{128, 0, 0, false}, {129, 0, -2, true},
		{130, 1.5, 0, false}, {131, 1.5, 3, true},
	} {
		want, wantOut := randomVec(rng, tc.rows), randomVec(rng, dim)
		got, gotOut := slices.Clone(want), slices.Clone(wantOut)
		bulkAttentionScoreMode = "0"
		weightedVSumWithSink(want, values, stride, dim, start, tc.softcap, tc.sink, tc.hasSink, wantOut)
		bulkAttentionScoreMode = "1"
		weightedVSumWithSink(got, values, stride, dim, start, tc.softcap, tc.sink, tc.hasSink, gotOut)
		sameBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
		if !slices.EqualFunc(got, want, sameBits) || !slices.EqualFunc(gotOut, wantOut, sameBits) {
			t.Fatalf("rows=%d: NEON changed softmax weights or weighted values", tc.rows)
		}
	}
}

func BenchmarkAttentionExpWeightsNEON(b *testing.B) {
	old := bulkAttentionScoreMode
	bulkAttentionScoreMode = "1"
	defer func() { bulkAttentionScoreMode = old }()
	for _, n := range []int{128, 512, 2048} {
		rng := rand.New(rand.NewSource(55))
		src, w := make([]float32, n), make([]float32, n)
		for i := range src {
			src[i] = -rng.Float32() * 14
		}
		for _, vector := range []bool{false, true} {
			b.Run(fmt.Sprintf("rows=%d/vector=%t", n, vector), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					copy(w, src)
					if vector {
						if _, ok := attentionExpWeights(w, 0); !ok {
							b.Fatal("vector unavailable")
						}
					} else {
						attentionExpWeightsScalarTest(w, 0)
					}
				}
			})
		}
	}
}
