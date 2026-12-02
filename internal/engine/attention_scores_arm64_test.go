package engine

import (
	"math"
	"math/rand"
	"testing"
)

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
