package engine

//go:noescape
func attentionExpWeightsNEON(scores *float32, n int, maximum float32) float32

func attentionExpWeights(scores []float32, maximum float32) (float32, bool) {
	n := len(scores) &^ 3
	if n == 0 || !finite32(maximum) || !useBulkAttentionScores(128, len(scores)) {
		return 0, false
	}
	denom := attentionExpWeightsNEON(&scores[0], n, maximum)
	for i := n; i < len(scores); i++ {
		w := fastExpF32(scores[i] - maximum)
		scores[i] = w
		denom += w
	}
	return denom, true
}

//go:noescape
func attentionScores4x128NEON(packedQ, keys, scores *float32, stride, rows int, scale float32)

func attentionScores4x128(scores, keys []float32, stride, rows int, scale float32, q0, q1, q2, q3 []float32) bool {
	const channels = 128
	if rows <= 0 || rows > len(scores)/4 || stride < channels || len(keys) < channels || rows-1 > (len(keys)-channels)/stride ||
		len(q0) < channels || len(q1) < channels || len(q2) < channels || len(q3) < channels {
		return false
	}
	var transposed [channels * 4]float32
	for i := range channels {
		transposed[4*i], transposed[4*i+1], transposed[4*i+2], transposed[4*i+3] = q0[i], q1[i], q2[i], q3[i]
	}
	attentionScores4x128NEON(&transposed[0], &keys[0], &scores[0], stride, rows, scale)
	return true
}

//go:noescape
func attentionScores4x128F16NEON(queries *float32, keys *uint16, scores *float32, stride, rows int, scale float32)

func attentionScores4x128F16(queries []float32, keys []uint16, scores []float32, stride, start, rows int, scale float32) bool {
	const channels = 128
	if rows < 2 || rows > len(scores)/4 || stride < channels || len(keys) < channels ||
		len(queries) < 4*channels || start < 0 || start > (len(keys)-channels)/stride ||
		rows-1 > (len(keys)-channels)/stride-start {
		return false
	}
	attentionScores4x128F16NEON(&queries[0], &keys[start*stride], &scores[0], stride, rows, scale)
	if rows%2 != 0 {
		last := rows - 1
		a, b, c, d := dotF32F16x4NEON(&queries[0], &queries[channels], &queries[2*channels], &queries[3*channels], &keys[(start+last)*stride], channels)
		scores[last], scores[rows+last] = a*scale, b*scale
		scores[2*rows+last], scores[3*rows+last] = c*scale, d*scale
	}
	return true
}
