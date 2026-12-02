package engine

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
