//go:build !arm64

package engine

func attentionExpWeights(scores []float32, maximum float32) (float32, bool) {
	return 0, false
}

func attentionScores4x128(scores, keys []float32, stride, rows int, scale float32, q0, q1, q2, q3 []float32) bool {
	return false
}

func attentionScores4x128F16(queries []float32, keys []uint16, scores []float32, stride, start, rows int, scale float32) bool {
	return false
}
