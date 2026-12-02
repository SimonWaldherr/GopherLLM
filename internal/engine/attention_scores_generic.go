//go:build !arm64

package engine

func attentionScores4x128(scores, keys []float32, stride, rows int, scale float32, q0, q1, q2, q3 []float32) bool {
	return false
}
