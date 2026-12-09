//go:build !arm64

package engine

func dotQ4KRowsPaired(_ []byte, _, _ []float32, _, _, start, _ int, _ []float32) int {
	return start
}
