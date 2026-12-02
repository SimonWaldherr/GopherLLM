//go:build !darwin || !cgo

package yolo

func yoloGEMM(m, n, k int, a, b, c []float32) { yoloGEMMPortable(m, n, k, a, b, c) }

func yoloBiasSiLUAccelerate(_ int, _, _ []float32) bool { return false }

func (*yoloAttention) attendAccelerate(_, _, _ []float32, _ int, _ float32) bool {
	return false
}
