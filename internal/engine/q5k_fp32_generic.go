//go:build !arm64

package engine

func matvecQ5KF32Rows(data []byte, x, out []float32, rows, cols, rowBytes int) {
	matvecQ5KF32Scalar(data, x, out, rows, cols, rowBytes)
}
