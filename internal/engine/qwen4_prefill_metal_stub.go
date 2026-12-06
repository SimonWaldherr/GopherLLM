//go:build !darwin || !cgo || !metal

package engine

func (*Runner) qwen4MetalPrefillReady() bool { return false }
func (*Runner) qwen4MetalPrefillInputs(int, []float32, []float32, []float32, int) bool {
	return false
}
func (*Runner) qwen4MetalPrefillOutput(int, []float32, int, []float32, int) bool {
	return false
}
