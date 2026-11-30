//go:build arm64

package cpuinfo

import "os"

// HasI8MM reports whether the OS advertises the ARM integer matrix
// multiplication extension. It never probes by executing an instruction.
func HasI8MM() bool {
	return os.Getenv("GOPHERLLM_DISABLE_SIMD") == "" && probeI8MM()
}
