//go:build darwin

package engine

func platformModelMemory() uint64 { return qwen4HostMemory() }
