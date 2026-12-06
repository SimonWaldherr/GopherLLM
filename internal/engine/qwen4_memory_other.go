//go:build !darwin

package engine

func qwen4HostMemory() uint64 { return 0 }

func qwen4MemoryPressureNormal() bool { return true }
