//go:build !darwin && !linux && !windows

package engine

func platformModelMemory() uint64 { return 0 }
