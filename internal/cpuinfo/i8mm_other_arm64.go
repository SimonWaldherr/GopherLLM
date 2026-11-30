//go:build arm64 && !darwin && !linux

package cpuinfo

func probeI8MM() bool { return false }
