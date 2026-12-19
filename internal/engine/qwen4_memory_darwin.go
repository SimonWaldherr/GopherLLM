//go:build darwin

package engine

import (
	"encoding/binary"
	"syscall"
)

func qwen4HostMemory() uint64 {
	raw, err := syscall.Sysctl("hw.memsize")
	if err != nil || len(raw) < 7 || len(raw) > 8 {
		return 0
	}
	// Sysctl strips one trailing NUL even when the value is binary.
	var value [8]byte
	copy(value[:], raw)
	return binary.LittleEndian.Uint64(value[:])
}

func qwen4MemoryPressureNormal() bool {
	pressure, known := darwinMemoryPressure()
	return known && !pressure
}

func darwinMemoryPressure() (bool, bool) {
	level, err := syscall.SysctlUint32("kern.memorystatus_vm_pressure_level")
	// XNU exports the dispatch mask (NORMAL = 1), not its internal enum.
	return level != 1, err == nil
}

func expertPressureProbe() func() (bool, bool) {
	return darwinMemoryPressure
}
