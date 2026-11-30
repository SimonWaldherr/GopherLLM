//go:build darwin && arm64

package cpuinfo

import "syscall"

func probeI8MM() bool {
	value, err := syscall.SysctlUint32("hw.optional.arm.FEAT_I8MM")
	return err == nil && value != 0
}
