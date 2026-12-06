//go:build windows

package engine

import (
	"syscall"
	"unsafe"
)

var globalMemoryStatus = syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")

func platformModelMemory() uint64 {
	var status struct {
		length      uint32
		load        uint32
		totalPhys   uint64
		availPhys   uint64
		totalPage   uint64
		availPage   uint64
		totalVirt   uint64
		availVirt   uint64
		availExtend uint64
	}
	status.length = uint32(unsafe.Sizeof(status))
	ok, _, _ := globalMemoryStatus.Call(uintptr(unsafe.Pointer(&status)))
	if ok == 0 {
		return 0
	}
	return status.totalPhys
}
