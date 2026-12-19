//go:build !linux

package engine

func (*expertLayer) targetPages([]*MmapFile) bool { return false }
func (*expertLayer) hint(expertPlanes)            {}
