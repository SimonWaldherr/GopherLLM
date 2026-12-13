//go:build darwin || linux

package mmapfile

import "syscall"

// Anonymous allocates page-aligned storage that can be shared with Metal.
// The owner must close it after releasing all borrowed weight views.
func Anonymous(size int) (*File, error) {
	data, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		return nil, err
	}
	return &File{data: data, mapped: true}, nil
}
