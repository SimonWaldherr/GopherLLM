//go:build !darwin && !linux && !js && !wasip1

package mmapfile

func Anonymous(size int) (*File, error) { return &File{data: make([]byte, size)}, nil }
