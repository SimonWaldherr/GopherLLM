package engine

import "unsafe"

// A loaded tensor may have been padded into Go-owned storage. Only a complete
// view of the original OS mapping may escape to Metal through bytesNoCopy.
func weightBytesInMapping(raw, mapping []byte) bool {
	if len(raw) == 0 || len(raw) > len(mapping) {
		return false
	}
	base := uintptr(unsafe.Pointer(unsafe.SliceData(mapping)))
	address := uintptr(unsafe.Pointer(unsafe.SliceData(raw)))
	return address >= base && address-base <= uintptr(len(mapping)-len(raw))
}

func weightBytesInMetalMappings(raw, primary []byte, shards [][]byte) bool {
	if weightBytesInMapping(raw, primary) {
		return true
	}
	for _, shard := range shards {
		if weightBytesInMapping(raw, shard) {
			return true
		}
	}
	return false
}
