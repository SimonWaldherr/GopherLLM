//go:build darwin && cgo && benchusage

package benchmetrics

/*
#cgo CFLAGS: -x objective-c
#cgo LDFLAGS: -framework Metal -framework Foundation
#include "metal_darwin.h"
#include <libproc.h>
#include <unistd.h>

static int benchmark_disk_read_bytes(uint64_t *read_bytes) {
	struct rusage_info_v2 info = {0};
	if (proc_pid_rusage(getpid(), RUSAGE_INFO_V2, (rusage_info_t *) &info) != 0) {
		return 0;
	}
	*read_bytes = info.ri_diskio_bytesread;
	return 1;
}
*/
import "C"

// MetalAllocatedBytes samples the default device on Apple Silicon.
func MetalAllocatedBytes() uint64 {
	return uint64(C.benchmark_metal_allocated_bytes())
}

func DiskReadBytes() (uint64, bool) {
	var read C.uint64_t
	ok := C.benchmark_disk_read_bytes(&read) != 0
	return uint64(read), ok
}
