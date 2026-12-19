//go:build !darwin || !cgo || !benchusage

package benchmetrics

import (
	"os"
	"runtime"
	"strconv"
	"strings"
)

func MetalAllocatedBytes() uint64 { return 0 }

func DiskReadBytes() (uint64, bool) {
	if runtime.GOOS != "linux" {
		return 0, false
	}
	data, err := os.ReadFile("/proc/self/io")
	if err != nil {
		return 0, false
	}
	for line := range strings.SplitSeq(string(data), "\n") {
		if value, ok := strings.CutPrefix(line, "read_bytes: "); ok {
			bytes, err := strconv.ParseUint(value, 10, 64)
			return bytes, err == nil
		}
	}
	return 0, false
}
