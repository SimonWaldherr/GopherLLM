//go:build linux

package engine

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

func platformModelMemory() uint64 {
	var info syscall.Sysinfo_t
	var capacity uint64
	if err := syscall.Sysinfo(&info); err == nil {
		capacity = uint64(info.Totalram) * max(1, uint64(info.Unit))
	}
	groups, err := os.ReadFile("/proc/self/cgroup")
	if err != nil {
		return capacity
	}
	for _, line := range strings.Split(string(groups), "\n") {
		fields := strings.SplitN(line, ":", 3)
		if len(fields) != 3 || !strings.HasPrefix(fields[2], "/") {
			continue
		}
		if fields[0] == "0" && fields[1] == "" {
			capacity = cgroupMemoryLimit(capacity, "/sys/fs/cgroup", fields[2], "memory.max")
		} else if strings.Contains(","+fields[1]+",", ",memory,") {
			capacity = cgroupMemoryLimit(capacity, "/sys/fs/cgroup/memory", fields[2], "memory.limit_in_bytes")
		}
	}
	return capacity
}

func cgroupMemoryLimit(capacity uint64, root, group, file string) uint64 {
	// A parent cgroup can impose a smaller limit than this process's group.
	// Checking the mount root also handles a container whose own group is its
	// cgroup mount root, regardless of the path reported in /proc/self/cgroup.
	for path := filepath.Join(root, strings.TrimPrefix(filepath.Clean(group), "/")); ; path = filepath.Dir(path) {
		if data, err := os.ReadFile(filepath.Join(path, file)); err == nil {
			if limit, err := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 64); err == nil {
				capacity = lowerMemoryLimit(capacity, limit)
			}
		}
		if path == root {
			return capacity
		}
	}
}
