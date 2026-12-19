package engine

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"unsafe"
)

// Align the start down within the owning file mapping. GGUF planes need
// not start on page boundaries. Keep the final partial page (Linux rounds
// the end up). Never advise a heap-backed copy of a tensor.
func expertPageRange(mapping, raw []byte) []byte {
	if len(raw) == 0 || len(raw) > len(mapping) {
		return nil
	}
	offset := uintptr(unsafe.Pointer(&raw[0])) - uintptr(unsafe.Pointer(&mapping[0]))
	if offset > uintptr(len(mapping)-len(raw)) {
		return nil
	}
	return mapping[int(offset)&-os.Getpagesize() : int(offset)+len(raw)]
}

func (l *expertLayer) targetPages(files []*MmapFile) bool {
	var mappings expertPlanes
	for i, w := range l.banks() {
		if w == nil {
			continue
		}
		raw := w.Weight.Raw
		for _, m := range files {
			if m != nil && m.IsMapped() && expertPageRange(m.Bytes(), raw) != nil {
				mappings[i] = m.Bytes()
				break
			}
		}
		if mappings[i] == nil {
			return false
		}
	}
	// Avoid fault-driven read-around into adjacent experts. Give the
	// kernel explicit contiguous ranges as soon as the router picks them.
	var advised bool
	for i, w := range l.banks() {
		if w != nil && syscall.Madvise(expertPageRange(mappings[i], w.Weight.Raw), syscall.MADV_RANDOM) == nil {
			advised = true
		}
	}
	if advised {
		l.mappings = mappings
	}
	return advised
}

func (l *expertLayer) hint(planes expertPlanes) {
	for i, raw := range planes {
		if pages := expertPageRange(l.mappings[i], raw); len(pages) > 0 {
			_ = syscall.Madvise(pages, syscall.MADV_WILLNEED)
		}
	}
}

// Prefer reclaim events in the controlling cgroup to host-wide free RAM.
// Outside cgroup v2 use process major faults as a paging signal.
func expertPressureProbe() func() (bool, bool) {
	groups, _ := os.ReadFile("/proc/self/cgroup")
	for _, line := range strings.Split(string(groups), "\n") {
		if !strings.HasPrefix(line, "0::/") {
			continue
		}
		const root = "/sys/fs/cgroup"
		path := filepath.Join(root, filepath.Clean(line[3:]))
		var target string
		var limit uint64
		for ; ; path = filepath.Dir(path) {
			for _, name := range []string{"memory.max", "memory.high"} {
				data, err := os.ReadFile(filepath.Join(path, name))
				if err != nil {
					continue
				}
				n, err := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 64)
				if err == nil && (limit == 0 || n < limit) {
					target = filepath.Join(path, "memory.events")
					limit = n
				}
			}
			if path == root {
				break
			}
		}
		if target != "" {
			return expertCounterProbe(func() (uint64, bool) {
				data, err := os.ReadFile(target)
				if err != nil {
					return 0, false
				}
				var n uint64
				for line := range strings.SplitSeq(string(data), "\n") {
					name, value, _ := strings.Cut(line, " ")
					if name == "max" || name == "high" {
						v, _ := strconv.ParseUint(value, 10, 64)
						n += v
					}
				}
				return n, true
			})
		}
	}
	return expertCounterProbe(func() (uint64, bool) {
		var ru syscall.Rusage
		err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru)
		return uint64(ru.Majflt), err == nil
	})
}

func expertCounterProbe(read func() (uint64, bool)) func() (bool, bool) {
	prev, valid := read()
	return func() (bool, bool) {
		now, ok := read()
		high := now > prev && now-prev >= 8
		known := ok && valid
		prev, valid = now, ok
		return high, known
	}
}
