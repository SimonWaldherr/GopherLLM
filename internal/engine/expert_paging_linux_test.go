package engine

import (
	"os"
	"path/filepath"
	"testing"
)

func TestExpertStreamingPageRange(t *testing.T) {
	page := os.Getpagesize()
	data := make([]byte, 4*page)
	mapped := data[page : 3*page]
	for _, invalid := range [][]byte{nil, data[:page], data[page-1 : page+1], data[3*page-1 : 3*page+1], make([]byte, 1)} {
		if expertPageRange(mapped, invalid) != nil {
			t.Fatal("advised an unrelated page")
		}
	}
	span := expertPageRange(mapped, mapped[page+32:page+129])
	if len(span) != 129 || &span[0] != &mapped[page] {
		t.Fatal("wrong page span")
	}
}

func TestExpertStreamingTargeted(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := os.WriteFile(path, buildSparseFixture("llama", false, 0, false, true, true), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPHERLLM_MOE_PREFETCH", "1")
	t.Setenv("GOPHERLLM_MOE_CACHE_MIB", "0")
	t.Setenv("GOPHERLLM_MOE_TELEMETRY", "0")
	for _, setting := range []string{"targeted", "os", ""} {
		t.Setenv("GOPHERLLM_MOE_READAHEAD", setting)
		r, _, err := RunnerFromPathWithOptions(path, LoadOptions{OutOfCore: true, Prefault: MmapPrefaultNone})
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		if (r.experts.stats.TargetedLayers == 1) != (setting == "targeted") {
			t.Fatalf("setting %q: %+v", setting, r.experts.stats)
		}
	}
}

func TestExpertStreamingPressureEvents(t *testing.T) {
	n := uint64(1)
	valid := true
	sample := expertCounterProbe(func() (uint64, bool) { return n, valid })
	for _, step := range []struct {
		counter               uint64
		readable, high, known bool
	}{
		{10, true, true, true}, {13, true, false, true}, {0, true, false, true}, {100, false, false, false}, {102, true, false, false}, {110, true, true, true},
	} {
		n, valid = step.counter, step.readable
		high, known := sample()
		if known != step.known || (known && high != step.high) {
			t.Fatalf("step %+v: high=%t known=%t", step, high, known)
		}
	}
}
