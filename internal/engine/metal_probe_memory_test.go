package engine

import (
	"os"
	"path/filepath"
	"testing"
)

func TestMetalProbeMemoryAdmission(t *testing.T) {
	const gib = 1 << 30
	for _, tt := range []struct {
		name        string
		options     LoadOptions
		size, limit int64
		skip        bool
	}{
		{name: "unknown limit", size: 33 * gib},
		{name: "fits", size: 30 * gib, limit: 32 * gib},
		{name: "exceeds budget", size: 30*gib + 1, limit: 32 * gib, skip: true},
		{name: "already out of core", options: LoadOptions{OutOfCore: true}, size: gib, limit: 32 * gib, skip: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			reason := metalProbeMemoryReason(tt.options, tt.size, uint64(tt.limit))
			if (reason != "") != tt.skip {
				t.Fatalf("Metal admission reason = %q, want skip=%t", reason, tt.skip)
			}
		})
	}
}

func TestMetalProbeKeyTracksMemoryBudget(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPHERLLM_MODEL_MEMORY_MIB", "1")
	low, err := metalProbeKey(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPHERLLM_MODEL_MEMORY_MIB", "2")
	high, err := metalProbeKey(path)
	if err != nil || high == low {
		t.Fatalf("Metal cache key reused across memory budgets: %q, %v", high, err)
	}
}

func TestMetalProbeSkipsReadingOversizedModel(t *testing.T) {
	if !MetalAvailable() {
		t.Skip("Metal is unavailable")
	}
	t.Setenv("GOPHERLLM_MODEL_MEMORY_MIB", "64")
	path := filepath.Join(t.TempDir(), "oversized.gguf")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	// Deliberately omit the GGUF header to catch attempts to open the model
	// for calibration before comparing its file size against the budget.
	if err := os.Truncate(path, 64<<20); err != nil {
		t.Fatal(err)
	}
	direct, err := ProbeMetal(path, LoadOptions{}, 2)
	if err != nil || !direct.Available || direct.UseMetal || direct.Reason == "" {
		t.Fatalf("oversized direct probe = %+v, %v", direct, err)
	}
	auto, cached, err := ProbeMetalOrCached(path, LoadOptions{}, 2, false)
	if err != nil || cached || auto != direct {
		t.Fatalf("oversized auto probe = %+v, cached=%t, %v; want %+v", auto, cached, err, direct)
	}
}
