//go:build linux

package engine

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCgroupMemoryLimitIncludesAncestors(t *testing.T) {
	root := t.TempDir()
	group := filepath.Join(root, "parent", "worker")
	if err := os.MkdirAll(group, 0o755); err != nil {
		t.Fatal(err)
	}
	for directory, limit := range map[string]string{root: "9000\n", filepath.Dir(group): "4000\n", group: "max\n"} {
		if err := os.WriteFile(filepath.Join(directory, "memory.max"), []byte(limit), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if got := cgroupMemoryLimit(8000, root, "/parent/worker", "memory.max"); got != 4000 {
		t.Fatalf("memory limit = %d, want 4000", got)
	}
	if got := cgroupMemoryLimit(2000, root, "/parent/worker", "memory.max"); got != 2000 {
		t.Fatalf("physical capacity must remain the upper bound, got %d", got)
	}
}
