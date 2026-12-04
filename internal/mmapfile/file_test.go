//go:build !js && !wasip1

package mmapfile

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestOpenMmapReadsBytesAndCloses(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "sample.bin")
	want := []byte("gopherllm")
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatal(err)
	}

	mapped, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(mapped.Bytes()) != string(want) {
		t.Fatalf("mapped bytes = %q, want %q", mapped.Bytes(), want)
	}
	if mapped.Len() != len(want) {
		t.Fatalf("len = %d, want %d", mapped.Len(), len(want))
	}
	switch runtime.GOOS {
	case "windows", "linux", "darwin":
		if !mapped.IsMapped() {
			t.Fatal("expected a real OS mapping on this platform, got the read-copy fallback")
		}
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if mapped.IsMapped() && !mapped.SameFile(info) {
		t.Fatal("mapping did not recognize the original file")
	}
	if err := mapped.Close(); err != nil {
		t.Fatal(err)
	}
	if mapped.Len() != 0 {
		t.Fatalf("len after close = %d, want 0", mapped.Len())
	}
	if mapped.SameFile(info) {
		t.Fatal("closed mapping still reports the original file")
	}
	if err := mapped.Close(); err != nil {
		t.Fatalf("second close: %v", err)
	}
}

func TestOpenMmapEmptyFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "empty.bin")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}

	mapped, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer mapped.Close()
	if mapped.Len() != 0 || len(mapped.Bytes()) != 0 {
		t.Fatalf("empty file: len=%d bytes=%d, want zero", mapped.Len(), len(mapped.Bytes()))
	}
}

func TestOpenMappedRequiresARealMapping(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.bin")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if f, err := OpenMapped(path); f != nil || !errors.Is(err, errEmptyMapping) {
		t.Fatalf("strict mmap of an empty file: file=%v, err=%v", f, err)
	}
	if err := os.WriteFile(path, []byte("test model"), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := OpenMapped(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if !f.IsMapped() || string(f.Bytes()) != "test model" {
		t.Fatal("strict mmap did not return the mapped contents")
	}
}

func TestOpenMmapMissingFile(t *testing.T) {
	_, err := Open(filepath.Join(t.TempDir(), "missing.bin"))
	if !os.IsNotExist(err) {
		t.Fatalf("OpenMmap missing file error = %v, want not exist", err)
	}
}
