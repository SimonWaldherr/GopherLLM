package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/internal/testmodel"
)

func TestGGUFReportCLI(t *testing.T) {
	path := filepath.Join(t.TempDir(), "example.gguf")
	if err := testmodel.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	run := func(args ...string) error {
		out.Reset()
		cfg, err := parseCLI(append([]string{path}, args...))
		if err != nil {
			return err
		}
		if !cfg.analyze {
			t.Fatalf("analysis not selected for %v", args)
		}
		return analyzeGGUF(path, cfg, &out)
	}
	if err := run("--analyze-json", "--check-gguf", "--analyze-context", "16", "--compare-gguf", path, "--tensor-filter", "ffn_", "--tensor-limit", "1", "--tensor-offset", "1"); err != nil {
		t.Fatal(err)
	}
	var r gopherllm.GGUFReport
	if err := json.Unmarshal(out.Bytes(), &r); err != nil {
		t.Fatal(err)
	}
	if r.Layout == nil || !r.Layout.Complete || r.KV == nil || r.KV.ContextTokens != 16 || r.Comparison == nil || *r.Comparison.TensorBytesDelta != 0 || len(r.Tensors) != 1 || r.Matches != 4 || r.Offset != 1 || strings.Contains(out.String(), path) {
		t.Fatalf("report: %s", out.String())
	}
	if err := run("--analyze-layers", "--tensor-filter", "ffn_"); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"architecture:", "layout check:", "storage by block:", "blk.0", "matching tensors: 4", "dims="} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("missing %q: %s", want, out.String())
		}
	}
	if err := os.Truncate(path, r.Layout.HeaderBytes); err != nil {
		t.Fatal(err)
	}
	if err := run("--check-gguf", "--analyze-json"); err == nil || !json.Valid(out.Bytes()) || !strings.Contains(out.String(), "out_of_bounds") {
		t.Fatalf("truncated: %v %s", err, out.String())
	}
	if err := run("--analyze"); err != nil {
		t.Fatalf("diagnostic report: %v", err)
	}
}

func TestGGUFReportCLIOptions(t *testing.T) {
	for _, args := range [][]string{{"--analyze-context", "0"}, {"--tensor-limit", "501"}, {"--tensor-offset", "-1"}, {"--tensor-filter", ""}, {"--compare-gguf"}, {"--analyze-json", "--find-token", "a"}, {"--check-gguf", "--compress"}, {"--analyze-json", "--serve", ":8000"}} {
		if _, err := parseCLI(args); err == nil {
			t.Errorf("accepted %q", args)
		}
	}
}
