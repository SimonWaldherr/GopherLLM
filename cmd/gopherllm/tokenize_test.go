package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/internal/testmodel"
	"github.com/SimonWaldherr/GopherLLM/internal/tokenizer"
)

func TestTokenizeCLIHeaderOnly(t *testing.T) {
	path := filepath.Join(t.TempDir(), "header.gguf")
	if err := testmodel.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	file, err := gopherllm.ParseGGUFQuiet(data)
	if err != nil {
		t.Fatal(err)
	}
	// No tensors remain. Accidentally loading a Runner would fail.
	if err := os.Truncate(path, int64(file.DataOffset)); err != nil {
		t.Fatal(err)
	}
	cfg, err := parseCLI([]string{path, "--tokenize", "A"})
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := analyzeGGUF(path, cfg, &buf); err != nil {
		t.Fatal(err)
	}
	var got tokenizer.Inspection
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.TokenCount != 2 || !slices.Equal(got.IDs, []uint32{1, 36}) || !slices.Equal(got.Pieces,
		[]tokenizer.InspectedPiece{{Text: "<s>"}, {Text: "A"}}) {
		t.Fatalf("inspection: %s", buf.String())
	}
}

func TestTokenizeCLIOptions(t *testing.T) {
	for _, text := range []string{"", "--config", "--preset"} {
		cfg, err := parseCLI([]string{"--tokenize", text, "model.gguf"})
		if err != nil || cfg.tokenize == nil || *cfg.tokenize != text {
			t.Fatalf("text %q: %v", text, err)
		}
	}
	for _, flags := range [][]string{{"--tokenize"}, {"--tokenize", "", "--tokenize", "x"}, {"--serve", ":8080", "--tokenize", "test"}, {"--tokenize", "a", "--analyze"}} {
		if _, err := parseCLI(flags); err == nil {
			t.Fatalf("accepted %q", flags)
		}
	}
}
