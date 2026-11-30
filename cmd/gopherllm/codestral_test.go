package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/internal/testmodel"
)

func TestRunFIMPreservesInsertionWhitespace(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "codestral-fixture.gguf")
	if err := testmodel.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	file, err := gopherllm.ParseGGUF(data)
	if err != nil {
		t.Fatal(err)
	}
	tokens, _ := file.Metadata["tokenizer.ggml.tokens"].AsStringArray()
	space := slices.Index(tokens, " ")
	tokens[space] = "▁"
	tokens[slices.Index(tokens, "%")] = "[PREFIX]"
	tokens[slices.Index(tokens, "@")] = "[SUFFIX]"
	plans := make([]gopherllm.PlannedTensor, 0, len(file.Tensors)+1)
	for _, tensor := range file.Tensors {
		plans = append(plans, gopherllm.PlannedTensor{Name: tensor.Name, Dims: tensor.Dims, DType: tensor.DType})
	}
	plans = append(plans, gopherllm.PlannedTensor{Name: "output.bias", Dims: []uint64{uint64(len(tokens))}, DType: gopherllm.GGMLTypeF32})
	var model bytes.Buffer
	writer, err := gopherllm.NewGGUFWriter(&model, file.Metadata, plans, 32)
	if err != nil {
		t.Fatal(err)
	}
	for _, tensor := range file.Tensors {
		offset := file.DataOffset + int(tensor.Offset)
		if err := writer.WriteTensor(data[offset : offset+4*tensor.Numel()]); err != nil {
			t.Fatal(err)
		}
	}
	bias := make([]byte, len(tokens)*4)
	binary.LittleEndian.PutUint32(bias[space*4:], math.Float32bits(1000))
	if err := writer.WriteTensor(bias); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, model.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}

	suffix := filepath.Join(dir, "after.txt")
	if err := os.WriteFile(suffix, []byte("\n    return value"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, flags := range [][]string{{"--suffix-file", suffix}, {"--suffix", ""}} {
		var output bytes.Buffer
		args := append([]string{"--model", path, "--prefix", "def", "--max-tokens", "2"}, flags...)
		err := runFIM(t.Context(), args, &output, io.Discard)
		if err != nil || output.String() != "  " {
			t.Fatalf("runFIM(%v) wrote %q, want two insertion spaces (err=%v)", flags, output.String(), err)
		}
	}
}

func TestRunFIMRejectsMissingInputsAndUnsupportedTokenizer(t *testing.T) {
	var help bytes.Buffer
	if err := runFIM(t.Context(), []string{"--help"}, io.Discard, &help); err != nil || !strings.Contains(help.String(), "--suffix") {
		t.Fatalf("FIM help = %q, err=%v", help.String(), err)
	}
	path := filepath.Join(t.TempDir(), "ordinary.gguf")
	if err := testmodel.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		args []string
		want string
	}{
		{[]string{"--prefix", "def"}, "exactly one"},
		{[]string{"--prefix", "def", "--prefix-file", "before.txt", "--suffix", "}"}, "exactly one"},
		{[]string{"--prefix", "def", "--suffix", ""}, "requires [PREFIX] and [SUFFIX]"},
	} {
		args := append([]string{"--model", path}, test.args...)
		err := runFIM(t.Context(), args, io.Discard, io.Discard)
		if err == nil || !strings.Contains(err.Error(), test.want) {
			t.Fatalf("runFIM(%v) = %v, want %q", test.args, err, test.want)
		}
	}
}
