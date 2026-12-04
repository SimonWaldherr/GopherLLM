package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/SimonWaldherr/GopherLLM/internal/outputfile"
)

type fileDigest struct {
	Name      string `json:"name"`
	SizeBytes int64  `json:"size_bytes"`
	SHA256    string `json:"sha256"`
}

type runManifest struct {
	SchemaVersion int            `json:"schema_version"`
	StartedAt     time.Time      `json:"started_at"`
	FinishedAt    time.Time      `json:"finished_at"`
	Environment   map[string]any `json:"environment"`
	Variants      []variant      `json:"variants"`
	Summary       runSummary     `json:"summary"`
	Pairs         []pairResult   `json:"pairs,omitempty"`
	Measurements  []measurement  `json:"measurements,omitempty"`
}

func loadFixtures(path string) ([]fixture, string, error) {
	var fixtures []fixture
	var data []byte
	var err error
	if path == "" {
		fixtures = syntheticFixtures()
		data, err = json.Marshal(fixtures)
	} else {
		data, err = os.ReadFile(path)
		if err == nil {
			err = json.Unmarshal(data, &fixtures)
		}
	}
	if err != nil {
		return nil, "", err
	}
	if len(fixtures) == 0 {
		return nil, "", fmt.Errorf("fixture suite is empty")
	}
	ids := make(map[string]bool, len(fixtures))
	for i, f := range fixtures {
		if f.ID == "" || ids[f.ID] || len(f.Messages) == 0 || f.MaxTokens < 0 {
			return nil, "", fmt.Errorf("fixture %d must have a unique ID, messages and a nonnegative max_tokens", i)
		}
		ids[f.ID] = true
	}
	return fixtures, digestBytes(data), nil
}

func digestBytes(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// IDs identify calls within one response. The name and canonical arguments
// determine whether two responses requested the same operation.
func outputDigest(text string, calls map[int]streamedCall) string {
	if len(calls) == 0 {
		return digestBytes([]byte(text))
	}
	type call struct {
		Name      string `json:"name"`
		Arguments any    `json:"arguments"`
	}
	canonical := make([]call, len(calls))
	for i, c := range calls {
		var arguments map[string]any
		dec := json.NewDecoder(strings.NewReader(c.Args))
		dec.UseNumber()
		_ = dec.Decode(&arguments) // OutputValid already checked the shape and index.
		canonical[i] = call{c.Name, arguments}
	}
	data, _ := json.Marshal(struct {
		Text  string `json:"text"`
		Calls []call `json:"calls"`
	}{text, canonical})
	return digestBytes(data)
}

// Hash after the measured requests so a sequential GGUF read cannot warm the
// measured model's file-backed pages. Shared files are read once.
func (m runManifest) write(path string) error {
	m.Variants = append([]variant(nil), m.Variants...)
	hashed := make(map[string]*fileDigest)
	for i, v := range m.Variants {
		if v.modelPath == "" {
			continue
		}
		file, ok := hashed[v.modelPath]
		if !ok {
			f, err := os.Open(v.modelPath)
			if err != nil {
				return err
			}
			h := sha256.New()
			size, err := io.Copy(h, f)
			closeErr := f.Close()
			if err != nil {
				return err
			}
			if closeErr != nil {
				return closeErr
			}
			file = &fileDigest{Name: filepath.Base(v.modelPath), SizeBytes: size, SHA256: hex.EncodeToString(h.Sum(nil))}
			hashed[v.modelPath] = file
		}
		m.Variants[i].ModelFile = file
	}
	return outputfile.Write(path, func(w io.Writer) error {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		return enc.Encode(m)
	})
}
