package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

func TestPairedRunWritesManifestOnFailure(t *testing.T) {
	t.Setenv("GOPHERLLM_EVAL_TOKEN", "baseline-secret-token")
	t.Setenv("GOPHERLLM_EVAL_CANDIDATE_TOKEN", "candidate-secret-token")
	const answer = "expected answer"
	var mu sync.Mutex
	var requests []string
	counts := map[string]int{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/")
		mu.Lock()
		requests = append(requests, name)
		counts[name]++
		call := counts[name]
		mu.Unlock()
		var payload struct {
			Model       string  `json:"model"`
			MaxTokens   int     `json:"max_tokens"`
			Seed        int64   `json:"seed"`
			Temperature float64 `json:"temperature"`
		}
		err := json.NewDecoder(r.Body).Decode(&payload)
		if err != nil || payload.Model != "test" || payload.MaxTokens != 2 || payload.Seed != 9 || payload.Temperature != 0 {
			t.Errorf("unexpected request body: %+v, %v", payload, err)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer "+name+"-secret-token" {
			t.Errorf("wrong credentials for %s", name)
		}
		if name == "candidate" && call == 4 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		text := answer
		if name == "candidate" && call == 3 {
			text = "wrong answer"
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: {\"object\":\"chat.completion.chunk\",\"model\":\"test\",\"choices\":[{\"index\":0,\"delta\":{\"content\":%q},\"finish_reason\":\"length\"}]}\n\n", text)
		fmt.Fprint(w, "data: {\"object\":\"chat.completion.chunk\",\"model\":\"test\",\"choices\":[],\"usage\":{\"prompt_tokens\":23,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	dir := t.TempDir()
	fixturesPath := filepath.Join(dir, "fixtures.json")
	modelPath := filepath.Join(dir, "weights.gguf")
	manifestPath := filepath.Join(dir, "manifest.json")
	fixtureData := []byte(`[{"id":"short","task":"recall","messages":[{"role":"user","content":"try"}],"max_tokens":2,"allow_length":true,"equals":"expected answer"}]`)
	modelData := []byte("test weights")
	for path, data := range map[string][]byte{fixturesPath: fixtureData, modelPath: modelData} {
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	var stdout, stderr bytes.Buffer
	args := []string{
		"-url", srv.URL + "/baseline", "-candidate-url", srv.URL + "/candidate", "-model", "test",
		"-kv-format", "FP32", "-candidate-kv-format", "FP16", "-model-file", modelPath, "-fixtures", fixturesPath,
		"-manifest", manifestPath, "-n", "3", "-warmup", "1", "-seed", "9",
	}
	if err := run(context.Background(), args, &stdout, &stderr); err == nil || !strings.Contains(err.Error(), "2 measured evaluations failed") {
		t.Fatalf("expected candidate failure, got %v\n%s\n%s", err, stdout.String(), stderr.String())
	}
	wantOrder := []string{"candidate", "baseline", "baseline", "candidate", "candidate", "baseline", "baseline", "candidate"}
	mu.Lock()
	gotOrder := append([]string(nil), requests...)
	mu.Unlock()
	if !slices.Equal(gotOrder, wantOrder) {
		t.Fatalf("request order: got %v, want %v", gotOrder, wantOrder)
	}
	data, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, sensitive := range []string{"-secret-token", answer, dir} {
		if bytes.Contains(data, []byte(sensitive)) || strings.Contains(stdout.String(), sensitive) {
			t.Fatalf("report contained %q", sensitive)
		}
	}
	var manifest runManifest
	if err := json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.SchemaVersion != 1 || manifest.FinishedAt.Before(manifest.StartedAt) || manifest.Environment["fixtures_sha256"] != digestBytes(fixtureData) {
		t.Fatalf("invalid run metadata: %+v", manifest)
	}
	wantSummary := runSummary{Kind: "summary", Evaluations: 6, FailedEvaluations: 2, Pairs: 3, IdenticalOutputs: 1, QualityRegressions: 1}
	if manifest.Summary != wantSummary || len(manifest.Pairs) != 3 || len(manifest.Measurements) != 0 || len(manifest.Variants) != 2 {
		t.Fatalf("invalid run results: %+v", manifest)
	}
	for i, v := range manifest.Variants {
		if v.Name != []string{"baseline", "candidate"}[i] || v.KVFormat != []string{"FP32", "FP16"}[i] || v.Model != "test" {
			t.Fatalf("invalid variant: %+v", v)
		}
	}
	if model := manifest.Variants[0].ModelFile; model == nil || model.Name != "weights.gguf" || model.SizeBytes != int64(len(modelData)) || model.SHA256 != digestBytes(modelData) {
		t.Fatalf("invalid baseline model fingerprint: %+v", model)
	}
	if model := manifest.Variants[1].ModelFile; model != nil {
		t.Fatalf("candidate fingerprint inferred from the served model ID: %+v", model)
	}
	first, second, third := manifest.Pairs[0], manifest.Pairs[1], manifest.Pairs[2]
	if first.Order != "baseline_first" || first.Repetition != 0 || !first.IdenticalOutput || first.QualityRegression ||
		first.Candidate.PromptTokens == nil || *first.Candidate.PromptTokens != 23 ||
		first.Candidate.CachedPromptTokens == nil || *first.Candidate.CachedPromptTokens != 0 ||
		first.Candidate.OutputSHA256 != digestBytes([]byte(answer)) || first.Candidate.FinishReason != "length" {
		t.Fatalf("invalid first pair: %+v", first)
	}
	if second.Order != "candidate_first" || second.Repetition != 1 || second.IdenticalOutput || !second.QualityRegression || second.Candidate.Error != "" {
		t.Fatalf("invalid second pair: %+v", second)
	}
	if third.IdenticalOutput || third.QualityRegression || third.Candidate.Error != "http_503" {
		t.Fatalf("invalid HTTP failure: %+v", third)
	}
	dec := json.NewDecoder(&stdout)
	for _, kind := range []string{"environment", "pair", "pair", "pair", "summary"} {
		var actual struct{ Kind string }
		if err := dec.Decode(&actual); err != nil || actual.Kind != kind {
			t.Fatalf("expected %s record, got %+v: %v", kind, actual, err)
		}
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		t.Fatalf("expected end of JSONL, got %v", err)
	}
}
