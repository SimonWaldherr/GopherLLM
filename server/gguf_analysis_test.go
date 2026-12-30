package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func TestGGUFAnalysisHandler(t *testing.T) {
	dir := t.TempDir()
	data := buildTinyLlamaGGUF()
	file := filepath.Join(dir, "other.gguf")
	if err := os.WriteFile(file, buildTinyLlamaGGUFWithContext(4096), 0600); err != nil {
		t.Fatal(err)
	}
	runner, err := gopherllm.RunnerFromGGUFBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	features := Features{ModelCatalog: true}
	h := NewHandler(runner, HandlerOptions{ModelDir: dir, Features: features, DeploymentMode: DeploymentManaged, AdminToken: "test"})
	defer h.Close()
	request := func(h http.Handler, method, query string, status int) gopherllm.GGUFReport {
		t.Helper()
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(method, "/models/analysis"+query, nil))
		var report gopherllm.GGUFReport
		if w.Code != status || strings.Contains(w.Body.String(), dir) {
			t.Fatalf("%s: %d %s", query, w.Code, w.Body.String())
		}
		if status == 200 {
			if err := json.Unmarshal(w.Body.Bytes(), &report); err != nil {
				t.Fatal(err)
			}
		}
		return report
	}
	r := request(h, "GET", "?compare=other&tensor=ffn_&context=512&offset=1&limit=1", 200)
	if r.Layout == nil || !r.Layout.Complete || r.Layout.FileBytes != int64(len(data)) || r.Comparison == nil || r.Comparison.MetadataChanged != 1 || r.KV == nil || r.KV.ContextTokens != 512 || r.Matches != 4 || len(r.Tensors) != 1 {
		t.Fatalf("report %+v", r)
	}
	request(h, "POST", "", 405)
	for _, q := range []string{"?limit=0", "?limit=501", "?offset=-1", "?context=4096", "?context=x"} {
		request(h, "GET", q, 400)
	}
	for _, q := range []string{"?model=othe", "?compare=missing", "?model=" + url.QueryEscape(file), "?model=../other"} {
		request(h, "GET", q, 404)
	}
	for _, opts := range []HandlerOptions{{ModelDir: dir}, {ModelDir: dir, Features: features, DeploymentMode: DeploymentBrowser}, {ModelDir: dir, Features: features}} {
		empty := NewHandler(nil, opts)
		request(empty, "GET", "", 404)
		if opts.Features.ModelCatalog && opts.DeploymentMode != DeploymentBrowser {
			r = request(empty, "GET", "?model=other", 200)
			if r.Summary.ContextLength != 4096 {
				t.Fatalf("catalog context %d", r.Summary.ContextLength)
			}
			request(empty, "GET", "", 404) // analyzing a file must never load it
		} else {
			request(empty, "GET", "?model=other", 404)
		}
		empty.Close()
	}
}
