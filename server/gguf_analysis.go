package server

import (
	"net/http"
	"path/filepath"
	"strconv"
	"strings"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

// Resolve only exact IDs from the server's own catalog, including GGUF
// architectures that this build cannot run. Never treat a query as a path.
func analysisFile(entries []gopherllm.ModelEntry, id string) (*gopherllm.GGUFFile, int64, bool) {
	var path string
	for _, entry := range entries {
		if entry.ID == id && strings.EqualFold(filepath.Ext(entry.Path), ".gguf") {
			if path != "" {
				return nil, 0, false
			}
			path = entry.Path
		}
	}
	if path == "" {
		return nil, 0, false
	}
	header, size, err := gopherllm.ReadGGUFHeader(path)
	return header, size, err == nil
}

func ggufAnalysisHandler(state *runnerState, modelDir string) http.HandlerFunc {
	return func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			w.Header().Set("Allow", "GET")
			writeAPIError(w, 405, "method_not_allowed", "", "use GET")
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		q := req.URL.Query()
		model, compare := q.Get("model"), q.Get("compare")
		opts := gopherllm.GGUFReportOptions{TensorFilter: q.Get("tensor")}
		for _, field := range []struct {
			key string
			dst *int
			min int
		}{{"limit", &opts.Limit, 1}, {"offset", &opts.Offset, 0}, {"context", &opts.ContextTokens, 1}} {
			if q.Has(field.key) {
				v, err := strconv.Atoi(q.Get(field.key))
				if err != nil || v < field.min || field.key == "limit" && v > 500 {
					writeAPIError(w, 400, "invalid_parameter", field.key, "invalid "+field.key)
					return
				}
				*field.dst = v
			}
		}

		var entries []gopherllm.ModelEntry
		if model != "" || compare != "" {
			var err error
			entries, err = discoverCatalog(modelDir)
			if err != nil {
				writeAPIError(w, 500, "catalog_unavailable", "", "could not read model catalog")
				return
			}
		}
		if compare != "" {
			other, _, ok := analysisFile(entries, compare)
			if !ok {
				writeAPIError(w, 404, "model_not_found", "compare", "comparison GGUF not found")
				return
			}
			opts.Compare = other
		}
		var report *gopherllm.GGUFReport
		var buildErr error
		if model != "" {
			if g, size, ok := analysisFile(entries, model); ok {
				tok, _ := gopherllm.TokenizerFromMetadata(g.Metadata)
				report, buildErr = gopherllm.BuildGGUFReport(g, tok, size, opts)
			}
		} else {
			// The read lock covers the active runner only. Neither catalog
			// discovery nor a slow response blocks a model swap.
			err := state.withRunnerContext(req.Context(), func(r *gopherllm.Runner) {
				if r != nil && r.GGUF() != nil && r.GGUF().Version != 0 {
					report, buildErr = gopherllm.BuildGGUFReport(r.GGUF(), r.Tokenizer(), r.GGUFSize(), opts)
				}
			})
			if err != nil {
				inferenceAPIError(w, err)
				return
			}
		}
		if err := req.Context().Err(); err != nil {
			inferenceAPIError(w, err)
			return
		}
		if buildErr != nil {
			writeAPIError(w, 400, "invalid_parameter", "context", buildErr.Error())
			return
		}
		if report == nil {
			writeAPIError(w, 404, "model_not_found", "model", "no matching GGUF, choose a local model")
			return
		}
		writeJSON(w, report)
	}
}
