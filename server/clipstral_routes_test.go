package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func TestClipstralRouteValidatesRequest(t *testing.T) {
	mux := http.NewServeMux()
	registerClipstralRoutes(mux, new(gopherllm.ClipstralModel))
	for _, tc := range []struct {
		method, body string
		status       int
	}{
		{http.MethodGet, "", 405},
		{http.MethodPost, `{}`, 400},
		{http.MethodPost, `{"text":"x","image":"aA=="}`, 400},
		{http.MethodPost, `{"frames":[]}`, 400},
		{http.MethodPost, `{"texts":[]}`, 400},
		{http.MethodPost, `{"text":"x","texts":["x"]}`, 400},
		{http.MethodPost, `{"texts":["x"],"size":224}`, 400},
		{http.MethodPost, `{"image":"aA=="}`, 400},
		{http.MethodPost, `{"text":"x"} {}`, 400},
	} {
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(tc.method, "/v1/multimodal/embeddings", strings.NewReader(tc.body)))
		if rec.Code != tc.status {
			t.Errorf("%s %s: %d want %d (%s)", tc.method, tc.body, rec.Code, tc.status, rec.Body)
		}
	}
}

func TestClipstralRouteWithCheckpoint(t *testing.T) {
	path := os.Getenv("GOPHERLLM_CLIPSTRAL_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_CLIPSTRAL_MODEL")
	}
	model, err := gopherllm.OpenClipstral(t.Context(), path, gopherllm.ClipstralOptions{Metal: os.Getenv("GOPHERLLM_CLIPSTRAL_METAL") == "1"})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	h := NewHandler(nil, HandlerOptions{ClipstralModel: model})
	defer h.Close()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/multimodal/embeddings", strings.NewReader(`{"text":"iconic windmill"}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("%d: %s", rec.Code, rec.Body)
	}
	var reply struct{ Embedding []float32 }
	if err := json.Unmarshal(rec.Body.Bytes(), &reply); err != nil {
		t.Fatal(err)
	}
	if err := validateEmbeddingVector(reply.Embedding, 1024); err != nil {
		t.Fatal(fmt.Errorf("clipstral reply: %w", err))
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/multimodal/embeddings",
		strings.NewReader(`{"texts":["iconic windmill","", "gothic cathedral"]}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("%d: %s", rec.Code, rec.Body)
	}
	var batch struct {
		Data []struct {
			Index     int
			Embedding []float32
		}
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &batch); err != nil {
		t.Fatal(err)
	}
	if len(batch.Data) != 3 {
		t.Fatalf("batch returned %d results", len(batch.Data))
	}
	for i, row := range batch.Data {
		if row.Index != i {
			t.Fatalf("got index %d, want %d", row.Index, i)
		}
		if err := validateEmbeddingVector(row.Embedding, 1024); err != nil {
			t.Fatal(err)
		}
	}
	for i, value := range batch.Data[0].Embedding {
		if diff := value - reply.Embedding[i]; diff < -1e-4 || diff > 1e-4 {
			t.Fatalf("batch changed the first text's vector at %d: %g", i, diff)
		}
	}

}
