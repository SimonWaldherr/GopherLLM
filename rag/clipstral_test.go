package rag

import (
	"os"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func TestClipstralTextRetrieval(t *testing.T) {
	path := os.Getenv("GOPHERLLM_CLIPSTRAL_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_CLIPSTRAL_MODEL")
	}
	ctx := t.Context()
	model, err := gopherllm.OpenClipstral(ctx, path)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	index := New(Options{Embedder: model, EmbedderID: "clipstral-reference"})
	if err := index.Add(ctx,
		Doc{ID: "windmill", Text: "An iconic Dutch windmill in green countryside."},
		Doc{ID: "cathedral", Text: "A gothic cathedral with ornate stone towers."},
	); err != nil {
		t.Fatal(err)
	}
	hits, err := index.Search(ctx, "medieval church", Query{TopK: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 1 || hits[0].DocID != "cathedral" || hits[0].Vector <= 0 {
		t.Fatalf("got %+v, want the cathedral from vector search", hits)
	}
}
