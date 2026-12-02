package rag

import (
	"bytes"
	"context"
	"encoding/gob"
	"errors"
	"math"
	"strings"
	"testing"
)

func TestPrecomputedVectorsShareTextIndex(t *testing.T) {
	calls := 0
	embedder := fakeEmbedder{vec: func(text string) []float32 {
		calls++
		if text == "office memo" {
			return []float32{0, 1}
		}
		return []float32{1, 0}
	}}
	ix := New(Options{Embedder: embedder, EmbedderID: "shared-space"})
	if err := ix.Add(t.Context(), Doc{ID: "memo", Text: "office memo", Kind: "note"}); err != nil {
		t.Fatal(err)
	}
	embedding := []float32{9, 0}
	meta := map[string]string{"scope": "project-a"}
	if err := ix.AddVectors(t.Context(),
		VectorDoc{Doc: Doc{ID: "photo", Title: "Museum", Path: "museum.jpg", Kind: "image", Meta: meta}, Embedding: embedding},
		VectorDoc{Doc: Doc{ID: "video", Text: "a street scene", Kind: "video", Meta: map[string]string{"scope": "project-b"}}, Embedding: []float32{3, 4}},
	); err != nil {
		t.Fatal(err)
	}
	embedding[0], embedding[1] = 0, 1
	meta["scope"] = "other"
	query := Query{TopK: 5, MinVector: 0.1}
	hits, err := ix.SearchVector(t.Context(), []float32{3, 0}, query)
	if err != nil || len(hits) != 2 || calls != 1 || hits[0].DocID != "photo" || hits[0].Vector != 1 || hits[0].Keyword != 0 ||
		hits[0].Text != "" || hits[0].Path != "museum.jpg" || hits[0].Start != 0 || hits[0].End != 0 || hits[1].DocID != "video" {
		t.Fatalf("image query got %+v after %d embedding calls, err=%v", hits, calls, err)
	}
	query.Filter = func(doc Doc) bool { return doc.Meta["scope"] == "project-a" }
	query.MaxDocs = 1
	hits, err = ix.SearchVector(t.Context(), []float32{1, 1}, query)
	if err != nil || len(hits) != 1 || hits[0].DocID != "photo" {
		t.Fatalf("scope filter returned %+v, %v", hits, err)
	}
	hits, err = ix.Search(t.Context(), "museum exterior", Query{TopK: 1})
	if err != nil || len(hits) != 1 || hits[0].DocID != "photo" || hits[0].Vector != 1 || calls != 2 {
		t.Fatalf("text query got %+v after %d embedding calls, err=%v", hits, calls, err)
	}
}

func TestPrecomputedVectorsReplaceAndReloadWithoutEmbedder(t *testing.T) {
	opts := Options{EmbedderID: "camera-v1"}
	ix := New(opts)
	if err := ix.Add(t.Context(), Doc{ID: "cover", Title: "Old xylophone", Text: "xylophone archive"}, Doc{ID: "lexical", Text: "independent memorandum"}); err != nil {
		t.Fatal(err)
	}
	if err := ix.AddVectors(t.Context(),
		VectorDoc{Doc: Doc{ID: "cover", Title: "Cover", Text: "current caption", Kind: "image"}, Embedding: []float32{1, 0}},
		VectorDoc{Doc: Doc{ID: "cover", Title: "Cover", Kind: "image"}, Embedding: []float32{0, 2}},
	); err != nil {
		t.Fatal(err)
	}
	if ix.Len() != 2 || ix.Docs() != 2 {
		t.Fatalf("replacement left %d documents and %d chunks", ix.Docs(), ix.Len())
	}
	for _, query := range []string{"xylophone", "caption"} {
		if hits, err := ix.Search(t.Context(), query, Query{}); err != nil || len(hits) != 0 {
			t.Fatalf("old posting %q: %+v, %v", query, hits, err)
		}
	}
	var buf bytes.Buffer
	if err := ix.Save(&buf); err != nil {
		t.Fatal(err)
	}
	if got, err := Load(bytes.NewReader(buf.Bytes()), Options{EmbedderID: "camera-v2"}); got != nil || err == nil {
		t.Fatalf("unexpected result for incompatible space: %v, %v", got, err)
	}
	loaded, err := Load(&buf, opts)
	if err != nil {
		t.Fatal(err)
	}
	hits, err := loaded.SearchVector(t.Context(), []float32{0, 1}, Query{})
	if err != nil || len(hits) != 1 || hits[0].DocID != "cover" || hits[0].Vector != 1 || hits[0].Text != "" || loaded.HasEmbedder() {
		t.Fatalf("reloaded vector search: %+v, %v", hits, err)
	}
	if hits, err := loaded.Search(t.Context(), "memorandum", Query{}); err != nil || len(hits) != 1 || hits[0].DocID != "lexical" {
		t.Fatalf("reloaded lexical search: %+v, %v", hits, err)
	}
	if loaded.Remove("cover") != 1 {
		t.Fatal("could not remove vector document")
	}
	if hits, err := loaded.SearchVector(t.Context(), []float32{0, 1}, Query{}); err != nil || len(hits) != 0 {
		t.Fatalf("removed document still matched: %+v, %v", hits, err)
	}
}

func TestPrecomputedVectorsValidationIsAtomic(t *testing.T) {
	ix := New(Options{})
	original := VectorDoc{Doc: Doc{ID: "anchor"}, Embedding: []float32{1, 0}}
	if err := ix.AddVectors(t.Context(), original); err != nil {
		t.Fatal(err)
	}
	for _, vector := range [][]float32{nil, {0, 0}, {1}, {float32(math.NaN()), 1}, {0, float32(math.Inf(1))}} {
		replacement := VectorDoc{Doc: Doc{ID: "anchor"}, Embedding: []float32{0, 1}}
		if err := ix.AddVectors(t.Context(), replacement, VectorDoc{Doc: Doc{ID: "invalid"}, Embedding: vector}); err == nil {
			t.Fatalf("insert accepted invalid vector %v", vector)
		}
		if got, err := ix.SearchVector(t.Context(), vector, Query{}); got != nil || err == nil {
			t.Fatalf("query accepted invalid vector %v: %v, %v", vector, got, err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := ix.AddVectors(ctx, original); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled insert returned %v", err)
	}
	if _, err := ix.SearchVector(ctx, original.Embedding, Query{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled query returned %v", err)
	}
	hits, err := ix.SearchVector(t.Context(), original.Embedding, Query{MinVector: 0.9})
	if err != nil || len(hits) != 1 || hits[0].DocID != "anchor" || ix.Len() != 1 {
		t.Fatalf("invalid insert changed the index: %+v, %v", hits, err)
	}
}

func TestLoadRejectsInvalidSnapshotVector(t *testing.T) {
	for _, tt := range []struct {
		name string
		bad  persistedChunk
		want string
	}{
		{"offset", persistedChunk{Index: 1, End: 9, Vector: []float32{1, 0}}, "invalid chunk"},
		{"dimension", persistedChunk{Index: 1, Vector: []float32{1}}, "dimension"},
		{"nonfinite", persistedChunk{Index: 1, Vector: []float32{float32(math.NaN()), 1}}, "finite"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tt.bad.DocID = "photo"
			snap := snapshot{Version: snapshotVersion, Docs: []persistedDoc{{ID: "photo"}},
				Chunks: []persistedChunk{{DocID: "photo", Vector: []float32{1, 0}}, tt.bad}}
			var buf bytes.Buffer
			if err := gob.NewEncoder(&buf).Encode(snap); err != nil {
				t.Fatal(err)
			}
			if got, err := Load(&buf, Options{}); got != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("invalid snapshot returned %v, %v, want %q", got, err, tt.want)
			}
		})
	}
}
