package rag

import (
	"encoding/json"
	"fmt"
	"image"
	_ "image/png"
	"os"
	"path/filepath"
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

func TestClipstralCrossModalRetrieval(t *testing.T) {
	path, fixture := os.Getenv("GOPHERLLM_CLIPSTRAL_MODEL"), os.Getenv("GOPHERLLM_CLIPSTRAL_REFERENCE")
	if path == "" || fixture == "" {
		t.Skip("set GOPHERLLM_CLIPSTRAL_MODEL and GOPHERLLM_CLIPSTRAL_REFERENCE")
	}
	var ref struct {
		Texts []struct {
			Text      string
			Embedding []float32
		}
		Images []struct {
			File      string
			Size      int
			Embedding []float32
		}
		Videos []struct {
			Files     []string
			Size      int
			Embedding []float32
		}
	}
	raw, err := os.ReadFile(filepath.Join(fixture, "reference.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	if len(ref.Texts) < 3 || len(ref.Images) < 2 || len(ref.Videos) == 0 {
		t.Fatal("expected the official text, image and video fixture")
	}
	ctx := t.Context()
	model, err := gopherllm.OpenClipstral(ctx, path, gopherllm.ClipstralOptions{
		Metal: os.Getenv("GOPHERLLM_CLIPSTRAL_METAL") == "1", INT8Activations: os.Getenv("GOPHERLLM_CLIPSTRAL_INT8") == "1",
	})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	load := func(file string) image.Image {
		t.Helper()
		f, err := os.Open(filepath.Join(fixture, file))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		img, _, err := image.Decode(f)
		if err != nil {
			t.Fatal(err)
		}
		return img
	}
	images := make([]image.Image, len(ref.Images))
	for i, sample := range ref.Images {
		images[i] = load(sample.File)
		if sample.Size != ref.Images[0].Size {
			t.Fatal("image fixture must use a common requested resolution")
		}
	}
	imageVectors, err := model.EmbedImages(ctx, images, ref.Images[0].Size)
	if err != nil {
		t.Fatal(err)
	}
	var media, expectedMedia []VectorDoc
	for i, sample := range ref.Images {
		doc := Doc{ID: sample.File, Kind: "image"}
		media = append(media, VectorDoc{Doc: doc, Embedding: imageVectors[i]})
		expectedMedia = append(expectedMedia, VectorDoc{Doc: doc, Embedding: sample.Embedding})
	}
	for i, sample := range ref.Videos {
		frames := make([]image.Image, len(sample.Files))
		for j, file := range sample.Files {
			frames[j] = load(file)
		}
		vector, err := model.EmbedVideoFrames(ctx, frames, sample.Size)
		if err != nil {
			t.Fatal(err)
		}
		doc := Doc{ID: fmt.Sprintf("video-%d", i), Kind: "video"}
		media = append(media, VectorDoc{Doc: doc, Embedding: vector})
		expectedMedia = append(expectedMedia, VectorDoc{Doc: doc, Embedding: sample.Embedding})
	}
	index := New(Options{Embedder: model, EmbedderID: "clipstral-reference", Ranking: Ranking{VectorWeight: 1}})
	if err := index.AddVectors(ctx, media...); err != nil {
		t.Fatal(err)
	}
	var captions []Doc
	var expectedCaptions []VectorDoc
	for i, sample := range ref.Texts[:3] {
		doc := Doc{ID: fmt.Sprintf("caption-%d", i), Kind: "caption", Text: sample.Text}
		captions = append(captions, doc)
		expectedCaptions = append(expectedCaptions, VectorDoc{Doc: doc, Embedding: sample.Embedding})
	}
	if err := index.Add(ctx, captions...); err != nil {
		t.Fatal(err)
	}
	check := func(label string, hits []Hit, err error, reference []float32, corpus []VectorDoc) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		want, best := "", float32(-2)
		for _, candidate := range corpus {
			if len(reference) != 1024 || len(candidate.Embedding) != 1024 {
				t.Fatal("expected 1024-dimensional upstream vectors")
			}
			if score := dot(reference, candidate.Embedding); score > best {
				want, best = candidate.Doc.ID, score
			}
		}
		if len(hits) != 1 || hits[0].DocID != want {
			t.Fatalf("%s: got %+v, want %s", label, hits, want)
		}
		t.Logf("%s -> %s", label, want)
	}
	for i, doc := range captions {
		hits, err := index.Search(ctx, doc.Text, Query{TopK: 1, Filter: func(d Doc) bool { return d.Kind != "caption" }})
		check(doc.Text, hits, err, ref.Texts[i].Embedding, expectedMedia)
	}
	for i, doc := range media {
		hits, err := index.SearchVector(ctx, doc.Embedding, Query{TopK: 1, Filter: func(d Doc) bool { return d.Kind == "caption" }})
		check(doc.Doc.ID, hits, err, expectedMedia[i].Embedding, expectedCaptions)
	}
}
