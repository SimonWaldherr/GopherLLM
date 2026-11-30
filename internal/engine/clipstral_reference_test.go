package engine

import (
	"encoding/json"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

type clipstralReference struct {
	Texts []struct {
		Text      string
		IDs       []uint32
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

func openClipstralReference(t testing.TB) (*ClipstralModel, clipstralReference, string) {
	dir := os.Getenv("GOPHERLLM_CLIPSTRAL_MODEL")
	fixture := os.Getenv("GOPHERLLM_CLIPSTRAL_REFERENCE")
	if dir == "" || fixture == "" {
		t.Skip("set GOPHERLLM_CLIPSTRAL_MODEL and GOPHERLLM_CLIPSTRAL_REFERENCE")
	}
	var ref clipstralReference
	raw, err := os.ReadFile(filepath.Join(fixture, "reference.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	if len(ref.Texts) < 2 || len(ref.Images) == 0 || len(ref.Videos) == 0 {
		t.Fatal("missing reference data")
	}
	ctx := t.Context()
	start := time.Now()
	opt := ClipstralOptions{INT8Activations: os.Getenv("GOPHERLLM_CLIPSTRAL_INT8") == "1", Metal: os.Getenv("GOPHERLLM_CLIPSTRAL_METAL") == "1"}
	model, err := OpenClipstral(ctx, dir, opt)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = model.Close() })
	t.Logf("open %s (mmap %d bytes)", time.Since(start), model.mapped.Len())

	return model, ref, fixture
}

func openClipstralImage(t testing.TB, fixture, name string) image.Image {
	t.Helper()
	f, err := os.Open(filepath.Join(fixture, name))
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

func TestClipstralReference(t *testing.T) {
	model, ref, fixture := openClipstralReference(t)
	ctx := t.Context()

	minCosine, maxAbs := float32(0.99999), float32(0.001)
	if model.textProjection.Type == GGMLTypeQ8_0 {
		minCosine, maxAbs = 0.99, 0.03
	}
	check := func(name string, started time.Time, got, want []float32, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 1024 || len(got) != len(want) {
			t.Fatalf("%s: wrong embedding size %d, reference %d", name, len(got), len(want))
		}
		cosine := DotF32(got, want) / float32(math.Sqrt(float64(DotF32(got, got)*DotF32(want, want))))
		maxDiff := float32(0)
		for i, v := range got {
			maxDiff = max(maxDiff, float32(math.Abs(float64(v-want[i]))))
		}
		t.Logf("%s: %s cosine %.8f max abs %.7g", name, time.Since(started), cosine, maxDiff)
		if !finite32(cosine) || cosine < minCosine || maxDiff > maxAbs {
			t.Errorf("%s: embedding does not match the upstream reference", name)
		}
	}

	texts := make([][]float32, 0, len(ref.Texts))
	for _, sample := range ref.Texts {
		ids, err := model.tokenizer.Encode(sample.Text)
		if err != nil || !slices.Equal(ids, sample.IDs) {
			t.Fatalf("tokenize %q: %v, want %v (%v)", sample.Text, ids, sample.IDs, err)
		}
		start := time.Now()
		got, err := model.EmbedText(ctx, sample.Text)
		check(sample.Text, start, got, sample.Embedding, err)
		texts = append(texts, got)
	}
	// Repeat the mixed-length fixture across the chunk boundary. Literal
	// EOS pools the same prefix while the count includes all tokens.
	refCount := len(ref.Texts) * 4
	queries := make([]string, refCount, refCount+3)
	for i := range queries {
		queries[i] = ref.Texts[i%len(ref.Texts)].Text
	}
	queries = append(queries, "windmill</s> unused tail", strings.Repeat("windmill ", 130), "a cathedral at night")
	batch, err := model.EmbedBatch(ctx, queries)
	if err != nil || len(batch) != len(queries) {
		t.Fatalf("packed batch of %d texts: got %d: %v", len(queries), len(batch), err)
	}
	for i, r := range batch {
		fi := i % len(ref.Texts)
		expected, count := texts[fi], len(ref.Texts[fi].IDs)
		if i >= refCount {
			expected, err = model.EmbedText(ctx, queries[i])
			if err != nil {
				t.Fatal(err)
			}
			ids, err := model.tokenizer.Encode(queries[i])
			if err != nil {
				t.Fatal(err)
			}
			count = len(ids)
		}
		if r.TokenCount != count || len(r.Embedding) != len(expected) {
			t.Fatalf("packed text %d: %d tokens and %d embedding values, want %d and %d", i, r.TokenCount, len(r.Embedding), count, len(expected))
		}
		for j, value := range r.Embedding {
			if !finite32(value) || abs32(value-expected[j]) > 1e-4 {
				t.Fatalf("packed text %d channel %d: got %.8f, want %.8f", i, j, value, expected[j])
			}
		}
	}
	checkRetrieval := func(name string, got, want []float32) {
		t.Helper()
		rank := func(embedding []float32, reference bool) int {
			best, score := -1, float32(-2)
			for i, text := range texts {
				if reference {
					text = ref.Texts[i].Embedding
				}
				if v := DotF32(embedding, text); v > score {
					best, score = i, v
				}
			}
			return best
		}
		actual, expected := rank(got, false), rank(want, true)
		if actual != expected {
			t.Errorf("%s: best text index %d, want %d", name, actual, expected)
		} else {
			t.Logf("%s retrieval: %q", name, ref.Texts[actual].Text)
		}
	}
	for _, sample := range ref.Images {
		img := openClipstralImage(t, fixture, sample.File)
		start := time.Now()
		got, err := model.EmbedImage(ctx, img, sample.Size)
		check(sample.File, start, got, sample.Embedding, err)
		checkRetrieval(sample.File, got, sample.Embedding)
	}
	for _, sample := range ref.Videos {
		frames := make([]image.Image, len(sample.Files))
		for i, file := range sample.Files {
			frames[i] = openClipstralImage(t, fixture, file)
		}
		start := time.Now()
		got, err := model.EmbedVideoFrames(ctx, frames, sample.Size)
		check("video", start, got, sample.Embedding, err)
		checkRetrieval("video", got, sample.Embedding)
	}
}

// BenchmarkClipstralCheckpoint keeps model handles and scratch live between
// samples. Decode media before timing, then warm each request shape.
func BenchmarkClipstralCheckpoint(b *testing.B) {
	model, ref, fixture := openClipstralReference(b)
	ctx := b.Context()
	measure := func(name string, count int, run func() error) {
		b.Run(name, func(b *testing.B) {
			if err := run(); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				if err := run(); err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
			b.ReportMetric(float64(b.N*count)/b.Elapsed().Seconds(), "embeddings/s")
		})
	}
	measure("text", 1, func() error {
		_, err := model.EmbedText(ctx, ref.Texts[0].Text)
		return err
	})
	queries := make([]string, len(ref.Texts))
	for i, q := range ref.Texts {
		queries[i] = q.Text
	}
	measure("text-batch", len(queries), func() error {
		_, err := model.EmbedBatch(ctx, queries)
		return err
	})
	still := ref.Images[0]
	img := openClipstralImage(b, fixture, still.File)
	measure("image", 1, func() error {
		_, err := model.EmbedImage(ctx, img, still.Size)
		return err
	})
	clip := ref.Videos[0]
	frames := make([]image.Image, len(clip.Files))
	for i, file := range clip.Files {
		frames[i] = openClipstralImage(b, fixture, file)
	}
	measure("video", 1, func() error {
		_, err := model.EmbedVideoFrames(ctx, frames, clip.Size)
		return err
	})
}
