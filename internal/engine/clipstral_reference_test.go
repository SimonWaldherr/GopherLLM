package engine

import (
	"encoding/json"
	"fmt"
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
	Videos []clipstralVideoReference
}

type clipstralVideoReference struct {
	Files         []string
	Size          int
	Width, Height int
	Embedding     []float32
}

func openClipstralReference(t testing.TB) (*ClipstralModel, clipstralReference, string) {
	dir := os.Getenv("GOPHERLLM_CLIPSTRAL_MODEL")
	fixture := os.Getenv("GOPHERLLM_CLIPSTRAL_REFERENCE")
	if dir == "" || fixture == "" {
		t.Skip("set GOPHERLLM_CLIPSTRAL_MODEL and GOPHERLLM_CLIPSTRAL_REFERENCE")
	}
	ref := readClipstralReference(t, fixture)
	if len(ref.Texts) < 2 || len(ref.Images) == 0 || len(ref.Videos) == 0 {
		t.Fatal("missing reference data")
	}
	return openClipstralReferenceModel(t, dir), ref, fixture
}

func readClipstralReference(t testing.TB, fixture string) clipstralReference {
	t.Helper()
	var ref clipstralReference
	raw, err := os.ReadFile(filepath.Join(fixture, "reference.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	return ref
}

func openClipstralReferenceModel(t testing.TB, dir string) *ClipstralModel {
	t.Helper()
	start := time.Now()
	opt := ClipstralOptions{INT8Activations: os.Getenv("GOPHERLLM_CLIPSTRAL_INT8") == "1", Metal: os.Getenv("GOPHERLLM_CLIPSTRAL_METAL") == "1"}
	model, err := OpenClipstral(t.Context(), dir, opt)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = model.Close() })
	t.Logf("open %s (mmap %d bytes)", time.Since(start), model.mapped.Len())
	return model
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

func checkClipstralReferenceEmbedding(t *testing.T, model *ClipstralModel, name string, started time.Time, got, want []float32, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1024 || len(got) != len(want) {
		t.Fatalf("%s: wrong embedding size %d, reference %d", name, len(got), len(want))
	}
	minCosine, maxAbs := float32(0.99999), float32(0.001)
	if model.textProjection.Type == GGMLTypeQ8_0 {
		minCosine, maxAbs = 0.99, 0.03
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

func TestClipstralReference(t *testing.T) {
	model, ref, fixture := openClipstralReference(t)
	ctx := t.Context()

	texts := make([][]float32, 0, len(ref.Texts))
	for _, sample := range ref.Texts {
		ids, err := model.tokenizer.Encode(sample.Text)
		if err != nil || !slices.Equal(ids, sample.IDs) {
			t.Fatalf("tokenize %q: %v, want %v (%v)", sample.Text, ids, sample.IDs, err)
		}
		start := time.Now()
		got, err := model.EmbedText(ctx, sample.Text)
		checkClipstralReferenceEmbedding(t, model, sample.Text, start, got, sample.Embedding, err)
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
		checkClipstralReferenceEmbedding(t, model, sample.File, start, got, sample.Embedding, err)
		checkRetrieval(sample.File, got, sample.Embedding)
	}
	for _, sample := range ref.Videos {
		frames := make([]image.Image, len(sample.Files))
		for i, file := range sample.Files {
			frames[i] = openClipstralImage(t, fixture, file)
		}
		start := time.Now()
		got, err := model.EmbedVideoFrames(ctx, frames, sample.Size)
		checkClipstralReferenceEmbedding(t, model, "video", start, got, sample.Embedding, err)
		checkRetrieval("video", got, sample.Embedding)
	}
}

func openClipstralLargeVideoReference(t testing.TB) (*ClipstralModel, []clipstralVideoReference, string) {
	t.Helper()
	dir := os.Getenv("GOPHERLLM_CLIPSTRAL_MODEL")
	fixture := os.Getenv("GOPHERLLM_CLIPSTRAL_LARGE_VIDEO_REFERENCE")
	if dir == "" || fixture == "" {
		t.Skip("set GOPHERLLM_CLIPSTRAL_MODEL and GOPHERLLM_CLIPSTRAL_LARGE_VIDEO_REFERENCE")
	}
	ref := readClipstralReference(t, fixture)
	if len(ref.Videos) == 0 {
		t.Fatal("missing large video reference data")
	}
	return openClipstralReferenceModel(t, dir), ref.Videos, fixture
}

func openClipstralLargeVideoFrames(t testing.TB, model *ClipstralModel, fixture string, sample clipstralVideoReference) ([]image.Image, int) {
	t.Helper()
	unit := model.vision.patch * model.vision.merge
	if len(sample.Files) != 16 || sample.Width != sample.Height || (sample.Width != 672 && sample.Width != 1036) || sample.Width%unit != 0 {
		t.Fatalf("want sixteen square 672- or 1036-pixel frames, got %d × %dx%d", len(sample.Files), sample.Width, sample.Height)
	}
	frames := make([]image.Image, len(sample.Files))
	for i, file := range sample.Files {
		frames[i] = openClipstralImage(t, fixture, file)
		width, height, err := model.clipstralImageSize(frames[i], sample.Size)
		if err != nil || width != sample.Width || height != sample.Height {
			t.Fatalf("frame %d: resized to %dx%d, want %dx%d (%v)", i, width, height, sample.Width, sample.Height, err)
		}
	}
	rows := len(frames) * (sample.Width / unit) * (sample.Height / unit)
	if rows <= 8192 {
		t.Fatalf("fixture has %d temporal tokens, want more than the previous 8192-token limit", rows)
	}
	return frames, rows
}

// TestClipstralLargeVideoReference is separate from the normal parity fixtures
// because full attention over a 16-frame 1036-pixel clip is expensive on CPU.
func TestClipstralLargeVideoReference(t *testing.T) {
	model, videos, fixture := openClipstralLargeVideoReference(t)
	for _, sample := range videos {
		frames, rows := openClipstralLargeVideoFrames(t, model, fixture, sample)
		if os.Getenv("GOPHERLLM_CLIPSTRAL_METAL") == "1" {
			patchRows := (sample.Width / model.vision.patch) * (sample.Height / model.vision.patch)
			if model.vision.tower.metal.maxVisionRows() < patchRows {
				t.Fatalf("Metal vision graph cannot run the %d-patch frame", patchRows)
			}
			if model.temporal.metal.maxRows(model.temporal.config, true) < rows {
				t.Fatalf("Metal temporal graph cannot run the %d-token fixture", rows)
			}
		}
		t.Logf("video: %d frames, %dx%d, %d temporal tokens", len(frames), sample.Width, sample.Height, rows)
		start := time.Now()
		got, err := model.EmbedVideoFrames(t.Context(), frames, sample.Size)
		checkClipstralReferenceEmbedding(t, model, "large video", start, got, sample.Embedding, err)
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
			for b.Loop() {
				if err := run(); err != nil {
					b.Fatal(err)
				}
			}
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
	longTexts := []string{
		strings.Repeat("An iconic windmill turns slowly. ", 6),
		strings.Repeat("A Gothic cathedral stands above the square. ", 6),
		strings.Repeat("A statue watches over the sunny square. ", 7),
	}
	measure("text-batch-long", len(longTexts), func() error {
		_, err := model.EmbedBatch(ctx, longTexts)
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
	stills := frames[:min(len(frames), 8)]
	measure("images-independent", len(stills), func() error {
		for _, img := range stills {
			if _, err := model.EmbedImage(ctx, img, clip.Size); err != nil {
				return err
			}
		}
		return nil
	})
	measure("images-batch", len(stills), func() error {
		_, err := model.EmbedImages(ctx, stills, clip.Size)
		return err
	})
	measure("video", 1, func() error {
		_, err := model.EmbedVideoFrames(ctx, frames, clip.Size)
		return err
	})
}

// Select individual high-resolution workloads with an anchored sub-benchmark
// name. Model opening, image decoding and one warm request are untimed.
func BenchmarkClipstralLargeCheckpoint(b *testing.B) {
	model, videos, fixture := openClipstralLargeVideoReference(b)
	measure := func(b *testing.B, unit string, run func() ([]float32, error)) {
		b.Helper()
		if _, err := run(); err != nil {
			b.Fatal(err)
		}
		b.ReportAllocs()
		for b.Loop() {
			if _, err := run(); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.N)/b.Elapsed().Seconds(), unit)
	}
	for _, size := range []int{672, 1036} {
		b.Run(fmt.Sprintf("image-%d", size), func(b *testing.B) {
			if len(videos[0].Files) == 0 {
				b.Fatal("missing source frame for the still image")
			}
			img := openClipstralImage(b, fixture, videos[0].Files[0])
			width, height, err := model.clipstralImageSize(img, size)
			if err != nil || width != size || height != size {
				b.Fatalf("still image resized to %dx%d, want %dx%d (%v)", width, height, size, size, err)
			}
			ctx := b.Context()
			measure(b, "images/s", func() ([]float32, error) {
				return model.EmbedImage(ctx, img, size)
			})
		})
	}
	for _, video := range videos {
		name := fmt.Sprintf("video-16x%d", video.Width)
		b.Run(name, func(b *testing.B) {
			frames, _ := openClipstralLargeVideoFrames(b, model, fixture, video)
			ctx := b.Context()
			measure(b, "clips/s", func() ([]float32, error) {
				return model.EmbedVideoFrames(ctx, frames, video.Size)
			})
		})
	}
}
