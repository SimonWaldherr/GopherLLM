package engine

import (
	"context"
	"errors"
	"image"
	"image/color"
	"slices"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

func TestClipstralConcreteRGBParity(t *testing.T) {
	bounds := image.Rect(2, 4, 33, 39)
	for _, img := range []image.Image{
		image.NewRGBA(bounds), image.NewNRGBA(bounds), image.NewGray(bounds),
		image.NewYCbCr(bounds, image.YCbCrSubsampleRatio420),
	} {
		if mutable, ok := img.(interface{ Set(int, int, color.Color) }); ok {
			for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
				for x := bounds.Min.X; x < bounds.Max.X; x++ {
					mutable.Set(x, y, color.NRGBA{uint8(7 * x), uint8(13 * y), uint8(x * y), uint8(x * (y - bounds.Min.Y))})
				}
			}
		} else {
			yuv := img.(*image.YCbCr)
			for i := range yuv.Y {
				yuv.Y[i] = uint8(29 * i)
			}
			for i := range yuv.Cb {
				yuv.Cb[i], yuv.Cr[i] = uint8(43*i), uint8(17*i)
			}
		}
		read := clipstralRGBReader(img)
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				want := color.NRGBAModel.Convert(img.At(x, y)).(color.NRGBA)
				r, g, b := read(x, y)
				if r != want.R || g != want.G || b != want.B {
					t.Fatalf("%T at (%d,%d) = (%d,%d,%d), want %v", img, x, y, r, g, b, want)
				}
			}
		}
	}
}

func TestClipstralVideoResizeReusesOneFrame(t *testing.T) {
	first := image.NewNRGBA(image.Rect(3, 5, 37, 39))
	second := image.NewNRGBA(image.Rect(1, 2, 35, 36))
	third := image.NewNRGBA(image.Rect(2, 3, 19, 20))
	for _, img := range []*image.NRGBA{first, second, third} {
		for i := range img.Pix {
			img.Pix[i] = uint8(13*i + 7*img.Rect.Min.X)
		}
	}
	var reused clipstralRGBResizer
	var buffer *float32
	for _, img := range []*image.NRGBA{first, second, third, first} {
		var fresh clipstralRGBResizer
		want, err := fresh.resize(t.Context(), img, 28, 28)
		if err != nil {
			t.Fatal(err)
		}
		got, err := reused.resize(t.Context(), img, 28, 28)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("reused resize changed the normalized values for %v", img.Bounds())
		}
		if buffer == nil {
			buffer = &got[0]
		} else if buffer != &got[0] {
			t.Fatal("resizer did not reuse the normalized frame buffer")
		}
	}
}

type clipstralCallbackImage struct {
	image.Image
	onPixel func()
}

func (i clipstralCallbackImage) At(x, y int) color.Color {
	i.onPixel()
	return i.Image.At(x, y)
}

func TestClipstralVideoFrameCanCloseModel(t *testing.T) {
	m := &ClipstralModel{mapped: &mmapfile.File{}}
	m.vision.patch, m.vision.merge = 1, 1
	m.vision.tower.config = clipstralTowerConfig{dim: 4, headDim: 4, theta: 10000}
	m.temporal.blocks = []clipstralTemporalBlock{{}}
	m.scratch.New = func() any { return &clipstralScratch{} }

	frame := clipstralCallbackImage{Image: image.NewNRGBA(image.Rect(0, 0, 1, 1)), onPixel: func() {
		if !m.mu.TryLock() {
			t.Fatal("model lock is held while reading caller image")
		}
		m.mu.Unlock()
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
	}}
	if _, err := m.EmbedVideoFrames(t.Context(), []image.Image{frame}, 1); err == nil || err.Error() != "clipstral: model is closed" {
		t.Fatalf("EmbedVideoFrames returned %v after the image closed the model", err)
	}
}

func clipstralImageBatchFixture(t *testing.T) *ClipstralModel {
	t.Helper()
	const dim = 4
	conv := Weight{Rows: dim, Cols: 3, F32: []float32{
		1, 0, 0,
		0, 1, 0,
		0, 0, 1,
		0.3, -0.5, 0.8,
	}}
	merger := Weight{Rows: dim, Cols: 4 * dim, F32: make([]float32, 4*dim*dim)}
	projection := Weight{Rows: dim, Cols: dim, F32: make([]float32, dim*dim)}
	for i := range dim {
		projection.F32[i*dim+i] = 1
		for position := range 4 {
			merger.F32[i*merger.Cols+4*i+position] = 0.125 * float32(position+1)
		}
	}
	norm := []float32{1, 0.75, 1.25, 0.5}
	m := &ClipstralModel{mapped: &mmapfile.File{}}
	m.vision = clipstralVision{
		patch: 1, merge: 2, conv: conv, merger: merger, projection: projection,
		mergeNorm: norm, poolNorm: norm,
		tower: clipstralTower{config: clipstralTowerConfig{dim: dim, heads: 1, headDim: dim, theta: 10000, eps: 1e-5}},
	}
	m.scratch.New = func() any { return &clipstralScratch{} }
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func TestClipstralEmbedImageReusesResizeScratch(t *testing.T) {
	m := clipstralImageBatchFixture(t)
	// Make the lease deterministic even if sync.Pool discards its idle entry.
	var scratch clipstralScratch
	m.scratch.New = func() any { return &scratch }
	var backing *float32
	for i, size := range []image.Point{{12, 12}, {9, 6}, {4, 4}, {12, 12}} {
		img := image.NewNRGBA(image.Rect(3, 5, size.X+3, size.Y+5))
		for p := range img.Pix {
			img.Pix[p] = uint8(13*p + 19*i)
		}
		const resolution = 8
		width, height, err := m.clipstralImageSize(img, resolution)
		if err != nil {
			t.Fatal(err)
		}
		var fresh clipstralRGBResizer
		pixels, err := fresh.resize(t.Context(), img, width, height)
		if err != nil {
			t.Fatal(err)
		}
		want, err := m.EmbedImagePixels(t.Context(), pixels, width, height)
		if err != nil {
			t.Fatal(err)
		}
		got, err := m.EmbedImage(t.Context(), img, resolution)
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("image %d: embedding=%v, want %v (%v)", i, got, want, err)
		}
		if len(scratch.resizer.pixels) != len(pixels) {
			t.Fatalf("image %d: normalized frame did not use the leased scratch", i)
		}
		if backing == nil {
			backing = &scratch.resizer.pixels[0]
		} else if backing != &scratch.resizer.pixels[0] {
			t.Fatalf("image %d: normalized frame did not reuse the previous allocation", i)
		}
	}
}

func TestClipstralEmbedImageCanCloseModel(t *testing.T) {
	m := clipstralImageBatchFixture(t)
	img := clipstralCallbackImage{Image: image.NewNRGBA(image.Rect(0, 0, 2, 2)), onPixel: func() {
		if !m.mu.TryLock() {
			t.Fatal("model lock is held while reading caller image")
		}
		m.mu.Unlock()
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
	}}
	if got, err := m.EmbedImage(t.Context(), img, 2); got != nil || err == nil || err.Error() != "clipstral: model is closed" {
		t.Fatalf("single image closed by its callback returned %v, %v", got, err)
	}
}

func TestClipstralEmbedImagesPreservesOrder(t *testing.T) {
	m := clipstralImageBatchFixture(t)
	var images []image.Image
	for i, size := range []image.Point{{8, 8}, {4, 8}, {7, 7}, {10, 4}, {5, 10}, {12, 12}} {
		img := image.NewNRGBA(image.Rect(3, 5, size.X+3, size.Y+5))
		for p := 0; p < len(img.Pix); p += 4 {
			img.Pix[p+0] = uint8(i*71 + p)
			img.Pix[p+1] = uint8(i*37 + p*3)
			img.Pix[p+2] = uint8(i*99 + p*5)
			img.Pix[p+3] = 255
		}
		images = append(images, img)
	}
	got, err := m.EmbedImages(t.Context(), images, 8)
	if err != nil || len(got) != len(images) {
		t.Fatalf("EmbedImages returned %d results: %v", len(got), err)
	}
	for i, img := range images {
		want, err := m.EmbedImage(t.Context(), img, 8)
		if err != nil || !slices.Equal(got[i], want) {
			t.Fatalf("image %d: batch=%v single=%v err=%v", i, got[i], want, err)
		}
	}
	if slices.Equal(got[0], got[2]) {
		t.Fatal("same-grid fixture must contain distinguishable images")
	}
	empty, err := m.EmbedImages(t.Context(), nil, 8)
	if len(empty) != 0 || err != nil {
		t.Fatalf("empty image batch returned %v, %v", empty, err)
	}
	if got, err := m.EmbedImages(t.Context(), []image.Image{images[0], nil}, 8); got != nil || err == nil {
		t.Fatalf("invalid image batch returned %v, %v", got, err)
	}
}

func TestClipstralEmbedImagesCancellationAndClose(t *testing.T) {
	m := clipstralImageBatchFixture(t)
	img := image.NewNRGBA(image.Rect(0, 0, 2, 2))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	canceling := clipstralCallbackImage{Image: img, onPixel: cancel}
	if got, err := m.EmbedImages(ctx, []image.Image{img, canceling, img}, 2); got != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled batch returned %v, %v", got, err)
	}

	closing := clipstralCallbackImage{Image: img, onPixel: func() {
		if !m.mu.TryLock() {
			t.Fatal("model lock is held while reading caller image")
		}
		m.mu.Unlock()
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
	}}
	if got, err := m.EmbedImages(t.Context(), []image.Image{img, closing}, 2); got != nil || err == nil || err.Error() != "clipstral: model is closed" {
		t.Fatalf("batch closed by image callback returned %v, %v", got, err)
	}
}
