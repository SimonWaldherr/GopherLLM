package engine

import (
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
