package engine

import (
	"image"
	"image/color"
	"testing"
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
