package image

import (
	"bytes"
	"fmt"
	"image"
	"math"
)

// DecodeImageBytes decodes a PNG/JPEG image from raw bytes using the
// standard library's format-sniffing image.Decode. The decoders themselves
// are registered by the blank imports in image_decoders.go, which the
// noimagedecoders build tag removes to keep seven stdlib packages out of a
// text-only consumer's dependency closure; no third-party code or go.mod
// entry is involved either way, every package concerned ships with the Go
// toolchain.
//
// image.Decode is called unconditionally, including in the build where this
// package registered nothing, because the format registry is global: a
// consumer who opted out may have re-registered PNG or some other format
// from its own import, and that has to keep working. The tag only changes
// what happens once a decode has already failed, and then only to say why —
// someone who fed a perfectly valid PNG to a stripped-down build cannot
// otherwise tell a corrupt file from a missing decoder, since the stdlib
// reports both as "image: unknown format".
func DecodeImageBytes(data []byte) (image.Image, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		if !imageDecodersLinked {
			return nil, fmt.Errorf(`decoding image: %w: this binary was built with -tags noimagedecoders, so the standard image/png and image/jpeg decoders are not linked in; rebuild without that tag, or blank-import the formats you need (import _ "image/png") somewhere in your own program to register them`, err)
		}
		return nil, fmt.Errorf("decoding image: %w", err)
	}
	return img, nil
}

// PreprocessedImage holds one image's patch grid, ready for
// PixtralVisionWeights' patch-embedding matvec. Pixels[patchIndex] is a
// flattened [channel][kh][kw] (channel slowest-varying, kw fastest) float32
// vector of length 3*PatchSize*PatchSize, already per-channel normalized —
// this ordering matches the patch_embd weight's column layout established
// in pixtral_vision.go (GGUF stores a stride==kernel conv2d weight in the
// same byte order as an ordinary linear layer over a flattened patch).
type PreprocessedImage struct {
	Pixels     [][]float32
	Rows, Cols int // patch grid shape (Rows*Cols == len(Pixels))
}

// PreprocessImagePixtral resizes img so its longest edge is at most maxEdge
// (preserving aspect ratio, never forcing a square), rounds each resulting
// dimension up to the next multiple of roundTo (typically patchSize, or
// patchSize*spatialMergeSize when the vision tower merges adjacent patches
// after encoding, so the raw patch grid divides evenly by the merge size
// too) so the patch grid divides evenly, then extracts and normalizes
// non-overlapping patchSize x patchSize patches in row-major (row, then
// column) order.
func PreprocessImagePixtral(img image.Image, patchSize, roundTo, maxEdge int, mean, std [3]float32) (*PreprocessedImage, error) {
	if patchSize <= 0 {
		return nil, fmt.Errorf("preprocessing image: patch size must be positive, got %d", patchSize)
	}
	if roundTo <= 0 {
		roundTo = patchSize
	}
	b := img.Bounds()
	srcW, srcH := b.Dx(), b.Dy()
	if srcW <= 0 || srcH <= 0 {
		return nil, fmt.Errorf("preprocessing image: empty image (%dx%d)", srcW, srcH)
	}

	dstW, dstH := srcW, srcH
	if longest := max(dstW, dstH); maxEdge > 0 && longest > maxEdge {
		scale := float64(maxEdge) / float64(longest)
		dstW = max(1, int(float64(dstW)*scale))
		dstH = max(1, int(float64(dstH)*scale))
	}
	dstW = roundUpToMultiple(dstW, roundTo)
	dstH = roundUpToMultiple(dstH, roundTo)

	return resizePixtralPatches(img, dstW, dstH, patchSize, mean, std), nil
}

// PreprocessImagePixtralDynamic implements the dynamic Pixtral sizing rule
// used by Ministral/Mistral3: dimensions are rounded to the nearest post-merge
// patch multiple, then constrained by a minimum/maximum number of image tokens
// (one token corresponds to align*align pixels). This intentionally differs
// from a simple "round up" rule: a 384x201 webcam frame becomes 392x196, not
// 392x224, preserving the visual-token grid used during training.
func PreprocessImagePixtralDynamic(img image.Image, patchSize, mergeSize, minTokens, maxTokens int, mean, std [3]float32) (*PreprocessedImage, error) {
	if patchSize <= 0 {
		return nil, fmt.Errorf("preprocessing image: patch size must be positive, got %d", patchSize)
	}
	mergeSize = max(1, mergeSize)
	align := patchSize * mergeSize
	if minTokens <= 0 {
		minTokens = 8
	}
	if maxTokens < minTokens {
		maxTokens = max(minTokens, 1024)
	}
	b := img.Bounds()
	srcW, srcH := b.Dx(), b.Dy()
	if srcW <= 0 || srcH <= 0 {
		return nil, fmt.Errorf("preprocessing image: empty image (%dx%d)", srcW, srcH)
	}
	dstW, dstH := pixtralDynamicImageSize(srcW, srcH, align, minTokens*align*align, maxTokens*align*align)
	return resizePixtralPatches(img, dstW, dstH, patchSize, mean, std), nil
}

// pixtralDynamicImageSize mirrors Pixtral's smart resize calculation. It
// keeps the final dimensions aligned while minimizing aspect distortion under
// the image-token bounds. The caller validates source dimensions and align.
func pixtralDynamicImageSize(srcW, srcH, align, minPixels, maxPixels int) (dstW, dstH int) {
	factor := float32(align)
	roundAligned := func(v int) int {
		// mtmd performs this computation in float before std::round. Retaining
		// that precision avoids rare one-grid-cell disagreements at boundaries.
		return max(align, int(math.Round(float64(float32(v)/factor)))*align)
	}
	floorAligned := func(v float32) int {
		return max(align, int(math.Floor(float64(v/factor)))*align)
	}
	ceilAligned := func(v float32) int {
		return max(align, int(math.Ceil(float64(v/factor)))*align)
	}
	dstW, dstH = roundAligned(srcW), roundAligned(srcH)
	if dstW*dstH > maxPixels {
		beta := float32(math.Sqrt(float64(float32(srcW*srcH) / float32(maxPixels))))
		dstW, dstH = floorAligned(float32(srcW)/beta), floorAligned(float32(srcH)/beta)
	} else if dstW*dstH < minPixels {
		beta := float32(math.Sqrt(float64(float32(minPixels) / float32(srcW*srcH))))
		dstW, dstH = ceilAligned(float32(srcW)*beta), ceilAligned(float32(srcH)*beta)
	}
	return dstW, dstH
}

func roundUpToMultiple(v, m int) int {
	if m <= 0 {
		return v
	}
	return ((v + m - 1) / m) * m
}

// resizePixtralPatches uses align-corners bilinear sampling and truncates
// interpolated RGB to uint8 before normalization, as the projector expects.
// The legacy caller can supply a resize with incomplete edge patches.
func resizePixtralPatches(img image.Image, dstW, dstH, patchSize int, mean, std [3]float32) *PreprocessedImage {
	b := img.Bounds()
	srcW, srcH := b.Dx(), b.Dy()
	rows, cols := dstH/patchSize, dstW/patchSize
	plane := patchSize * patchSize
	patchLen := 3 * plane
	out := &PreprocessedImage{Pixels: make([][]float32, rows*cols), Rows: rows, Cols: cols}
	flat := make([]float32, len(out.Pixels)*patchLen)
	for i := range out.Pixels {
		end := (i + 1) * patchLen
		out.Pixels[i] = flat[i*patchLen : end : end]
	}

	sampleAt := pixtralRGBSampler(img)
	scaleX, scaleY := float32(0), float32(0)
	if dstW > 1 {
		scaleX = float32(srcW-1) / float32(dstW-1)
	}
	if dstH > 1 {
		scaleY = float32(srcH-1) / float32(dstH-1)
	}
	for py := range rows {
		for ky := range patchSize {
			sy := float32(py*patchSize+ky) * scaleY
			y0 := int(sy)
			y1 := min(y0+1, srcH-1)
			fy := sy - float32(y0)
			y0, y1 = y0+b.Min.Y, y1+b.Min.Y
			for px := range cols {
				patch := out.Pixels[py*cols+px]
				for kx := range patchSize {
					sx := float32(px*patchSize+kx) * scaleX
					x0 := int(sx)
					x1 := min(x0+1, srcW-1)
					fx := sx - float32(x0)
					x0, x1 = x0+b.Min.X, x1+b.Min.X
					r00, g00, b00 := sampleAt(x0, y0)
					r10, g10, b10 := sampleAt(x1, y0)
					r01, g01, b01 := sampleAt(x0, y1)
					r11, g11, b11 := sampleAt(x1, y1)
					r := bilerpU8(r00, r10, r01, r11, fx, fy)
					g := bilerpU8(g00, g10, g01, g11, fx, fy)
					bc := bilerpU8(b00, b10, b01, b11, fx, fy)
					dst := ky*patchSize + kx
					patch[dst] = (float32(r)/255 - mean[0]) / std[0]
					patch[plane+dst] = (float32(g)/255 - mean[1]) / std[1]
					patch[2*plane+dst] = (float32(bc)/255 - mean[2]) / std[2]
				}
			}
		}
	}
	return out
}

// PNG and JPEG's common image types can return concrete colors without
// boxing four color.Color interface values for every resized pixel.
func pixtralRGBSampler(img image.Image) func(int, int) (uint8, uint8, uint8) {
	rgb8 := func(r, g, b, _ uint32) (uint8, uint8, uint8) {
		return uint8(r >> 8), uint8(g >> 8), uint8(b >> 8)
	}
	switch img := img.(type) {
	case *image.NRGBA:
		return func(x, y int) (uint8, uint8, uint8) { return rgb8(img.NRGBAAt(x, y).RGBA()) }
	case *image.RGBA:
		return func(x, y int) (uint8, uint8, uint8) { return rgb8(img.RGBAAt(x, y).RGBA()) }
	case *image.YCbCr:
		return func(x, y int) (uint8, uint8, uint8) { return rgb8(img.YCbCrAt(x, y).RGBA()) }
	default:
		return func(x, y int) (uint8, uint8, uint8) { return rgb8(img.At(x, y).RGBA()) }
	}
}

func bilerpU8(v00, v10, v01, v11 uint8, fx, fy float32) uint8 {
	top := float32(v00) + (float32(v10)-float32(v00))*fx
	bottom := float32(v01) + (float32(v11)-float32(v01))*fx
	return uint8(top + (bottom-top)*fy)
}
