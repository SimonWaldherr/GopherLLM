package engine

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"math"
	"slices"
)

const clipstralDefaultImageSize = 448

type clipstralResizeTap struct {
	index  int
	weight float32
}

type clipstralRGBResizer struct {
	shape        [4]int
	xTaps, yTaps [][]clipstralResizeTap
	row          [][3]float32
	pixels       []float32
}

// Clipstral's default processor resizes the longest side and rounds both
// scaled sides up to the patch-merge grid before applying RGB normalization.
func (m *ClipstralModel) clipstralImageSize(img image.Image, size int) (int, int, error) {
	if img == nil {
		return 0, 0, fmt.Errorf("clipstral: empty image")
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if b.Empty() || w <= 0 || h <= 0 {
		return 0, 0, fmt.Errorf("clipstral: invalid image bounds %v", b)
	}
	if size == 0 {
		size = clipstralDefaultImageSize
	}
	unit := m.vision.patch * m.vision.merge
	if unit == 0 || size < 1 || size/m.vision.patch > 90 {
		return 0, 0, fmt.Errorf("clipstral: invalid image resolution %d", size)
	}
	scale := float64(size) / float64(max(w, h))
	aligned := func(v int) int {
		n := max(1, int(math.RoundToEven(float64(v)*scale)))
		return ((n-1)/unit + 1) * unit
	}
	width, height := aligned(w), aligned(h)
	if width/m.vision.patch > clipstralMaxTokens/(height/m.vision.patch) {
		return 0, 0, fmt.Errorf("clipstral: resized image %dx%d exceeds patch budget", width, height)
	}
	return width, height, nil
}

func clipstralAreaTaps(src, dst int, area bool) [][]clipstralResizeTap {
	out := make([][]clipstralResizeTap, dst)
	step := float64(src) / float64(dst)
	if area {
		taps := make([]clipstralResizeTap, 0, src+dst)
		for i := range dst {
			a, b := float64(i)*step, float64(i+1)*step
			begin := len(taps)
			for j := int(a); j < min(int(math.Ceil(b)), src); j++ {
				w := (min(b, float64(j+1)) - max(a, float64(j))) / step
				if w > 0 {
					taps = append(taps, clipstralResizeTap{j, float32(w)})
				}
			}
			out[i] = taps[begin:len(taps):len(taps)]
		}
		return out
	}
	// INTER_AREA uses two taps per axis when at least one side grows.
	taps := make([][2]clipstralResizeTap, dst)
	for i := range dst {
		j := min(int(float64(i)*step), src-1)
		f := float32(float64(i+1) - float64(j+1)/step)
		f = max(0, f)
		f -= float32(math.Floor(float64(f)))
		taps[i] = [2]clipstralResizeTap{{j, 1 - f}, {min(j+1, src-1), f}}
		out[i] = taps[i][:]
	}
	return out
}

// Select the concrete pixel accessor once. Calling image.Image.At and
// Color.Convert inside the tap loop boxes colors for every sampled pixel.
func clipstralRGBReader(img image.Image) func(int, int) (uint8, uint8, uint8) {
	switch m := img.(type) {
	case *image.RGBA:
		return func(x, y int) (uint8, uint8, uint8) {
			p := m.RGBAAt(x, y)
			switch p.A {
			case 255:
				return p.R, p.G, p.B
			case 0:
				return 0, 0, 0
			}
			a := uint32(p.A)
			return uint8((uint32(p.R) * 0xffff / a) >> 8), uint8((uint32(p.G) * 0xffff / a) >> 8), uint8((uint32(p.B) * 0xffff / a) >> 8)
		}
	case *image.NRGBA:
		return func(x, y int) (uint8, uint8, uint8) {
			p := m.NRGBAAt(x, y)
			return p.R, p.G, p.B
		}
	case *image.YCbCr:
		return func(x, y int) (uint8, uint8, uint8) {
			r, g, b, _ := m.YCbCrAt(x, y).RGBA()
			return uint8(r >> 8), uint8(g >> 8), uint8(b >> 8)
		}
	case *image.Gray:
		return func(x, y int) (uint8, uint8, uint8) {
			p := m.GrayAt(x, y).Y
			return p, p, p
		}
	default:
		return func(x, y int) (uint8, uint8, uint8) {
			p := color.NRGBAModel.Convert(img.At(x, y)).(color.NRGBA)
			return p.R, p.G, p.B
		}
	}
}

// resize returns a frame that remains valid until the next call.
func (r *clipstralRGBResizer) resize(ctx context.Context, img image.Image, width, height int) ([]float32, error) {
	b := img.Bounds()
	rgbAt := clipstralRGBReader(img)
	shape := [4]int{b.Dx(), b.Dy(), width, height}
	if shape != r.shape {
		area := width <= b.Dx() && height <= b.Dy()
		r.xTaps = clipstralAreaTaps(b.Dx(), width, area)
		r.yTaps = clipstralAreaTaps(b.Dy(), height, area)
		ensureLenNoClear(&r.row, width)
		r.shape = shape
	}
	size := 3 * width * height
	if cap(r.pixels) < size {
		r.pixels = make([]float32, size)
	} else {
		r.pixels = r.pixels[:size]
		clear(r.pixels)
	}
	out, row := r.pixels, r.row
	mean := [3]float32{0.48145466, 0.4578275, 0.40821073}
	std := [3]float32{0.26862954, 0.26130258, 0.27577711}
	// Reuse a horizontal row across adjacent destination rows. These scan
	// monotonically, and only the last source row can overlap the next one.
	last := -1
	for y, sources := range r.yTaps {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for _, sy := range sources {
			if sy.weight == 0 {
				continue
			}
			if sy.index != last {
				for x, taps := range r.xTaps {
					var sum [3]float32
					for _, sx := range taps {
						red, green, blue := rgbAt(b.Min.X+sx.index, b.Min.Y+sy.index)
						w := sx.weight / 255
						sum[0] += w * float32(red)
						sum[1] += w * float32(green)
						sum[2] += w * float32(blue)
					}
					row[x] = sum
				}
				last = sy.index
			}
			for x, rgb := range row {
				for c, v := range rgb {
					out[(c*height+y)*width+x] += sy.weight * v
				}
			}
		}
		for c := range 3 {
			values := out[(c*height+y)*width:][:width]
			for i, v := range values {
				values[i] = (v - mean[c]) / std[c]
			}
		}
	}
	return out, nil
}

// EmbedImage resizes an RGB image with the Clipstral keep-ratio transform
// and returns its normalized embedding. A zero size selects 448 pixels.
func (m *ClipstralModel) EmbedImage(ctx context.Context, img image.Image, size int) ([]float32, error) {
	w, h, err := m.clipstralImageSize(img, size)
	if err != nil {
		return nil, err
	}
	return m.embedVisual(ctx, nil, []image.Image{img}, w, h, false)
}

// EmbedImages returns one normalized embedding per independent image, in
// input order. A zero size selects 448 pixels. Images with the same resized
// grid can share the Metal vision pass while keeping attention and pooling
// independent for each image.
func (m *ClipstralModel) EmbedImages(ctx context.Context, images []image.Image, size int) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	groups := make(map[[2]int][]int)
	var grids [][2]int
	for i, img := range images {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		w, h, err := m.clipstralImageSize(img, size)
		if err != nil {
			return nil, fmt.Errorf("clipstral: image %d: %w", i, err)
		}
		grid := [2]int{w, h}
		if len(groups[grid]) == 0 {
			grids = append(grids, grid)
		}
		groups[grid] = append(groups[grid], i)
	}

	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.mapped == nil {
		return nil, fmt.Errorf("clipstral: model is closed")
	}
	results := make([][]float32, len(images))
	if len(results) == 0 {
		return results, nil
	}
	s := m.scratch.Get().(*clipstralScratch)
	defer m.scratch.Put(s)
	v := &m.vision
	c, unit := v.tower.config, v.patch*v.merge
	maxRows := v.tower.metal.maxVisionRows()
	for _, grid := range grids {
		width, height := grid[0], grid[1]
		patches := (width / v.patch) * (height / v.patch)
		merged := (width / unit) * (height / unit)
		// Consume each chunk before reusing the merged-row scratch. The CPU
		// path processes one image at a time.
		for indices := range slices.Chunk(groups[grid], max(1, maxRows/patches)) {
			load := func(i int) ([]float32, error) {
				return m.resizeVisualImage(ctx, &s.resizer, images[indices[i]], width, height)
			}
			rows := s.visual.resize(len(indices)*merged, c.dim)
			if err := v.frames(ctx, s, len(indices), width, height, load, rows); err != nil {
				return nil, err
			}
			for i, index := range indices {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				pool := v.poolVisualRows(rows.rows[i*merged : (i+1)*merged])
				result, err := clipstralProject(v.projection, pool, s.int8Activations)
				if err != nil {
					return nil, fmt.Errorf("clipstral: image %d: %w", index, err)
				}
				results[index] = result
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return results, nil
}

// resizeVisualImage is called with the model's read lock held. Image methods
// can run caller code, so release the lock for resizing and recheck Close
// before the caller resumes using weights.
func (m *ClipstralModel) resizeVisualImage(ctx context.Context, resizer *clipstralRGBResizer, img image.Image, width, height int) (pixels []float32, err error) {
	m.mu.RUnlock()
	defer func() {
		m.mu.RLock()
		if err == nil && m.mapped == nil {
			pixels, err = nil, fmt.Errorf("clipstral: model is closed")
		}
	}()
	return resizer.resize(ctx, img, width, height)
}

func (v *clipstralVision) poolVisualRows(rows [][]float32) []float32 {
	pool := rows[0]
	rmsNormInto(pool, v.poolNorm, v.tower.config.eps, &pool)
	for _, row := range rows[1:] {
		rmsNormInto(row, v.poolNorm, v.tower.config.eps, &row)
		for j, value := range row {
			pool[j] = max(pool[j], value)
		}
	}
	return pool
}

// EmbedVideoFrames embeds decoded frames in temporal order. The caller
// selects the frames. A zero size uses the 224-pixel video example resolution.
func (m *ClipstralModel) EmbedVideoFrames(ctx context.Context, frames []image.Image, size int) ([]float32, error) {
	if len(frames) == 0 || len(frames) > clipstralMaxVideoTokens {
		return nil, fmt.Errorf("clipstral: invalid frame count %d", len(frames))
	}
	if size == 0 {
		size = 224
	}
	var width, height int
	for i, frame := range frames {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		w, h, err := m.clipstralImageSize(frame, size)
		if err != nil {
			return nil, err
		}
		if i == 0 {
			width, height = w, h
			if _, _, err := m.vision.visualGrid(w, h, len(frames), clipstralMaxVideoTokens); err != nil {
				return nil, err
			}
		} else if w != width || h != height {
			return nil, fmt.Errorf("clipstral: frame %d resizes to %dx%d, want %dx%d", i, w, h, width, height)
		}
	}
	return m.embedVisual(ctx, nil, frames, width, height, true)
}
