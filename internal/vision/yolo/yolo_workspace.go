package yolo

const (
	yoloMinReusableFloats = 4 << 10
	yoloMaxReusableFloats = 8 << 20 // 32 MiB of free activation buffers.
)

// Each forward borrows its own workspace. The operators overwrite the
// full activation buffers, so they can be reused without clearing them.
type yoloWorkspace struct {
	free, current [][]float32
	freeFloats    int
}

func (w *yoloWorkspace) alloc(n int) []float32 {
	if w == nil || n < yoloMinReusableFloats || n > yoloMaxReusableFloats {
		return make([]float32, n)
	}
	index, best := -1, 2*n
	for i, candidate := range w.free {
		if size := cap(candidate); size >= n && size <= best {
			index, best = i, size
		}
	}
	var data []float32
	if index < 0 {
		data = make([]float32, n)
	} else {
		data = w.free[index][:n]
		last := len(w.free) - 1
		w.free[index], w.free[last] = w.free[last], nil
		w.free = w.free[:last]
		w.freeFloats -= cap(data)
	}
	w.current = append(w.current, data)
	return data
}

// A layer returns at most one owning activation. Channel views are local
// to the layer. The remaining allocations have no later readers.
func (w *yoloWorkspace) finishLayer(output []float32) {
	for _, buffer := range w.current {
		if len(output) != 0 && &buffer[0] == &output[0] {
			continue
		}
		w.recycle(buffer)
	}
	clear(w.current)
	w.current = w.current[:0]
}

func (w *yoloWorkspace) recycle(data []float32) {
	if size := cap(data); size >= yoloMinReusableFloats && size <= yoloMaxReusableFloats-w.freeFloats {
		w.free = append(w.free, data)
		w.freeFloats += size
	}
}
