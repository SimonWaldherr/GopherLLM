package engine

type qwen4ExpertCache struct {
	reservedBytes int64
	stats         qwen4ExpertCacheStats
}

type qwen4ExpertCacheStats struct {
	hits, misses, admissions, evictions uint64
	copiedBytes, allocatedBytes         int64
}

// CPU experts borrow immutable packed bytes from the GGUF. The optional
// hot tier copies repeatedly routed planes into fixed, reusable arenas. Each
// layer gets an equal byte allowance so a long prompt or a previous layer
// cannot evict the entire model's working set. Runner.genLock protects updates
// and the worker pool only reads these planes until dispatch completes.
type qwen4ExpertLayerCache struct {
	owner                *qwen4ExpertCache
	gate, up, down       map[int][]byte
	gateBytes, planeSize int
	upBytes              int
	arena                []byte
	slots                []int // expert index plus one; zero is unused
	last                 []uint64
	step                 uint64
}

func newQwen4ExpertCache(layers []qwen4Layer, budget int64) *qwen4ExpertCache {
	if budget <= 0 || len(layers) == 0 {
		return nil
	}
	c := new(qwen4ExpertCache)
	layerBudget := budget / int64(len(layers))
	for i := range layers {
		l := &layers[i]
		w := l.moe
		if w == nil || w.Gate.Weight.Type.BlockSize() <= 1 || w.Up.Weight.Type.BlockSize() <= 1 || w.Down.Weight.Type.BlockSize() <= 1 {
			continue
		}
		gate, gateOK := expertBackingPlaneWeight(w.Gate, 0)
		up, upOK := expertBackingPlaneWeight(w.Up, 0)
		down, downOK := expertBackingPlaneWeight(w.Down, 0)
		if !gateOK || !upOK || !downOK {
			continue
		}
		size := int64(len(gate.Raw)) + int64(len(up.Raw)) + int64(len(down.Raw))
		if size == 0 || size > layerBudget {
			continue
		}
		slots := int(min(int64(w.Gate.Experts), layerBudget/size))
		hot := &qwen4ExpertLayerCache{
			owner: c, gate: make(map[int][]byte, slots), up: make(map[int][]byte, slots), down: make(map[int][]byte, slots),
			gateBytes: len(gate.Raw), upBytes: len(up.Raw), planeSize: int(size),
			slots: make([]int, slots), last: make([]uint64, w.Gate.Experts),
		}
		w.Gate.Weight.hotExpertPlanes, w.Up.Weight.hotExpertPlanes, w.Down.Weight.hotExpertPlanes = hot.gate, hot.up, hot.down
		l.expertCache = hot
		c.reservedBytes += int64(slots) * size
	}
	if c.reservedBytes == 0 {
		return nil
	}
	return c
}

func (c *qwen4ExpertLayerCache) prepare(w *SparseMoEWeights, selected []ExpertScore) {
	c.step++
	// Mark every selected resident expert before any admission can choose a
	// victim. Count once per expert, independent of how workers split rows.
	for _, choice := range selected {
		if c.gate[choice.Index] != nil {
			c.last[choice.Index] = c.step
			c.owner.stats.hits++
		} else {
			c.owner.stats.misses++
		}
	}
	for _, choice := range selected {
		expert := choice.Index
		if c.gate[expert] == nil && c.step > 1 && c.last[expert] == c.step-1 {
			c.admit(w, expert)
		}
		c.last[expert] = c.step
	}
}

func (c *qwen4ExpertLayerCache) admit(w *SparseMoEWeights, expert int) {
	// Require the original view for a fill. A missing or malformed plane
	// leaves the existing kernel's mapped lookup and validation in charge.
	gate, gateOK := expertBackingPlaneWeight(w.Gate, expert)
	up, upOK := expertBackingPlaneWeight(w.Up, expert)
	down, downOK := expertBackingPlaneWeight(w.Down, expert)
	if !gateOK || !upOK || !downOK {
		return
	}
	slot, oldest := -1, c.step
	for i, stored := range c.slots {
		if stored == 0 {
			slot = i
			break
		}
		if last := c.last[stored-1]; last < oldest {
			slot, oldest = i, last
		}
	}
	if slot < 0 {
		return
	}
	if c.arena == nil {
		c.arena = make([]byte, len(c.slots)*c.planeSize)
		c.owner.stats.allocatedBytes += int64(len(c.arena))
	}
	if old := c.slots[slot]; old != 0 {
		delete(c.gate, old-1)
		delete(c.up, old-1)
		delete(c.down, old-1)
		c.owner.stats.evictions++
	}
	planes := c.arena[slot*c.planeSize : (slot+1)*c.planeSize]
	gateEnd, upEnd := c.gateBytes, c.gateBytes+c.upBytes
	copy(planes[:gateEnd], gate.Raw)
	copy(planes[gateEnd:upEnd], up.Raw)
	copy(planes[upEnd:], down.Raw)
	c.gate[expert], c.up[expert], c.down[expert] = planes[:gateEnd], planes[gateEnd:upEnd], planes[upEnd:]
	c.slots[slot] = expert + 1
	c.owner.stats.admissions++
	c.owner.stats.copiedBytes += int64(c.planeSize)
}
