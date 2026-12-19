package engine

import (
	"cmp"
	"slices"
)

// Slots are shared across layers. Size them for the largest eligible
// expert so eviction can reuse the allocation even with mixed quants.
type expertSlot struct {
	layer *expertLayer
	id    int
	data  []byte
}

type expertPlanes [3][]byte

func (p expertPlanes) bytes() int { return len(p[0]) + len(p[1]) + len(p[2]) }

func (l *expertLayer) banks() [3]*ExpertWeight {
	w := l.weights
	if w.ergo != nil {
		return [3]*ExpertWeight{nil, &w.Up, &w.Down}
	}
	return [3]*ExpertWeight{&w.Gate, &w.Up, &w.Down}
}

func (l *expertLayer) planes(id int) (p expertPlanes) {
	for j, w := range l.banks() {
		if w == nil {
			continue
		}
		v, ok := expertBackingPlaneWeight(*w, id)
		if !ok {
			return expertPlanes{}
		}
		p[j] = v.Raw
	}
	return p
}

// Admission uses decaying selection counts. A challenger needs a lead
// over the coldest resident to amortize copying and avoid oscillation.
// Marking last[] for the whole route first protects all active planes.
func (l *expertLayer) cache(selected []ExpertScore) {
	e := l.owner
	for _, c := range selected {
		id := c.Index
		if l.weights.Up.Weight.hotExpertPlanes[id] != nil {
			e.stats.Hits++
			continue
		}
		if l.heat[id] < 3 {
			continue
		}
		var dst *expertSlot
		if len(e.slots) < e.budget/e.slotBytes {
			e.slots = append(e.slots, expertSlot{data: make([]byte, e.slotBytes)})
			dst = &e.slots[len(e.slots)-1]
			e.stats.AllocatedBytes += uint64(e.slotBytes)
			e.stats.PeakBytes = max(e.stats.PeakBytes, e.stats.AllocatedBytes)
		} else {
			limit := l.heat[id] - 1
			for i := range e.slots {
				v := &e.slots[i]
				if v.layer == l && l.last[v.id] == l.step {
					continue
				}
				if score := v.layer.heat[v.id]; score < limit {
					dst = v
					limit = score
					if score == 0 {
						break
					}
				}
			}
			if dst == nil {
				continue
			}
			e.evict(dst)
		}
		dst.layer, dst.id = l, id
		rest := dst.data
		banks := l.banks()
		for j, src := range l.planes(id) {
			if len(src) == 0 {
				continue
			}
			n := copy(rest, src)
			banks[j].Weight.hotExpertPlanes[id] = rest[:n:n]
			rest = rest[n:]
		}
		e.stats.Admissions++
		e.stats.CopiedBytes += uint64(l.size)
	}
}

func (e *expertRuntime) evict(slot *expertSlot) {
	for _, w := range slot.layer.banks() {
		if w != nil {
			delete(w.Weight.hotExpertPlanes, slot.id)
		}
	}
	e.stats.Evictions++
}

type expertPressure struct {
	ceiling int
	sample  func() (bool, bool)
	quiet   int
}

func (e *expertRuntime) startPressureMonitor(capacity uint64, constrained bool) {
	// Reserve the bulk of a small working set for file pages. If even one
	// full slot won't fit, use the mapping directly.
	if constrained {
		e.budget = int(min(uint64(e.budget), capacity/16))
	}
	e.stats.BudgetBytes = uint64(e.budget)
	if e.budget >= e.slotBytes {
		e.pressure.ceiling = e.budget
		e.pressure.sample = expertPressureProbe()
	}
}

// Reclaim cold slots promptly. Grow only after two quiet windows.
// The byte limit covers live packed copies. Go reclaims released storage.
func (e *expertRuntime) updateCacheBudget() {
	p := &e.pressure
	if p.sample == nil {
		return
	}
	pressure, ok := p.sample()
	if !ok {
		return
	}
	old := e.budget
	if pressure {
		p.quiet = 0
		e.budget = max(e.slotBytes, p.ceiling/4, old/2)
	} else if old < p.ceiling {
		p.quiet++
		if p.quiet == 2 {
			p.quiet = 0
			e.budget = old + min(p.ceiling-old, max(e.slotBytes, p.ceiling/8))
		}
	}
	if old == e.budget {
		return
	}
	e.stats.BudgetBytes = uint64(e.budget)
	if e.budget > old {
		e.stats.BudgetGrowth++
		return
	}
	e.stats.PressureCuts++
	keep := e.budget / e.slotBytes
	if keep >= len(e.slots) {
		return
	}
	slices.SortFunc(e.slots, func(a, b expertSlot) int {
		return cmp.Compare(b.layer.heat[b.id], a.layer.heat[a.id])
	})
	for i := keep; i < len(e.slots); i++ {
		e.evict(&e.slots[i])
	}
	clear(e.slots[keep:])
	e.slots = e.slots[:keep]
	e.stats.AllocatedBytes = uint64(keep * e.slotBytes)
}
