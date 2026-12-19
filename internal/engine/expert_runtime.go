package engine

import (
	"encoding/json"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
)

// Only the runner's serialized CPU forward path updates route history.
type expertRuntime struct {
	layers            []*expertLayer
	report            bool
	stats             expertStats
	budget, slotBytes int
	slots             []expertSlot
	jobs              chan expertJob
	workers           sync.WaitGroup
	pageChecksum      atomic.Uint32
	lookahead         expertLookahead
	pressure          expertPressure
}

type expertStats struct {
	TargetedLayers, Workers, Lookahead, MaxLookahead, DistanceChanges uint64
	BudgetBytes, PeakBytes, PressureCuts, BudgetGrowth                uint64
	GroupedRoutes, GroupedSelections                                  uint64
	Evaluated, PrefetchBytes                                          uint64
	Routes, Selections, Reuses, ReuseIntervalSum, Consecutive         uint64
	Hits, Admissions, Evictions, CopiedBytes, AllocatedBytes          uint64
	Predictions, Matches, WrongBytes, Late, Dropped                   uint64
}

type expertLayer struct {
	mappings     expertPlanes
	grouped      []uint64
	owner        *expertRuntime
	weights      *SparseMoEWeights
	step         uint64
	last, counts []uint64
	heat         []uint16
	next         *expertLayer
	size         int
	previous     []int
	pending      int // expert ID plus one
	inflight     atomic.Uint64
}

func (r *Runner) configureExperts() {
	e := &expertRuntime{report: os.Getenv("GOPHERLLM_MOE_TELEMETRY") == "1"}
	mib, _ := strconv.Atoi(os.Getenv("GOPHERLLM_MOE_CACHE_MIB"))
	if mib > 0 && mib <= int(^uint(0)>>1)>>20 {
		e.budget = mib << 20
	}
	prefetch := os.Getenv("GOPHERLLM_MOE_PREFETCH") == "1"
	if !e.report && e.budget == 0 && !prefetch && os.Getenv("GOPHERLLM_MOE_READAHEAD") != "targeted" {
		return
	}
	add := func(w *SparseMoEWeights) {
		if w == nil || w.activity != nil {
			return
		}
		n := w.Up.Experts
		l := &expertLayer{owner: e, weights: w, last: make([]uint64, n), counts: make([]uint64, n)}
		l.heat = make([]uint16, n)
		l.grouped = make([]uint64, n)
		// A pre-existing Qwen4 cache owns its plane maps.
		if w.Up.Weight.hotExpertPlanes == nil {
			l.size = l.planes(0).bytes()
			if l.size > 0 && l.size <= e.budget {
				e.slotBytes = max(e.slotBytes, l.size)
				for _, p := range l.banks() {
					if p != nil {
						p.Weight.hotExpertPlanes = make(map[int][]byte)
					}
				}
			}
		}
		w.activity = l
		e.layers = append(e.layers, l)
	}
	for _, m := range []*ModelWeights{&r.standard, &r.gptOss.Standard, &r.gemma4.Standard} {
		for i := range m.Layers {
			add(m.Layers[i].MoE)
		}
	}
	for i := range r.qwen35.Layers {
		add(r.qwen35.Layers[i].FFN.MoE)
	}
	for i := range r.qwen4.layers {
		add(r.qwen4.layers[i].moe)
	}
	for i := range r.inkling.Layers {
		add(r.inkling.Layers[i].MoE)
	}
	if len(e.layers) > 0 {
		r.experts = e
		e.stats.BudgetBytes = uint64(e.budget)
		if prefetch {
			e.startPrefetch()
		}
	}
}

func (l *expertLayer) route(selected []ExpertScore) {
	s := &l.owner.stats
	l.step++
	s.Routes++
	if l.step%8 == 0 {
		for i := range l.heat {
			l.heat[i] /= 2
		}
	}
	if l.pending != 0 {
		s.Evaluated++
		if l.inflight.Swap(0) != 0 {
			s.Late++
		}
		matched := false
		for _, c := range selected {
			if c.Index+1 == l.pending {
				matched = true
				break
			}
		}
		if matched {
			s.Matches++
		} else {
			s.WrongBytes += uint64(l.size)
		}
		l.pending = 0
	}
	l.previous = l.previous[:0]
	for _, choice := range selected {
		i := choice.Index
		s.Selections++
		l.counts[i]++
		l.heat[i]++
		if l.next != nil {
			l.previous = append(l.previous, i)
		}
		if prev := l.last[i]; prev != 0 {
			s.Reuses++
			s.ReuseIntervalSum += l.step - prev
			if l.step-prev == 1 {
				s.Consecutive++
			}
		}
		l.last[i] = l.step
	}
	if s.Routes%64 == 0 && l.owner.pressure.ceiling > 0 {
		l.owner.updateCacheBudget()
	}
	if l.next != nil {
		l.owner.lookahead.update(l.owner)
		target := l.next
		for range l.owner.lookahead.distance {
			target.predict()
			target = target.next
		}
	}
	if l.mappings[1] != nil {
		for _, c := range selected {
			if l.weights.Up.Weight.hotExpertPlanes[c.Index] == nil {
				l.hint(l.planes(c.Index))
			}
		}
	}
	if l.weights.Up.Weight.hotExpertPlanes != nil && l.size > 0 && l.owner.budget >= l.owner.slotBytes {
		l.cache(selected)
	}
}

func (e *expertRuntime) close() {
	if e.jobs != nil {
		close(e.jobs)
		e.workers.Wait()
	}
	if e.report {
		counts := make([][]uint64, len(e.layers))
		grouped := make([][]uint64, len(e.layers))
		for i, l := range e.layers {
			counts[i] = l.counts
			grouped[i] = l.grouped
		}
		_ = json.NewEncoder(os.Stderr).Encode(struct {
			MoE                             expertStats
			Activations, GroupedActivations [][]uint64
		}{e.stats, counts, grouped})
	}
}

// Only change paging for opted-in CPU streaming on real file mappings.
// The OS handles ordinary models that fit in the available memory.
func (r *Runner) configureExpertPaging(modelBytes int64, capacity uint64) {
	e := r.experts
	if e == nil || !r.outOfCore || !r.IsMapped() {
		return
	}
	constrained := mappedModelExceedsBudget(modelBytes, capacity)
	setting := os.Getenv("GOPHERLLM_MOE_READAHEAD")
	if e.slotBytes > 0 {
		e.startPressureMonitor(capacity, constrained)
	}
	if setting == "targeted" || (constrained && setting != "os" && (e.budget > 0 || e.jobs != nil)) {
		files := append([]*MmapFile{r.mappedFile}, r.extraMappedFiles...)
		for _, l := range e.layers {
			if l.size > 0 && l.targetPages(files) {
				e.stats.TargetedLayers++
			}
		}
	}
}
