package engine

import (
	"os"
	"strconv"
	"sync/atomic"
	"time"
)

// Jobs contain immutable GGUF views, never the reusable cache arena.
type expertJob struct {
	layer  *expertLayer
	step   uint64
	planes expertPlanes
	queued time.Time
}

// The generation thread owns the scheduling window. Workers add their
// elapsed time (including queue delay) without blocking the router.
type expertLookahead struct {
	distance, limit int
	start           time.Time
	elapsed         atomic.Int64
	evaluated, late uint64
}

func (e *expertRuntime) startPrefetch() {
	limit := min(4, len(e.layers))
	n, err := strconv.Atoi(os.Getenv("GOPHERLLM_MOE_PREFETCH_WORKERS"))
	if err != nil || n < 1 || n > 4 {
		n = 2
	}
	n = min(n, limit)
	e.stats.Workers = uint64(n)
	e.jobs = make(chan expertJob, limit)
	for i, l := range e.layers {
		l.next = e.layers[(i+1)%len(e.layers)]
	}
	e.lookahead.limit = limit
	e.lookahead.distance = min(2, limit)
	e.stats.Lookahead = uint64(e.lookahead.distance)
	e.stats.MaxLookahead = e.stats.Lookahead
	for range n {
		e.workers.Go(e.warm)
	}
}

// Compare average queue + service time with the time between sparse
// layers. The late fraction also catches jobs that never got to run.
// Step down only with substantial slack to avoid oscillating.
func (a *expertLookahead) update(e *expertRuntime) {
	if a.limit <= 2 {
		return
	}
	s := &e.stats
	if a.start.IsZero() {
		a.start = time.Now()
		return
	}
	if s.Routes%32 != 0 {
		return
	}
	now := time.Now()
	layer := now.Sub(a.start) / 32
	a.start = now
	n, late := s.Evaluated-a.evaluated, s.Late-a.late
	a.evaluated, a.late = s.Evaluated, s.Late
	elapsed := time.Duration(a.elapsed.Swap(0))
	if n < 8 {
		return
	}
	prev := a.distance
	mean := elapsed / time.Duration(n)
	if late*8 >= n || mean > layer*time.Duration(a.distance)*3/4 {
		a.distance = min(a.limit, a.distance+1)
	} else if late*32 <= n && mean < layer*time.Duration(a.distance-1)/2 {
		a.distance = max(2, a.distance-1)
	}
	if a.distance != prev {
		s.DistanceChanges++
		s.Lookahead = uint64(a.distance)
		s.MaxLookahead = max(s.MaxLookahead, s.Lookahead)
	}
}

// Fill gaps when the window grows. An already scheduled layer keeps its
// original prediction. The previous route supplies candidates ranked by
// recent frequency.
func (l *expertLayer) predict() {
	if l.size == 0 || l.pending != 0 {
		return
	}
	id := -1
	for _, i := range l.previous {
		if l.weights.Up.Weight.hotExpertPlanes[i] == nil && (id < 0 || l.heat[i] > l.heat[id]) {
			id = i
		}
	}
	if id < 0 {
		return
	}
	step := l.step + 1
	l.inflight.Store(step)
	select {
	case l.owner.jobs <- expertJob{l, step, l.planes(id), time.Now()}:
		l.pending = id + 1
		l.owner.stats.Predictions++
		l.owner.stats.PrefetchBytes += uint64(l.size)
	default:
		l.inflight.Store(0)
		l.owner.stats.Dropped++
	}
}

func (e *expertRuntime) warm() {
	page := os.Getpagesize()
	// Keep page loads observable without modifying mapped data.
	var sum byte
	for job := range e.jobs {
		l := job.layer
		if l.inflight.Load() != job.step {
			continue
		}
		l.hint(job.planes)
		for _, raw := range job.planes {
			for i := 0; i < len(raw); i += page {
				sum ^= raw[i]
			}
			if len(raw) > 0 {
				sum ^= raw[len(raw)-1]
			}
		}
		// A late worker must never complete a newer job for this layer.
		l.inflight.CompareAndSwap(job.step, 0)
		e.lookahead.elapsed.Add(int64(time.Since(job.queued)))
	}
	e.pageChecksum.Add(uint32(sum))
}
