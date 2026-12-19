package engine

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestExpertStreamingTiny(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := os.WriteFile(path, buildSparseFixture("llama", false, 0, false, true, true), 0600); err != nil {
		t.Fatal(err)
	}
	checkExpertStreaming(t, path)
}

func TestExpertStreamingConfigured(t *testing.T) {
	path := os.Getenv("GOPHERLLM_MOE_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_MOE_MODEL")
	}
	checkExpertStreaming(t, path)
}

func checkExpertStreaming(t *testing.T, path string) {
	t.Helper()
	var want [][]float32
	for _, mode := range []struct{ name, cache, prefetch string }{
		{"direct", "0", "0"}, {"cache", "64", "0"}, {"prefetch", "0", "1"}, {"both", "64", "1"},
	} {
		t.Run(mode.name, func(t *testing.T) {
			t.Setenv("GOPHERLLM_MOE_TELEMETRY", "0")
			if mode.name == "direct" {
				t.Setenv("GOPHERLLM_MOE_READAHEAD", "os")
			} else {
				t.Setenv("GOPHERLLM_MOE_READAHEAD", "targeted")
			}
			t.Setenv("GOPHERLLM_MOE_CACHE_MIB", mode.cache)
			t.Setenv("GOPHERLLM_MOE_PREFETCH", mode.prefetch)
			r, _, err := RunnerFromPathWithOptions(path, LoadOptions{OutOfCore: true, Prefault: MmapPrefaultNone})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			cache, buf := r.generationWorkspace(24)
			for pos := range 24 {
				r.forwardTokenInto(cache, buf, uint32(3+pos%8), pos, &buf.Logits)
				if len(buf.Logits) == 0 {
					t.Fatal("empty logits")
				}
				if mode.name == "direct" {
					want = append(want, append([]float32(nil), buf.Logits...))
					continue
				}
				if len(want) != 24 || len(buf.Logits) != len(want[pos]) {
					t.Fatal("missing reference")
				}
				for i, x := range buf.Logits {
					if math.Float32bits(x) != math.Float32bits(want[pos][i]) {
						t.Fatalf("step %d logit %d: %g vs %g", pos, i, x, want[pos][i])
					}
				}
			}
			e := r.experts
			if mode.name == "direct" {
				if e != nil {
					t.Fatal("unexpected telemetry")
				}
				return
			}
			if e == nil || e.stats.Routes == 0 {
				t.Fatal("no expert activity")
			}
			s := e.stats
			if mode.cache != "0" && (s.Hits == 0 || s.AllocatedBytes > uint64(e.budget)) {
				t.Fatalf("cache stats %+v", s)
			}
			if mode.prefetch == "1" && mode.cache == "0" && s.Predictions == 0 {
				t.Fatal("no prefetch")
			}
			if err := r.Close(); err != nil {
				t.Fatal(err)
			}
			if e.jobs != nil {
				if _, open := <-e.jobs; open {
					t.Fatal("worker queue not drained")
				}
			}
		})
	}
}

func TestExpertStreamingEviction(t *testing.T) {
	t.Setenv("GOPHERLLM_MOE_CACHE_MIB", "1")
	t.Setenv("GOPHERLLM_MOE_PREFETCH", "0")
	w := moeDownWeightForTest(GGMLTypeQ8_0, 512, 512, 3)
	r := &Runner{}
	for range 2 {
		r.standard.Layers = append(r.standard.Layers, LayerWeights{MoE: &SparseMoEWeights{Up: w, Gate: w, Down: w}})
	}
	r.configureExperts()
	e := r.experts
	a, b := e.layers[0], e.layers[1]
	for range 6 {
		a.route([]ExpertScore{{Index: 0}})
		b.route([]ExpertScore{{Index: 1}})
	}
	if e.stats.Hits != 3 || e.stats.Evictions != 0 {
		t.Fatalf("unstable admission %+v", e.stats)
	}
	for range 12 {
		a.route([]ExpertScore{{Index: 2}})
		b.route([]ExpertScore{{Index: 1}})
	}
	if e.stats.Evictions == 0 || len(e.slots) != 1 || a.weights.Up.Weight.hotExpertPlanes[0] != nil || b.weights.Up.Weight.hotExpertPlanes[1] == nil {
		t.Fatalf("failed to adapt %+v", e.stats)
	}
}

func TestExpertStreamingTelemetry(t *testing.T) {
	t.Setenv("GOPHERLLM_MOE_TELEMETRY", "1")
	t.Setenv("GOPHERLLM_MOE_CACHE_MIB", "0")
	t.Setenv("GOPHERLLM_MOE_PREFETCH", "0")
	w := moePrefillFixture(GGMLTypeQ4_K, GGMLTypeQ6_K)
	r := &Runner{}
	r.standard.Layers = []LayerWeights{{MoE: w}}
	r.configureExperts()
	l := w.activity
	for _, i := range []int{0, 1, 1, 0} {
		l.route([]ExpertScore{{Index: i}})
	}
	s := r.experts.stats
	if s.Routes != 4 || s.Reuses != 2 || s.ReuseIntervalSum != 4 || s.Consecutive != 1 || l.counts[0] != 2 || l.counts[1] != 2 {
		t.Fatalf("route history %+v", s)
	}
	// Hold back the worker to force one late prediction and one full queue.
	e := r.experts
	e.jobs = make(chan expertJob, 1)
	l.next = l
	e.lookahead.distance = 1
	for _, n := range []int{0, 1} {
		l.route([]ExpertScore{{Index: n}})
	}
	if e.stats.Late != 1 || e.stats.Dropped != 1 || e.stats.WrongBytes != uint64(l.size) {
		t.Fatalf("prediction accounting %+v", e.stats)
	}
	withQ8Activations(true, func() {
		if !moePrefillReady(w, 8) {
			return
		}
		xs, ys := make([][]float32, 8), make([][]float32, 8)
		for i := range xs {
			xs[i] = onesF32(w.Gate.Input)
			ys[i] = make([]float32, w.Down.Output)
		}
		if err := sparseMoEPrefill(t.Context(), w, xs, ys, &DecodeBuffer{}); err != nil {
			t.Fatal(err)
		}
		if e.stats.GroupedSelections != 24 || e.stats.GroupedRoutes != 8 || e.stats.Routes != 6 {
			t.Fatalf("grouped prefill %+v", e.stats)
		}
	})
}

func TestExpertStreamingLookahead(t *testing.T) {
	// Feed deterministic windows. Two windows with excessive latency and
	// missed deadlines should extend the horizon, quiet windows shorten it.
	e := &expertRuntime{}
	a := &e.lookahead
	a.distance, a.limit = 2, 4
	for _, tc := range []struct {
		latency time.Duration
		late    uint64
		want    int
	}{
		{time.Second, 0, 3}, {0, 8, 4}, {0, 8, 4}, {0, 0, 3}, {0, 0, 2}, {0, 0, 2},
	} {
		a.start = time.Now().Add(-32 * time.Millisecond)
		a.elapsed.Store(int64(tc.latency))
		e.stats.Routes += 32
		e.stats.Evaluated += 32
		e.stats.Late += tc.late
		a.update(e)
		if a.distance != tc.want {
			t.Fatalf("window %+v: distance %d", tc, a.distance)
		}
	}
	if e.stats.MaxLookahead != 4 || e.stats.DistanceChanges != 4 {
		t.Fatalf("%+v", e.stats)
	}
}

func TestExpertStreamingWorkerWindow(t *testing.T) {
	t.Setenv("GOPHERLLM_MOE_PREFETCH", "1")
	t.Setenv("GOPHERLLM_MOE_PREFETCH_WORKERS", "3")
	t.Setenv("GOPHERLLM_MOE_CACHE_MIB", "0")
	t.Setenv("GOPHERLLM_MOE_TELEMETRY", "0")
	r := &Runner{}
	for range 5 {
		r.standard.Layers = append(r.standard.Layers, LayerWeights{MoE: moePrefillFixture(GGMLTypeQ4_K, GGMLTypeQ6_K)})
	}
	r.configureExperts()
	e := r.experts
	defer e.close()
	if e.stats.Workers != 3 || cap(e.jobs) != 4 {
		t.Fatalf("unexpected worker configuration %+v", e.stats)
	}
	// Only the two most imminent layers should be scheduled.
	for _, l := range e.layers {
		l.previous = []int{2}
	}
	e.layers[0].route([]ExpertScore{{Index: 1}})
	if e.stats.Predictions != 2 || e.layers[1].pending != 3 || e.layers[2].pending != 3 {
		t.Fatalf("pending %+v", e.stats)
	}
	// Changing the depth should fill the window without scheduling twice.
	e.lookahead.distance = 4
	e.layers[1].route([]ExpertScore{{Index: 2}})
	// If the workers have not run yet, the first job still occupies a
	// queue slot. Count the scheduling attempts independently of timing.
	if e.stats.Predictions+e.stats.Dropped != 5 || e.stats.Matches != 1 || e.layers[2].pending != 3 {
		t.Fatalf("window growth %+v", e.stats)
	}
	for range 50 {
		for _, l := range e.layers {
			l.route([]ExpertScore{{Index: 1}})
		}
	}
}

func TestExpertStreamingPressure(t *testing.T) {
	t.Setenv("GOPHERLLM_MOE_PREFETCH", "0")
	t.Setenv("GOPHERLLM_MOE_CACHE_MIB", "64")
	w := moePrefillFixture(GGMLTypeQ4_K, GGMLTypeQ6_K)
	r := &Runner{}
	r.standard.Layers = []LayerWeights{{MoE: w}}
	r.configureExperts()
	e := r.experts
	e.startPressureMonitor(uint64(16*4*e.slotBytes), true)
	if e.budget != 4*e.slotBytes {
		t.Fatal("capacity cap ignored")
	}
	high := true
	e.pressure.sample = func() (bool, bool) { return high, true }
	l := w.activity
	for range 3 {
		l.route([]ExpertScore{{Index: 0}, {Index: 1}, {Index: 2}, {Index: 3}})
	}
	l.route([]ExpertScore{{Index: 3}})
	if len(e.slots) != 4 {
		t.Fatalf("before pressure %+v", e.stats)
	}
	for range 3 {
		e.updateCacheBudget()
	}
	if e.stats.PressureCuts != 2 || e.budget != e.slotBytes || len(e.slots) != 1 || e.stats.AllocatedBytes != uint64(e.slotBytes) {
		t.Fatalf("under pressure %+v", e.stats)
	}
	for _, bank := range l.banks() {
		if len(bank.Weight.hotExpertPlanes) != 1 || bank.Weight.hotExpertPlanes[3] == nil {
			t.Fatal("stale or missing resident plane")
		}
	}
	high = false
	e.updateCacheBudget()
	if e.budget != e.slotBytes {
		t.Fatal("grew without a second quiet window")
	}
	for range 9 {
		e.updateCacheBudget()
	}
	if e.budget != 4*e.slotBytes || e.stats.BudgetGrowth != 3 {
		t.Fatalf("recovery %+v", e.stats)
	}
}
