//go:build darwin || linux

package engine

import (
	"os"
	"runtime"
	"slices"
	"syscall"
	"testing"
	"time"

	"github.com/SimonWaldherr/GopherLLM/internal/benchmetrics"
)

// Same teacher-forced sequence in each mode. Loading and tokenization are
// excluded. The process counters include all threads, including the pager.
func BenchmarkExpertStreaming(b *testing.B) {
	path := os.Getenv("GOPHERLLM_MOE_MODEL")
	if path == "" {
		b.Skip("set GOPHERLLM_MOE_MODEL to a local sparse GGUF")
	}
	setPerformanceThreads(b, 8)
	for _, m := range []struct{ name, trace, cache, prefetch string }{
		{"direct", "0", "0", "0"}, {"trace", "1", "0", "0"}, {"targeted", "1", "0", "0"},
		{"cache", "1", "64", "0"}, {"prefetch", "1", "0", "1"}, {"both", "1", "64", "1"},
	} {
		b.Run(m.name, func(b *testing.B) {
			switch m.name {
			case "targeted":
				if runtime.GOOS != "linux" {
					b.Skip("requires Linux mapping hints")
				}
				b.Setenv("GOPHERLLM_MOE_READAHEAD", "targeted")
			case "direct", "trace":
				b.Setenv("GOPHERLLM_MOE_READAHEAD", "os")
			}
			b.Setenv("GOPHERLLM_MOE_TELEMETRY", m.trace)
			b.Setenv("GOPHERLLM_MOE_CACHE_MIB", m.cache)
			b.Setenv("GOPHERLLM_MOE_PREFETCH", m.prefetch)
			r, _, err := RunnerFromPathWithOptions(path, LoadOptions{OutOfCore: true, Prefault: MmapPrefaultNone})
			if err != nil {
				b.Fatal(err)
			}
			defer r.Close()
			if r.experts != nil {
				r.experts.report = false
			}
			ids := r.tok.Encode("Write a Go function that removes duplicate strings while preserving their original order. Include a short example and explain the time complexity.")
			if len(ids) < 24 {
				b.Fatal("short token sequence")
			}
			ids = ids[:24]
			cache, buf := r.generationWorkspace(len(ids))
			steps := make([]time.Duration, b.N*len(ids))
			var before, after syscall.Rusage
			disk, ok := benchmetrics.DiskReadBytes()
			if err := syscall.Getrusage(syscall.RUSAGE_SELF, &before); err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if i != 0 {
					cache, buf = r.generationWorkspace(len(ids))
				}
				for pos, id := range ids {
					start := time.Now()
					r.forwardTokenInto(cache, buf, id, pos, &buf.Logits)
					steps[i*len(ids)+pos] = time.Since(start)
				}
			}
			b.StopTimer()
			elapsed := b.Elapsed()
			if err := syscall.Getrusage(syscall.RUSAGE_SELF, &after); err != nil {
				b.Fatal(err)
			}
			n := float64(len(ids) * b.N)
			b.ReportMetric(n/elapsed.Seconds(), "tok/s")
			b.ReportMetric(float64(after.Majflt-before.Majflt)/n, "major/tok")
			b.ReportMetric(float64(after.Minflt-before.Minflt)/n, "minor/tok")
			b.ReportMetric(float64(after.Inblock-before.Inblock)/n, "inblock/tok")
			if end, available := benchmetrics.DiskReadBytes(); ok && available && end >= disk {
				b.ReportMetric(float64(end-disk)/n, "disk-B/tok")
			}
			slices.Sort(steps)
			b.ReportMetric(float64(steps[(95*len(steps)+99)/100-1])/1e6, "p95-ms")
			if m.trace == "1" {
				if r.experts == nil || r.experts.stats.Selections == 0 {
					b.Fatal("no CPU expert routes")
				}
				s := r.experts.stats
				if m.name == "targeted" && s.TargetedLayers == 0 {
					b.Fatal("no targeted expert mappings")
				}
				if s.PeakBytes > 0 {
					b.ReportMetric(float64(s.PeakBytes)/(1<<20), "peak-cache-MiB")
				}
				b.ReportMetric(100*float64(s.Consecutive)/float64(s.Selections), "repeat-%")
				b.ReportMetric(100*float64(s.Hits)/float64(s.Selections), "hit-%")
				b.ReportMetric(float64(s.CopiedBytes)/n, "copy-B/tok")
				if s.Evaluated > 0 {
					b.ReportMetric(100*float64(s.Late)/float64(s.Evaluated), "late-%")
					b.ReportMetric(100*float64(s.Matches)/float64(s.Evaluated), "match-%")
					b.ReportMetric(float64(s.WrongBytes)/n, "wrong-B/tok")
				}
				b.Logf("%+v", s)
			}
		})
	}
}
