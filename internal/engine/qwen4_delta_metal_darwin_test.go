//go:build darwin && arm64 && cgo && metal

package engine

import (
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func qwen4DeltaMetalFixture() (Config, Qwen35DeltaNetWeights) {
	const width, heads, groups = 128, 32, 16
	const channels = (heads + 2*groups) * width
	cfg := Config{SSMInner: heads * width, SSMState: width, SSMHeads: heads,
		SSMGroups: groups, SSMConv: 4, RMSNormEps: 1e-6}
	w := Qwen35DeltaNetWeights{
		ConvKernel:  Weight{F32: randomExpertInput(channels*cfg.SSMConv, 8319)},
		A:           randomExpertInput(heads, 8320),
		DTBias:      randomExpertInput(heads, 8321),
		Norm:        randomExpertInput(width, 8322),
		sigmoidGate: true,
	}
	for i := range w.A {
		w.A[i] = -0.5 * (1 + w.A[i])
	}
	for i := range w.Norm {
		w.Norm[i] = 0.6 + 0.3*w.Norm[i]
	}
	// Exercise the epsilon branch as well as distinct, shared nonzero Q/K
	// groups. Different Q and K banks also catch swapping the two projections.
	clear(w.ConvKernel.F32[:width*cfg.SSMConv])
	return cfg, w
}

func prepareQwen4DeltaMetalTest(tb testing.TB, cfg Config, w Qwen35DeltaNetWeights) *metal.Qwen4Delta {
	tb.Helper()
	if !MetalAvailable() {
		tb.Skipf("Metal unavailable: %s", MetalError())
	}
	session := metal.PrepareQwen4Delta(w.ConvKernel.F32, w.A, w.DTBias, w.Norm,
		cfg.SSMHeads, cfg.SSMGroups, cfg.RMSNormEps)
	if session == nil {
		tb.Fatalf("prepare Qwen4 DeltaNet: %s", MetalError())
	}
	tb.Cleanup(func() { metal.ReleaseQwen4Delta(session) })
	return session
}

func TestQwen4MetalDeltaNet(t *testing.T) {
	cfg, w := qwen4DeltaMetalFixture()
	session := prepareQwen4DeltaMetalTest(t, cfg, w)
	cache, buf := newQwen35Cache(cfg, 1), &DecodeBuffer{}
	gpuConv, gpuState := make([]float32, len(cache.Conv)), make([]float32, len(cache.State))
	qkv, gate, out := make([]float32, cache.Channels), make([]float32, cfg.SSMInner), make([]float32, cfg.SSMInner)
	alpha, beta := make([]float32, cfg.SSMHeads), make([]float32, cfg.SSMHeads)
	rng := rand.New(rand.NewSource(8323))
	fill := func(v []float32, scale float32) {
		for i := range v {
			v[i] = scale * (2*rng.Float32() - 1)
		}
	}
	check := func(label string, step int, got, want []float32, tolerance float64) float64 {
		t.Helper()
		worst := 0.0
		for i, v := range got {
			diff := math.Abs(float64(v - want[i]))
			if math.IsNaN(diff) || diff > tolerance {
				t.Fatalf("%s token %d element %d: Metal=%g CPU=%g (diff %g)", label, step, i, v, want[i], diff)
			}
			worst = max(worst, diff)
		}
		return worst
	}
	var maxOutput, maxState float64
	for step := range 12 {
		fill(qkv, 1.5)
		fill(gate, 4)
		fill(alpha, 2)
		fill(beta, 2)
		// Span both softplus tails and the sigmoid saturation range.
		alpha[0], alpha[1] = -24, 24
		beta[1], beta[2] = -24, 24
		gate[4], gate[5] = -24, 24
		qwen35DeltaNetStep(cfg, w, cache, qkv, gate, alpha, beta, 0, buf)
		if _, ok := metal.Qwen4DeltaStep(session, qkv, gate, alpha, beta, out); !ok {
			t.Fatalf("Metal DeltaNet token %d: %s", step, MetalError())
		}
		if !metal.ReadQwen4DeltaState(session, gpuConv, gpuState) {
			t.Fatal("read Metal DeltaNet state")
		}
		check("convolution history", step, gpuConv, cache.Conv, 0)
		maxState = max(maxState, check("recurrent state", step, gpuState, cache.State, 5e-6))
		maxOutput = max(maxOutput, check("gated output", step, out, buf.MambaY, 3e-5))
	}
	t.Logf("max absolute difference over 12 tokens: recurrent state %.3g, gated output %.3g", maxState, maxOutput)
}

func BenchmarkQwen4DeltaNet(b *testing.B) {
	cfg, w := qwen4DeltaMetalFixture()
	cache := newQwen35Cache(cfg, 1)
	qkv := randomExpertInput(cache.Channels, 8324)
	gate := randomExpertInput(cfg.SSMInner, 8325)
	alpha := randomExpertInput(cfg.SSMHeads, 8326)
	beta := randomExpertInput(cfg.SSMHeads, 8327)
	b.Run("CPU", func(b *testing.B) {
		setPerformanceThreads(b, 8)
		var buf DecodeBuffer
		qwen35DeltaNetStep(cfg, w, cache, qkv, gate, alpha, beta, 0, &buf)
		b.ReportAllocs()
		for b.Loop() {
			qwen35DeltaNetStep(cfg, w, cache, qkv, gate, alpha, beta, 0, &buf)
		}
	})
	b.Run("Metal", func(b *testing.B) {
		session := prepareQwen4DeltaMetalTest(b, cfg, w)
		out := make([]float32, cfg.SSMInner)
		var gpuTime time.Duration
		b.ReportAllocs()
		for b.Loop() {
			elapsed, ok := metal.Qwen4DeltaStep(session, qkv, gate, alpha, beta, out)
			if !ok {
				b.Fatalf("Metal DeltaNet step: %s", MetalError())
			}
			gpuTime += elapsed
		}
		if gpuTime > 0 {
			b.ReportMetric(float64(gpuTime.Nanoseconds())/float64(b.N), "GPU-ns/op")
		}
	})
}
