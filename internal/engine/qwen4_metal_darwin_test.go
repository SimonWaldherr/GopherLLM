//go:build darwin && cgo && metal

package engine

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

func TestQwen4ResidentPrefillCPUFallback(t *testing.T) {
	path := os.Getenv("GOPHERLLM_QWEN4_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_QWEN4_MODEL to a resident-compatible checkpoint")
	}
	t.Setenv("GOPHERLLM_QWEN4_RESIDENT", "1")
	t.Setenv("GOPHERLLM_QWEN4_GPU_PREFILL", "1")
	t.Setenv("GOPHERLLM_KV_F16", "0")
	t.Setenv("GOPHERLLM_KV_I8", "0")
	setPerformanceThreads(t, 8)
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, Prefault: MmapPrefaultNone})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.kind != loadedQwen4 || r.qwen4.resident == nil {
		t.Fatalf("requires the resident Qwen4 graph: %s", MetalError())
	}
	tokens := r.tok.Encode("The capital of France is")
	cache, buf := r.generationWorkspace(64)
	var firstLogits []float32
	next, ok, err := r.tryQwen4ResidentPrefill(t.Context(), cache, buf, tokens, nil, 1, &firstLogits)
	if !ok || err != nil || cache.qwen4.device.prefilled() != len(tokens) || cache.qwen4.next != 0 {
		t.Fatalf("resident prefill failed: %v (%s)", err, MetalError())
	}
	if cache.qwen4.delta != nil {
		t.Fatal("resident prefill allocated a CPU DeltaNet cache")
	}
	pos := len(tokens)
	nextAfter, ok := r.tryQwen4Resident(cache, buf, next, pos, nil, 1, nil)
	if !ok || cache.qwen4.device.count() != 1 {
		t.Fatalf("resident decode failed: %s", MetalError())
	}
	var repeatedLogits []float32
	repeated, ok, err := r.tryQwen4ResidentPrefill(t.Context(), cache, buf, tokens, nil, 1, &repeatedLogits)
	if !ok || err != nil || repeated != next || !slices.Equal(firstLogits, repeatedLogits) {
		t.Fatalf("rewinding resident prefill changed the output: %v (%s)", err, MetalError())
	}
	nextAfterRepeat, ok := r.tryQwen4Resident(cache, buf, repeated, pos, nil, 1, nil)
	if !ok || nextAfterRepeat != nextAfter {
		t.Fatalf("rewinding resident decode changed the output: %s", MetalError())
	}
	cache.qwen4DeviceDisabled = true
	var replayed, serial []float32
	r.forwardTokenInto(cache, buf, nextAfter, pos+1, &replayed)
	control, scratch := &KVCache{MaxLen: 64, qwen4DeviceDisabled: true}, new(DecodeBuffer)
	for i, token := range append(tokens, next, nextAfter) {
		r.forwardTokenInto(control, scratch, token, i, &serial)
	}
	if cache.qwen4.next != pos+2 || !slices.Equal(replayed, serial) {
		t.Fatal("CPU fallback did not restore the full prompt and decode history")
	}
}

func qwen4MetalTestWeights(tb testing.TB, dim, hidden int, gateType, downType GGMLType) (*SparseMoEWeights, []float32) {
	tb.Helper()
	const experts, used = 9, 8
	rng := rand.New(rand.NewSource(82631))
	makeBank := func(input, output int, typ GGMLType) []byte {
		rowBytes, _ := typ.DataSize(input)
		if typ == GGMLTypeIQ4_XS {
			data := make([]byte, experts*output*rowBytes)
			rng.Read(data)
			for i := 0; i < len(data); i += iq4XSBlockBytes {
				// Use small, nonzero half-precision scales in both banks.
				binary.LittleEndian.PutUint16(data[i:], uint16(0x0400+i%64))
			}
			return data
		}
		quantize := QuantizeRowQ4K
		if typ == GGMLTypeQ6_K {
			quantize = QuantizeRowQ6K
		}
		data := make([]byte, 0, experts*output*rowBytes)
		values := make([]float32, input)
		for range experts * output {
			for i := range values {
				values[i] = (rng.Float32() - 0.5) * 0.125
			}
			data = append(data, quantize(values, input)...)
		}
		return data
	}
	gate, up, down := makeBank(dim, hidden, gateType), makeBank(dim, hidden, gateType), makeBank(hidden, dim, downType)
	// Non-page-aligned offsets exercise the same borrowed Metal views as GGUF.
	const padding = 32
	weights := make([]byte, padding, padding+len(gate)+len(up)+len(down))
	weights = append(weights, gate...)
	weights = append(weights, up...)
	weights = append(weights, down...)
	path := filepath.Join(tb.TempDir(), "experts")
	if err := os.WriteFile(path, weights, 0600); err != nil {
		tb.Fatal(err)
	}
	mapping, err := mmapfile.OpenMapped(path)
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() { _ = mapping.Close() })
	data := mapping.Bytes()[padding:]
	expert := func(data []byte, typ GGMLType, input, output int) ExpertWeight {
		return ExpertWeight{Weight: Weight{Raw: data, Type: typ, Rows: output * experts, Cols: input},
			Input: input, Output: output, Experts: experts}
	}
	router := randomVec(rng, dim*experts)
	moe := &SparseMoEWeights{
		Router:        Weight{F32: router, Rows: experts, Cols: dim, Type: GGMLTypeF32},
		Gate:          expert(data[:len(gate)], gateType, dim, hidden),
		Up:            expert(data[len(gate):len(gate)+len(up)], gateType, dim, hidden),
		Down:          expert(data[len(gate)+len(up):], downType, hidden, dim),
		ExpertUsed:    used,
		Scale:         1,
		NormalizeTopK: true,
	}
	return moe, randomVec(rng, dim)
}

func TestQwen4MetalSelectedExperts(t *testing.T) {
	if !MetalAvailable() {
		t.Skipf("Metal unavailable: %s", MetalError())
	}
	const dim, hidden = 512, 256
	moe, x := qwen4MetalTestWeights(t, dim, hidden, GGMLTypeIQ4_XS, GGMLTypeQ4_K)
	metal := prepareQwen4MetalExperts(moe, true)
	if metal == nil {
		t.Fatalf("could not prepare mmap expert banks: %s", MetalError())
	}
	t.Cleanup(func() { releaseInklingMetalExperts(metal) })
	var cpu, gpu DecodeBuffer
	check := func(got []float32, input []float32) {
		t.Helper()
		// Compare Metal's FP32 activation math to the same CPU path, without
		// the CPU-only Q8 activation approximation in the Q4_K down step.
		withQ8Activations(false, func() { sparseMoEForward(moe, input, &cpu) })
		for i, v := range got {
			want := cpu.Proj[i]
			if diff := math.Abs(float64(v - want)); math.IsNaN(diff) || diff > 4e-5*max(1, math.Abs(float64(want))) {
				t.Fatalf("output %d: Metal=%g CPU=%g (diff %g)", i, v, want, diff)
			}
		}
	}
	if !inklingMetalExperts(metal, moe, x, &gpu) {
		t.Fatalf("Metal projection failed: %s", MetalError())
	}
	check(gpu.Proj, x)
	input := append(append([]float32(nil), x...), x...)
	for i := dim; i < len(input); i++ {
		input[i] = -input[i]
	}
	output := make([]float32, len(input))
	if ok, err := inklingMetalExpertsPrefill(t.Context(), metal, moe, [][]float32{input[:dim], input[dim:]}, input, output, &gpu); !ok || err != nil {
		t.Fatalf("Metal batch failed: %s %v", MetalError(), err)
	}
	check(output[:dim], input[:dim])
	check(output[dim:], input[dim:])
}

func TestQwen4MetalResidentExperts(t *testing.T) {
	if !MetalAvailable() {
		t.Skipf("Metal unavailable: %s", MetalError())
	}
	for _, formats := range []struct{ gate, down GGMLType }{
		{GGMLTypeIQ4_XS, GGMLTypeQ4_K},
		{GGMLTypeQ4_K, GGMLTypeQ4_K},
		{GGMLTypeQ4_K, GGMLTypeQ6_K},
	} {
		t.Run(formats.gate.String()+"/"+formats.down.String(), func(t *testing.T) {
			testQwen4MetalResidentExperts(t, formats.gate, formats.down)
		})
	}
}

func testQwen4MetalResidentExperts(t *testing.T, gateType, downType GGMLType) {
	t.Helper()
	const dim, hidden = 512, 512
	moe, x := qwen4MetalTestWeights(t, dim, hidden, gateType, downType)
	moe.Scale = 1.375
	metal := prepareQwen4MetalExperts(moe, true)
	if metal == nil {
		t.Fatalf("could not prepare mmap expert banks: %s", MetalError())
	}
	t.Cleanup(func() { releaseInklingMetalExperts(metal) })
	// Several logits would round to 1 after the Inkling sigmoid. Two are
	// tied at the top-k cutoff, which exercises the CPU's strict comparison.
	clear(moe.Router.F32)
	for i, logit := range [...]float32{23, 18, 30, 30, 33, 24, 18, 21, 32} {
		moe.Router.F32[i*dim] = logit
	}
	for _, batch := range []int{1, 5} {
		in := make([]float32, batch*dim)
		out := make([]float32, len(in))
		for i := range batch {
			copy(in[i*dim:], x)
			in[i*dim] = [...]float32{1, -0.5, 0, 0.125, -1}[i]
		}
		if !metalbackend.MatvecQwen4RoutedExperts(metal.bank, moe.Router.F32, in, batch, moe.ExpertUsed, moe.Scale, out) {
			t.Fatalf("resident GPU routing failed for batch %d: %s", batch, MetalError())
		}
		var cpu DecodeBuffer
		for i := range batch {
			start := i * dim
			withQ8Activations(false, func() { sparseMoEForward(moe, in[start:start+dim], &cpu) })
			for j, expected := range cpu.Proj {
				got := out[start+j]
				if diff := math.Abs(float64(got - expected)); math.IsNaN(diff) || diff > 4e-5*max(1, math.Abs(float64(expected))) {
					t.Fatalf("batch %d input %d output %d: Metal=%g CPU=%g (diff %g)", batch, i, j, got, expected, diff)
				}
			}
		}
	}
}

func BenchmarkQwen4MetalSelectedExperts(b *testing.B) {
	if !MetalAvailable() {
		b.Skipf("Metal unavailable: %s", MetalError())
	}
	moe, x := qwen4MetalTestWeights(b, 2048, 512, GGMLTypeIQ4_XS, GGMLTypeQ4_K)
	metal := prepareQwen4MetalExperts(moe, true)
	if metal == nil {
		b.Fatalf("could not prepare mmap expert banks: %s", MetalError())
	}
	b.Cleanup(func() { releaseInklingMetalExperts(metal) })
	b.Run("CPU", func(b *testing.B) {
		var buf DecodeBuffer
		sparseMoEForward(moe, x, &buf)
		b.ReportAllocs()
		for b.Loop() {
			sparseMoEForward(moe, x, &buf)
		}
	})
	b.Run("Metal", func(b *testing.B) {
		var buf DecodeBuffer
		b.ReportAllocs()
		for b.Loop() {
			if !inklingMetalExperts(metal, moe, x, &buf) {
				b.Fatalf("Metal projection failed: %s", MetalError())
			}
		}
	})
}
