//go:build darwin && cgo && metal

package engine

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func testMetalQ4_1Weight(t *testing.T, data []byte, rows, cols int, borrow bool) Weight {
	t.Helper()
	handle := metalbackend.PrepareQ4_1(data, rows, cols, borrow)
	if handle == nil {
		t.Fatal(MetalError())
	}
	t.Cleanup(func() { metalbackend.Release(handle) })
	return Weight{Raw: data, Type: GGMLTypeQ4_1, Rows: rows, Cols: cols,
		Metal: &MetalWeight{packed: handle, typ: GGMLTypeQ4_1, rows: rows, cols: cols}}
}

func testQ4_1Rows(rng *rand.Rand, rows, cols int) []byte {
	raw := make([]byte, 0, rows*(cols/32*20))
	for range rows {
		raw = append(raw, randomQ4_1Row(rng, cols)...)
	}
	return raw
}

func TestMetalQ4_1Projection(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	const rows, cols = 37, 288
	rng := rand.New(rand.NewSource(432))
	const offset = 32
	path := filepath.Join(t.TempDir(), "q4_1.weights")
	if err := os.WriteFile(path, append(make([]byte, offset), testQ4_1Rows(rng, rows, cols)...), 0600); err != nil {
		t.Fatal(err)
	}
	mapped, err := OpenMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mapped.Close() })
	w := testMetalQ4_1Weight(t, mapped.Bytes()[offset:], rows, cols, true)
	cpu := w
	cpu.Metal = nil
	for _, batch := range []int{1, 3, 8, 17} {
		input := randomExpertInput(batch*cols, int64(batch))
		got := make([]float32, batch*rows)
		if !matvecMetalPackedBatch(w.Metal, input, got, batch) {
			t.Fatal("Q4_1 batch projection failed:", MetalError())
		}
		for i := range batch {
			x := input[i*cols : (i+1)*cols]
			want := cpu.Matvec(x)
			assertMetalMatvecClose(t, got[i*rows:(i+1)*rows], want)
			assertMetalMatvecClose(t, w.Matvec(x), want)
		}
	}
}

func checkMetalPackedGroup(t *testing.T, q, k, v Weight, x []float32) {
	t.Helper()
	q.hadamard, k.hadamard, v.hadamard = nil, nil, nil
	qRef, kRef, vRef := q.Matvec(x), k.Matvec(x), v.Matvec(x)
	exact := func(got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("group projection length %d, want %d", len(got), len(want))
		}
		for i, value := range want {
			if !finite32(value) || math.Float32bits(value) != math.Float32bits(got[i]) {
				t.Fatalf("projection %d: grouped=%g, single=%g", i, got[i], value)
			}
		}
	}
	var a, b, c []float32
	if !matvecMetalPackedGroup(q.Metal, k.Metal, nil, x, &a, &b, nil) {
		t.Fatal("packed pair did not run:", MetalError())
	}
	exact(a, qRef)
	exact(b, kRef)
	if !matvecMetalPackedGroup(q.Metal, k.Metal, v.Metal, x, &a, &b, &c) {
		t.Fatal("packed triple did not run:", MetalError())
	}
	exact(a, qRef)
	exact(b, kRef)
	exact(c, vRef)

	const batch = 5
	var input []float32
	var xs [][]float32
	reuseBatchViews(&input, &xs, batch, q.Cols)
	copy(input, randomExpertInput(len(input), 4243))
	weights := []Weight{q, k, v}
	slabs := make([][]float32, len(weights))
	outs := make([][][]float32, len(weights))
	for i, w := range weights {
		reuseBatchViews(&slabs[i], &outs[i], batch, w.Rows)
	}
	for _, count := range []int{2, 3} {
		if !tryMatvecMetalPackedBatchGroup(weights[:count], xs, outs[:count], input, slabs[:count]) {
			t.Fatalf("packed group of %d did not batch project: %s", count, MetalError())
		}
		for i, w := range weights[:count] {
			want := make([]float32, batch*w.Rows)
			if !matvecMetalPackedBatch(w.Metal, input, want, batch) {
				t.Fatal("individual packed batch did not run:", MetalError())
			}
			exact(slabs[i], want)
		}
	}
}

func TestMetalQ4_1ProjectionGroup(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	const cols = 96
	rng := rand.New(rand.NewSource(613))
	q := testMetalQ4_1Weight(t, testQ4_1Rows(rng, 27, cols), 27, cols, false)
	k := testMetalQ4_1Weight(t, testQ4_1Rows(rng, 9, cols), 9, cols, false)
	v := testMetalQ4_1Weight(t, testQ4_1Rows(rng, 11, cols), 11, cols, false)
	checkMetalPackedGroup(t, q, k, v, randomExpertInput(cols, 4242))
}

func TestMetalQ4_1SwiGLU(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	const dim, hidden = 96, 64
	rng := rand.New(rand.NewSource(314))
	gate := testMetalQ4_1Weight(t, testQ4_1Rows(rng, hidden, dim), hidden, dim, false)
	up := testMetalQ4_1Weight(t, testQ4_1Rows(rng, hidden, dim), hidden, dim, false)
	down := testMetalQ4_1Weight(t, testQ4_1Rows(rng, dim, hidden), dim, hidden, false)
	checkMetalAffineSwiGLU(t, gate, up, down)
}

func checkMetalAffineSwiGLU(t *testing.T, gate, up, down Weight) {
	t.Helper()
	const batch = 5
	dim, hidden := gate.Cols, gate.Rows
	x := randomExpertInput(batch*dim, 4441)
	var out []float32
	if !matvecMetalSwiGLUDecodeBatchInto(gate.Metal, up.Metal, down.Metal, x, batch, &out) {
		t.Fatal("affine SwiGLU declined:", MetalError())
	}
	gate.Metal, up.Metal, down.Metal = nil, nil, nil
	activation, want := make([]float32, hidden), make([]float32, dim)
	for i := range batch {
		input := x[i*dim : (i+1)*dim]
		ga, ua := gate.Matvec(input), up.Matvec(input)
		for j := range activation {
			activation[j] = ga[j] / float32(1+math.Exp(-float64(ga[j]))) * ua[j]
		}
		down.MatvecInto(activation, &want)
		assertMetalMatvecClose(t, out[i*dim:(i+1)*dim], want)
	}
}

func TestMetalQ4_1TiedGreedyHead(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	const rows, cols = 4, 32
	raw := make([]byte, rows*20)
	for i, bias := range []uint16{0x4000, 0x4000, 0x3c00, 0xbc00} {
		binary.LittleEndian.PutUint16(raw[i*20+2:], bias)
	}
	w := testMetalQ4_1Weight(t, raw, rows, cols, false)
	weights := ModelWeights{Output: w, TokenEmbd: w}
	buf := DecodeBuffer{XN: make([]float32, cols)}
	for i := range buf.XN {
		buf.XN[i] = 1
	}
	for _, tc := range []struct {
		recent []uint32
		want   uint32
	}{
		{nil, 0},
		{[]uint32{0}, 1},
		{[]uint32{0, 0, 1, 999}, 1},
	} {
		got, ok := argmaxOutputTokenPenalizedInto(Config{LogitScale: 1}, weights, &buf, tc.recent, 2, nil)
		if !ok || got != tc.want {
			t.Fatalf("recent %v: got %d/%t, want %d", tc.recent, got, ok, tc.want)
		}
	}
}

func TestMetalQ4_1Resident(t *testing.T) {
	for _, arch := range []string{"mistral", "llama", "qwen3"} {
		t.Run(arch, func(t *testing.T) { testMetalQ4_1Resident(t, arch) })
	}
}

func testMetalQ4_1Resident(t *testing.T, arch string) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	t.Setenv("GOPHERLLM_METAL_WHOLE_PREFILL", "1")
	if arch == "qwen3" {
		// Exercise the compact schedule on the small CPU parity fixture.
		t.Setenv("GOPHERLLM_METAL_QWEN3_DECODE", "1")
	}
	c, cpu, gpu := metalPrefillFixture(t, arch)
	rng := rand.New(rand.NewSource(790))
	replace := func(ref, device *Weight) {
		raw := testQ4_1Rows(rng, ref.Rows, ref.Cols)
		for i := 0; i < len(raw); i += 20 {
			raw[i+1], raw[i+3] = 0x14, 0xa0
		}
		*device = testMetalQ4_1Weight(t, raw, ref.Rows, ref.Cols, false)
		*ref = *device
		ref.Metal = nil
	}
	replace(&cpu.Output, &gpu.Output)
	for i := range cpu.Layers {
		a, b := &cpu.Layers[i], &gpu.Layers[i]
		replace(&a.WQ, &b.WQ)
		replace(&a.WK, &b.WK)
		replace(&a.WV, &b.WV)
		replace(&a.WO, &b.WO)
		replace(&a.W1, &b.W1)
		replace(&a.W3, &b.W3)
		replace(&a.W2, &b.W2)
	}
	ck, cb := metalPrefillBuffer(t, c, 96)
	gk, gb := metalPrefillBuffer(t, c, 96)
	var got, want []float32
	// Exercise the vector crossover, short tile, wide tile with a tail,
	// and a rewind to a narrow tile before continuing with decode.
	for _, n := range []int{5, 6, 16, 81, 17} {
		tokens := metalPrefillTokens(n)
		ForwardBatchInto(c, cpu, ck, cb, tokens, 0, true, &want)
		ForwardBatchInto(c, gpu, gk, gb, tokens, 0, true, &got)
		if gb.metalDense == nil || gb.metalDense.decoder.PrefillScratchBytes() == 0 {
			t.Fatal("Q4_1 resident prefill inactive")
		}
		assertMetalFiniteClose(t, got, want)
		checkMetalPrefillKV(t, gk, ck, n)
	}
	for pos := 17; pos < 24; pos++ {
		token := uint32(pos % c.VocabSize)
		ForwardInto(c, cpu, ck, cb, token, pos, &want)
		var next uint32
		if !tryMetalDenseStep(c, gpu, gk, gb, token, pos, &got, nil, 1, &next) {
			t.Fatal("Q4_1 resident decode inactive", MetalError())
		}
		assertMetalFiniteClose(t, got, want)
		if next != argmaxFiniteToken(want) {
			t.Fatalf("greedy token differs at %d", pos)
		}
	}
	// Verification also projects a batch through the packed vocabulary.
	tokens := metalPrefillTokens(4)
	var predictions []uint32
	_, ok, err := tryMetalDenseVerify(t.Context(), c, gpu, gk, gb, tokens, 24, make([][]uint32, len(tokens)), 1, &predictions)
	if !ok || err != nil {
		t.Fatalf("Q4_1 verification declined: %v", err)
	}
	for i, token := range tokens {
		ForwardInto(c, cpu, ck, cb, token, 24+i, &want)
		if predictions[i] != argmaxFiniteToken(want) {
			t.Fatalf("verification differs at %d", 24+i)
		}
	}
	checkMetalPrefillKV(t, gk, ck, 24+len(tokens))
}

// Compare both Metal paths on the same mapping with independent KV histories.
// Feed identical input tokens even if rounding changes a greedy decision.
func TestMetalQ4_1MistralCheckpoint(t *testing.T) {
	path := os.Getenv("GOPHERLLM_MISTRAL_AFFINE_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_MISTRAL_AFFINE_MODEL to a converted Mistral GGUF")
	}
	setPerformanceThreads(t, 8)
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, Prefault: MmapPrefaultNone})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	if r.kind != loadedStandard || r.standard.Layers[0].WQ.Type != GGMLTypeQ4_1 {
		t.Fatal("requires Q4_1 projections")
	}
	t.Run("grouped", func(t *testing.T) { compareMistralDecode(t, r, false) })
	t.Run("vector", func(t *testing.T) { compareMistralDecode(t, r, true) })
	t.Run("prefill", func(t *testing.T) { compareMistralPrefill(t, r) })
}

// The vector comparison keeps the decoder resident on both sides.
func compareMistralDecode(t *testing.T, r *Runner, vector bool) {
	old := metalDenseDecodeEnabled
	defer func() { metalDenseDecodeEnabled = old }()
	prompt := r.tok.Encode("The capital of France is")
	const steps = 24
	var cache [2]*KVCache
	var buffer [2]*DecodeBuffer
	var logits [2][]float32
	var times [2][]time.Duration
	for i := range cache {
		cache[i], buffer[i] = metalPrefillBuffer(t, r.config, len(prompt)+steps)
		buffer[i].metalMapping = r.metalMapping
	}
	var next [2]uint32
	matches := 0
	baseline := "grouped"
	if vector {
		baseline = "one row"
	}
	for pos := 0; pos < len(prompt)+steps; pos++ {
		input := next[0]
		if pos < len(prompt) {
			input = prompt[pos]
		}
		for _, i := range []int{pos % 2, 1 - pos%2} {
			metalDenseDecodeEnabled = vector || i == 1
			if vector {
				t.Setenv("GOPHERLLM_METAL_DENSE_VECTOR", []string{"0", ""}[i])
			}
			start := time.Now()
			id, selected := r.forwardGreedyToken(cache[i], buffer[i], input, pos, nil, 1, &logits[i])
			if !selected {
				id = argmaxFiniteToken(logits[i])
			}
			elapsed := time.Since(start)
			if pos >= len(prompt) {
				times[i] = append(times[i], elapsed)
			}
			next[i] = id
			if (buffer[i].metalDense != nil) != metalDenseDecodeEnabled {
				t.Fatalf("unexpected dense activation in mode %d", i)
			}
		}
		if next[0] == next[1] {
			matches++
		}
	}
	t.Logf("%d of %d greedy choices matched, %s %.2f steps/s, resident %.2f steps/s", matches, len(prompt)+steps, baseline, 1/specABDuration(times[0]).Seconds(), 1/specABDuration(times[1]).Seconds())
	if matches != len(prompt)+steps {
		t.Fatal("greedy predictions diverged")
	}
}

// Compare complete prompt evaluations on the same mapping. Include the
// vocabulary projection so the checked logits come from the timed path.
func compareMistralPrefill(t *testing.T, r *Runner) {
	const prompt = "The steam engine at the museum has a large flywheel and two brass cylinders. " +
		"A guide demonstrates how hot steam pushes a piston and turns the wheel. " +
		"Describe in detail how the mechanism converts heat into motion, then explain why the wheel " +
		"keeps turning when the piston changes direction. Give an example of a modern machine that " +
		"works on a similar principle. Explain the similarities using everyday language and avoid " +
		"technical terms whenever possible."
	tokens := r.tok.Encode(prompt)
	if len(tokens) < 64 {
		t.Fatalf("need 64 prompt tokens, got %d", len(tokens))
	}
	k, b := r.generationWorkspace(len(tokens))
	for _, n := range []int{6, 16, 32, 64} {
		var times [2][]time.Duration
		var logits [2][]float32
		for i, mode := range []int{0, 1, 1, 0, 0, 1, 1, 0} {
			t.Setenv("GOPHERLLM_METAL_MATRIX", []string{"0", ""}[mode])
			start := time.Now()
			err := r.prefillBatchedAt(t.Context(), k, b, tokens[:n], 0, &logits[mode])
			elapsed := time.Since(start)
			if err != nil {
				t.Fatal(err)
			}
			if b.metalDense == nil || b.metalDense.decoder.PrefillScratchBytes() == 0 {
				t.Fatal("resident prefill inactive")
			}
			if i >= 2 {
				times[mode] = append(times[mode], elapsed)
			}
		}
		relative := checkAttentionRelativeL2(t, logits[1], logits[0])
		if argmaxFiniteToken(logits[1]) != argmaxFiniteToken(logits[0]) {
			t.Errorf("prefill greedy choice differs at %d tokens", n)
		}
		t.Logf("%d tokens: packed %v, tiled %v, relative logit L2 %.3g", n, specABDuration(times[0]), specABDuration(times[1]), relative)
	}
}

func TestMetalMLXAffine8(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	const rows, cols = 37, 288
	rng := rand.New(rand.NewSource(913))
	makeWeight := func(rows, cols int) Weight {
		raw := make([]byte, rows*cols/32*40)
		for pos := 0; pos < len(raw); pos += 40 {
			binary.LittleEndian.PutUint32(raw[pos:], math.Float32bits((rng.Float32()-.5)*.02))
			binary.LittleEndian.PutUint32(raw[pos+4:], math.Float32bits(rng.Float32()-.5))
			rng.Read(raw[pos+8 : pos+40])
		}
		handle := metalbackend.PrepareMLX8(raw, rows, cols, false)
		if handle == nil {
			t.Fatal(MetalError())
		}
		t.Cleanup(func() { metalbackend.Release(handle) })
		gpu := &MetalWeight{packed: handle, typ: mlxAffine8, rows: rows, cols: cols}
		return Weight{Raw: raw, Type: mlxAffine8, Rows: rows, Cols: cols, Metal: gpu}
	}
	checkMetalAffineSwiGLU(t, makeWeight(64, 96), makeWeight(64, 96), makeWeight(96, 64))
	cpu := makeWeight(rows, cols)
	checkMetalPackedGroup(t, cpu, makeWeight(7, cols), makeWeight(9, cols), randomExpertInput(cols, 149))
	gpu := cpu.Metal
	cpu.Metal = nil
	for _, batch := range []int{1, 3, 8, 17} {
		input := randomExpertInput(batch*cols, int64(batch))
		got := make([]float32, batch*rows)
		if !matvecMetalPackedBatch(gpu, input, got, batch) {
			t.Fatal(MetalError())
		}
		for i := range batch {
			assertMetalMatvecClose(t, got[i*rows:(i+1)*rows], cpu.Matvec(input[i*cols:(i+1)*cols]))
		}
	}
}

// Compare the automatic schedule with the original four-row kernel using
// identical prefixes and independent KV caches on a single model mapping.
func TestMetalQwen3AffineCheckpoint(t *testing.T) {
	path := os.Getenv("GOPHERLLM_QWEN3_AFFINE_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_QWEN3_AFFINE_MODEL to Qwen3-0.6B-4bit")
	}
	setPerformanceThreads(t, 8)
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	c := r.config
	if c.Arch != "qwen3" || c.Dim != 1024 || c.NLayers != 28 || r.standard.Output.Type != GGMLTypeQ4_1 {
		t.Fatal("requires Qwen3-0.6B with a Q4_1 output matrix")
	}
	prompt := r.tok.Encode("List the integers from 1 to 200 in order.")
	// Cross both short attention boundaries (128 and 256 positions).
	const steps = 256
	var cache [2]*KVCache
	var buf [2]*DecodeBuffer
	var logits [2][]float32
	var elapsed [2][]time.Duration
	for i := range cache {
		cache[i], buf[i] = metalPrefillBuffer(t, c, len(prompt)+steps)
		buf[i].metalMapping = r.metalMapping
	}
	var token uint32
	// Keep the control on the original resident schedule. The compact
	// Qwen3 route selects its own three-layer split and unrolled loops.
	t.Setenv("GOPHERLLM_METAL_DENSE_OVERLAP", "0")
	t.Setenv("GOPHERLLM_METAL_DENSE_UNROLL", "0")
	for pos := 0; pos < len(prompt)+steps; pos++ {
		if pos < len(prompt) {
			token = prompt[pos]
		}
		var next [2]uint32
		for _, i := range []int{pos % 2, 1 - pos%2} {
			t.Setenv("GOPHERLLM_METAL_QWEN3_DECODE", [2]string{"0", ""}[i])
			start := time.Now()
			if !tryMetalDenseStep(c, r.standard, cache[i], buf[i], token, pos, &logits[i], nil, 1, &next[i]) {
				t.Fatal("resident decode inactive:", MetalError())
			}
			if pos >= len(prompt) {
				elapsed[i] = append(elapsed[i], time.Since(start))
			}
		}
		if next[0] != next[1] {
			t.Fatalf("step %d: greedy tokens %v", pos, next)
		}
		metalDenseMemoryExact(t, "Qwen3 logits", logits[1], logits[0])
		token = next[0]
	}
	checkMetalPrefillKV(t, cache[1], cache[0], len(prompt)+steps)
	t.Logf("full-logit steps/s: four rows %.2f, automatic %.2f", 1/specABDuration(elapsed[0]).Seconds(), 1/specABDuration(elapsed[1]).Seconds())
}
