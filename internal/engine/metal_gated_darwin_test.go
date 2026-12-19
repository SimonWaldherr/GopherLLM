//go:build darwin && cgo && metal

package engine

import (
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

// Exercise mixed local/global attention and dense/routed transitions with
// real packed, file-backed tensors. No downloaded model or tokenizer needed.
func TestMetalGatedDecoder(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	old := metalDenseDecodeEnabled
	metalDenseDecodeEnabled = true
	t.Cleanup(func() { metalDenseDecodeEnabled = old })
	for _, key := range []string{"DENSE_SHARED_KV", "DENSE_F16_KV", "DENSE_PREFILL", "WHOLE_PREFILL"} {
		t.Setenv("GOPHERLLM_METAL_"+key, "1")
	}
	for _, arch := range []string{museArch, miniCPM5Arch} {
		t.Run(arch, func(t *testing.T) { testMetalGatedDecoder(t, arch) })
	}
}

func testMetalGatedDecoder(t *testing.T, arch string) {
	const dim, hidden, q, vocab = 256, 512, 512, 32
	c := Config{Arch: arch, Dim: dim, HiddenDim: hidden, NLayers: 2, NHeads: 4, NKVHeads: 2, HeadDim: 128, ValueDim: 128, KVDim: dim, KVMul: 2, VocabSize: vocab, RopeTheta: 5000000, RopeDimensionCount: 128, RMSNormEps: 1e-6, EmbeddingScale: 1, ResidualScale: 1, LogitScale: 1}
	if arch == museArch {
		c.SlidingWindow, c.SWAPattern, c.RopeThetaSWA = 4, []bool{true, false}, 10000
	} else {
		c.NLayers, c.LeadingDenseBlockCount = 3, 1
		c.ExpertFeedForwardDim, c.ExpertCount, c.ExpertUsedCount = dim, 51, 16
	}
	rng := rand.New(rand.NewSource(468))
	vector := func(n int, offset, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = offset + scale*float32(rng.NormFloat64())
		}
		return v
	}
	norm := func(n int) []float32 { return vector(n, 1, .05) }
	bank := func(rows, cols, experts int, typ GGMLType) ExpertWeight {
		e := quantExpertWeightForTest(typ, cols, rows, experts, rng.Int63())
		raw := e.Weight.Raw
		if typ == GGMLTypeQ4_K {
			for b := 0; b < len(raw); b += 144 {
				raw[b+1], raw[b+3] = 0x08, 0x04
			}
		} else {
			for b := 0; b < len(raw); b += 210 {
				raw[b+209] = 0x04
			}
		}
		return e
	}
	packed := func(rows, cols int) Weight { return bank(rows, cols, 1, GGMLTypeQ4_K).Weight }
	w := ModelWeights{TokenEmbd: Weight{F32: vector(vocab*dim, 0, .2), Rows: vocab, Cols: dim}, OutputNorm: norm(dim), Output: packed(vocab, dim), Layers: make([]LayerWeights, c.NLayers)}
	planes := []*Weight{&w.Output}
	for i := range w.Layers {
		l := &w.Layers[i]
		gate := packed(q, dim)
		*l = LayerWeights{AttnNorm: norm(dim), FFNNorm: norm(dim), attnGate: &gate, WQ: packed(q, dim), WK: packed(dim, dim), WV: packed(dim, dim), WO: packed(dim, q)}
		planes = append(planes, l.attnGate, &l.WQ, &l.WK, &l.WV, &l.WO)
		if arch == museArch {
			l.AttnQNorm, l.AttnKNorm = norm(128), norm(128)
			l.PostAttnNorm, l.PostFFNNorm = norm(dim), norm(dim)
		}
		if arch == museArch || i == 0 {
			l.W1, l.W3, l.W2 = packed(hidden, dim), packed(hidden, dim), packed(dim, hidden)
			planes = append(planes, &l.W1, &l.W3, &l.W2)
			continue
		}
		sg, su, sd := packed(dim, dim), packed(dim, dim), packed(dim, dim)
		downType := GGMLTypeQ4_K
		if i == 2 {
			downType = GGMLTypeQ6_K
		}
		m := &SparseMoEWeights{
			Router:               Weight{F32: vector(c.ExpertCount*dim, 0, .01), Rows: c.ExpertCount, Cols: dim},
			RouterCorrectionBias: vector(c.ExpertCount, 0, .1), ExpertUsed: c.ExpertUsedCount, NormalizeTopK: true, RoutingSigmoid: true, GroupCount: 1, GroupUsed: 1, Scale: 3.66,
			SharedAlways: true, SharedGate: &sg, SharedUp: &su, SharedDown: &sd,
			Gate: bank(dim, dim, c.ExpertCount, GGMLTypeQ4_K), Up: bank(dim, dim, c.ExpertCount, GGMLTypeQ4_K), Down: bank(dim, dim, c.ExpertCount, downType),
		}
		l.MoE = m
		planes = append(planes, &sg, &su, &sd, &m.Gate.Weight, &m.Up.Weight, &m.Down.Weight)
	}
	path := filepath.Join(t.TempDir(), "weights")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range planes {
		if _, err := f.Write(p.Raw); err != nil {
			f.Close()
			t.Fatal(err)
		}
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	mapped, err := OpenMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer mapped.Close()
	rest := mapped.Bytes()
	for _, p := range planes {
		p.Raw, rest = rest[:len(p.Raw)], rest[len(p.Raw):]
	}
	gpu := w
	gpu.Layers = append([]LayerWeights(nil), w.Layers...)
	bind := func(p *Weight) {
		p.Metal = &MetalWeight{q4: metalbackend.PrepareQ4K(p.Raw, p.Rows, p.Cols, true)}
		if p.Metal.q4 == nil {
			t.Fatal(MetalError())
		}
	}
	bind(&gpu.Output)
	defer releaseMetalWeight(gpu.Output.Metal)
	for i := range gpu.Layers {
		l := &gpu.Layers[i]
		if l.MoE == nil {
			bind(&l.W1)
			defer releaseMetalWeight(l.W1.Metal)
		}
	}
	if arch == miniCPM5Arch {
		r := &Runner{kind: loadedStandard, arch: arch, config: c, standard: gpu}
		if !r.canBatchPrefill() {
			t.Fatal("MiniCPM5 Metal prefill disabled")
		}
		r.standard = w
		if r.canBatchPrefill() {
			t.Fatal("MiniCPM5 scalar decoder should prefill token by token")
		}
	}
	for _, format := range []string{"f32", "f16"} {
		t.Run(format, func(t *testing.T) {
			newCache := NewKVCache
			if format == "f16" {
				newCache = NewKVCacheF16
			}
			k, kg := newCache(c.NLayers, dim, dim, 128), newCache(c.NLayers, dim, dim, 128)
			b, bg := NewDecodeBuffer(c, 128, 2, 128), NewDecodeBuffer(c, 128, 2, 128)
			bg.metalMapping = mapped.Bytes()
			defer func() { bg.metalDense.close() }()
			if arch == miniCPM5Arch {
				m := gpu.Layers[1].MoE
				m.activity = &expertLayer{}
				enabled := metalDenseModelEligible(c, gpu)
				m.activity = nil
				if enabled {
					t.Fatal("resident routing would bypass expert telemetry")
				}
			}
			// Cross the 32-row expert scratch boundary, then append a short suffix.
			tokens := make([]uint32, 39)
			for i := range tokens {
				tokens[i] = uint32(i % vocab)
			}
			var got, want []float32
			start := 0
			for _, end := range []int{35, len(tokens)} {
				for pos := start; pos < end; pos++ {
					ForwardBodyInto(c, w, k, b, tokens[pos], pos)
				}
				ProjectLogitsInto(c, w, b, &want)
				if arch == miniCPM5Arch && format == "f32" && start == 0 {
					// The scalar fallback must route each row independently.
					ForwardBatchInto(c, w, newCache(c.NLayers, dim, dim, 128), NewDecodeBuffer(c, 128, 2, 128), tokens[:end], 0, true, &got)
					assertMetalFiniteClose(t, got, want)
				}
				ForwardBatchInto(c, gpu, kg, bg, tokens[start:end], start, true, &got)
				s := bg.metalDense
				if s == nil || s.decoder.PrefillScratchBytes() == 0 || s.borrowedWeightBytes == 0 || s.copiedWeightBytes != 0 {
					t.Fatal("missing mmap-backed Metal prefill", MetalError())
				}
				assertMetalFiniteClose(t, got, want)
				start = end
			}
			for pos := start; pos < start+3; pos++ {
				ForwardBodyInto(c, w, k, b, 3, pos)
				if !tryMetalDenseDecode(c, gpu, kg, bg, 3, pos) {
					t.Fatal("Metal decode failed", MetalError())
				}
				assertMetalFiniteClose(t, bg.XN, b.XN)
				ProjectLogitsInto(c, w, b, &want)
				id, ok := tryMetalDenseGreedy(c, gpu, kg, bg, 3, pos, nil, 1)
				if !ok || id != argmaxFiniteToken(want) {
					t.Fatalf("greedy token %d/%v, want %d", id, ok, argmaxFiniteToken(want))
				}
			}
			if format == "f32" {
				for i := range w.Layers {
					assertMetalFiniteClose(t, kg.K[i], k.K[i])
					assertMetalFiniteClose(t, kg.V[i], k.V[i])
				}
			}
		})
	}
}
