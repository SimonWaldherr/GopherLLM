package engine

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"os"
	"slices"
	"testing"
	"time"
)

// BenchmarkVoxtralStreamCheckpoint times a complete streaming session with a
// local GGUF and mono 16 kHz float32 PCM. Model loading is excluded.
func BenchmarkVoxtralStreamCheckpoint(b *testing.B) {
	path, clip := os.Getenv("GOPHERLLM_VOXTRAL_MODEL"), os.Getenv("GOPHERLLM_VOXTRAL_PCM")
	if path == "" || clip == "" {
		b.Skip("set GOPHERLLM_VOXTRAL_MODEL and GOPHERLLM_VOXTRAL_PCM")
	}
	raw, err := os.ReadFile(clip)
	if err != nil {
		b.Fatal(err)
	}
	if len(raw) == 0 || len(raw)%4 != 0 {
		b.Fatal("expected 16 kHz mono float32 little-endian PCM")
	}
	pcm := make([]float32, len(raw)/4)
	for i := range pcm {
		pcm[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	setPerformanceThreads(b, 8)
	ctx := context.Background()
	model, err := OpenVoxtral(ctx, path)
	if err != nil {
		b.Fatal(err)
	}
	defer model.Close()

	type sample struct {
		snapshots   []string
		first, push time.Duration
		stride      int
	}
	run := func() sample {
		var m sample
		opened := time.Now()
		s, err := model.NewSession(ctx)
		if err != nil {
			b.Fatal(err)
		}
		defer s.Close()
		start := time.Now()
		var result string
		const chunk = VoxtralSampleRate / 5
		for off := 0; off < len(pcm); off += chunk {
			result, err = s.Push(ctx, pcm[off:min(off+chunk, len(pcm))], false)
			if err != nil {
				b.Fatal(err)
			}
			if result != "" && m.first == 0 {
				m.first = time.Since(opened)
			}
			m.snapshots = append(m.snapshots, result)
		}
		result, err = s.Push(ctx, nil, true)
		if err != nil {
			b.Fatal(err)
		}
		m.push = time.Since(start)
		if m.first == 0 {
			m.first = time.Since(opened)
		}
		m.snapshots = append(m.snapshots, result)
		m.stride = s.audio.encoder.stride
		return m
	}
	warm := run()
	want := warm.snapshots[len(warm.snapshots)-1]
	if want == "" {
		b.Fatal("empty transcript")
	}
	var first, push time.Duration
	var capacity int
	b.ResetTimer()
	for range b.N {
		got := run()
		if !slices.Equal(got.snapshots, warm.snapshots) {
			b.Fatal("transcript changed across sessions")
		}
		push += got.push
		first += got.first
		capacity = max(capacity, got.stride)
	}
	b.StopTimer()
	b.ReportMetric(float64(push.Nanoseconds())/float64(b.N), "ns/push+flush")
	b.ReportMetric(float64(first.Nanoseconds())/float64(b.N), "ns/first-text")
	b.ReportMetric(float64(len(pcm))*float64(b.N)/VoxtralSampleRate/push.Seconds(), "audio-s/s")
	b.ReportMetric(float64(capacity), "kv-frames/head")
	b.Logf("PCM %.2f sec; transcript %x, %d bytes; encoder layers %d, window %d, heads %d, width %d; Metal %t",
		float64(len(pcm))/VoxtralSampleRate, sha256.Sum256([]byte(want)), len(want), len(model.source.weights.Encoder.Layers),
		model.source.cfg.Encoder.SlidingWindow, model.source.cfg.Encoder.NHeads, model.source.cfg.Encoder.HeadDim, MetalAvailable())
}

// BenchmarkVoxtralSessionStartup isolates the fixed silence prefix from
// checkpoint loading, microphone input and teardown.
func BenchmarkVoxtralSessionStartup(b *testing.B) {
	path := os.Getenv("GOPHERLLM_VOXTRAL_MODEL")
	if path == "" {
		b.Skip("set GOPHERLLM_VOXTRAL_MODEL")
	}
	setPerformanceThreads(b, 8)
	model, err := OpenVoxtral(b.Context(), path)
	if err != nil {
		b.Fatal(err)
	}
	defer model.Close()
	warmup, err := model.NewSession(b.Context())
	if err != nil {
		b.Fatal(err)
	}
	warmup.Close()
	if model.silence.audio == nil {
		b.Skip("silence prefix exceeds cache budget")
	}
	if p := model.silence.decoder; p != nil {
		b.Logf("cached %d decoder positions in %d bytes", p.steps, 2*len(p.k)*p.width*p.steps*4)
	}
	for _, name := range []string{"uncached", "reuse"} {
		b.Run(name, func(b *testing.B) {
			var prefix *voxtralSilencePrefix
			if name == "reuse" {
				prefix = &model.silence
			}
			for b.Loop() {
				s, err := model.newSession(b.Context(), prefix)
				if err != nil {
					b.Fatal(err)
				}
				b.StopTimer()
				s.Close()
				b.StartTimer()
			}
		})
	}
}
