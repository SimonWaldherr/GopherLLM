package engine

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"os"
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

	run := func() (string, time.Duration, int) {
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
		}
		result, err = s.Push(ctx, nil, true)
		if err != nil {
			b.Fatal(err)
		}
		return result, time.Since(start), s.audio.encoder.stride
	}
	b.ResetTimer()
	want, _, _ := run()
	if want == "" {
		b.Fatal("empty transcript")
	}
	var push time.Duration
	var capacity int
	b.ResetTimer()
	for range b.N {
		got, elapsed, stride := run()
		if got != want {
			b.Fatal("transcript changed across sessions")
		}
		push += elapsed
		capacity = max(capacity, stride)
	}
	b.StopTimer()
	b.ReportMetric(float64(push.Nanoseconds())/float64(b.N), "ns/push+flush")
	b.ReportMetric(float64(capacity), "kv-frames/head")
	b.Logf("PCM %.2f sec; transcript %x, %d bytes; encoder layers %d, window %d, heads %d, width %d; Metal %t",
		float64(len(pcm))/VoxtralSampleRate, sha256.Sum256([]byte(want)), len(want), len(model.source.weights.Encoder.Layers),
		model.source.cfg.Encoder.SlidingWindow, model.source.cfg.Encoder.NHeads, model.source.cfg.Encoder.HeadDim, MetalAvailable())
}
