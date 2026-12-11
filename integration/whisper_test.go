package integration_test

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/SimonWaldherr/GopherLLM/internal/audioinput"
	"github.com/SimonWaldherr/GopherLLM/speech"
)

func whisperBaseFixture(t testing.TB) (string, []float32) {
	t.Helper()
	model, audio := os.Getenv("GOPHERLLM_WHISPER_MODEL"), os.Getenv("GOPHERLLM_WHISPER_WAV")
	if model == "" || audio == "" {
		t.Skip("set GOPHERLLM_WHISPER_MODEL to multilingual Base F16 and GOPHERLLM_WHISPER_WAV to the German FLEURS 0015 clip")
	}
	raw, err := os.ReadFile(audio)
	if err != nil {
		t.Fatal(err)
	}
	samples, err := audioinput.Decode16kMonoWAV(raw, 30)
	if err != nil {
		t.Fatal(err)
	}
	return model, samples
}

func TestNativeWhisperBase(t *testing.T) {
	model, samples := whisperBaseFixture(t)
	ctx := context.Background()
	for _, language := range []string{"auto", "de"} {
		t.Run(language, func(t *testing.T) {
			r, err := speech.Open(ctx, model, speech.Options{Backend: speech.Whisper, Language: language}, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			for range 2 {
				start := time.Now()
				text, err := r.Transcribe(ctx, samples)
				const expected = "diese paare können sich für einen adoptionsplan für ihr baby entscheiden"
				if err != nil || strings.TrimRight(strings.ToLower(text), ".") != expected {
					t.Fatalf("transcription %q, error %v", text, err)
				}
				t.Logf("%v: %s", time.Since(start), text)
			}
			if text, err := r.Transcribe(ctx, make([]float32, 16000)); err != nil || text != "" {
				t.Fatalf("silence produced %q, error %v", text, err)
			}
		})
	}
}

func BenchmarkNativeWhisperBase(b *testing.B) {
	model, samples := whisperBaseFixture(b)
	ctx := context.Background()
	for _, language := range []string{"auto", "de"} {
		b.Run(language, func(b *testing.B) {
			r, err := speech.Open(ctx, model, speech.Options{Backend: speech.Whisper, Language: language}, nil)
			if err != nil {
				b.Fatal(err)
			}
			defer r.Close()
			if _, err := r.Transcribe(ctx, samples); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := r.Transcribe(ctx, samples); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
