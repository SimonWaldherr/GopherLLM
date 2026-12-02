package engine

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

// Use the real packed dimensions without requiring a model download for
// projection benchmarks. Keep setup and quantized-weight allocation untimed.
func BenchmarkQwenImage21Projection(b *testing.B) {
	for _, shape := range [][2]int{{4096, 4096}, {12288, 4096}, {4096, 12288}} {
		for _, tokens := range []int{256, 288} {
			b.Run(fmt.Sprintf("%dx%d/tokens=%d", shape[0], shape[1], tokens), func(b *testing.B) {
				benchmarkImageQ8Projection(b, shape[0], shape[1], tokens, tokens)
			})
		}
	}
}

func benchmarkImageQ8Projection(b *testing.B, rows, cols, tokens, tile int) {
	raw := make([]byte, rows*cols/32*34)
	for block := 0; block < len(raw); block += 34 {
		raw[block+1] = 0x20 // F16 scale 1/128.
		for j := 2; j < 34; j++ {
			raw[block+j] = byte((block/34+j)%255 - 127)
		}
	}
	weight := Weight{Raw: raw, Type: GGMLTypeQ8_0, Rows: rows, Cols: cols}
	input, output := make([]float32, tokens*cols), make([]float32, tokens*rows)
	for i := range input {
		input[i] = float32(i%31-15) / 16
	}
	ctx := b.Context()
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		for start := 0; start < tokens; start += tile {
			end := min(start+tile, tokens)
			if err := qi21Project(ctx, weight, input[start*cols:end*cols], output[start*rows:end*rows]); err != nil {
				b.Fatal(err)
			}
		}
	}
}

// Decode fixed latents with the trained VAE without loading the DiT or encoder.
func BenchmarkQwenImage21VAEDecode(b *testing.B) {
	dir := os.Getenv("GOPHERLLM_QWEN_IMAGE_VAE")
	if dir == "" {
		b.Skip("set GOPHERLLM_QWEN_IMAGE_VAE to the local Turbo vae directory")
	}
	ctx := b.Context()
	var cfg qwenImage21VAEConfig
	if err := readModelJSON(filepath.Join(dir, "config.json"), 64<<10, &cfg); err != nil {
		b.Fatal(err)
	}
	weights, err := qi21OpenWeights(ctx, dir)
	if err != nil {
		b.Fatal(err)
	}
	vae, err := loadQwenImage21VAE(ctx, weights, cfg)
	weights.close()
	if err != nil {
		b.Fatal(err)
	}
	for _, shape := range [][2]int{{8, 8}, {16, 16}, {8, 18}} {
		h, w := shape[0], shape[1]
		b.Run(fmt.Sprintf("%dx%d", w*16, h*16), func(b *testing.B) {
			rng := rand.New(rand.NewSource(42))
			latents := make([]float32, h*w*cfg.ZDim)
			for i := range latents {
				latents[i] = float32(rng.NormFloat64())
			}
			if _, err := vae.decode(b.Context(), latents, h, w); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := vae.decode(b.Context(), latents, h, w); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Model loading is outside timing. This opt-in benchmark also permits a CPU
// profile of the complete graph; ordinary tests do not download weights.
func BenchmarkQwenImage21Generate(b *testing.B) {
	path := os.Getenv("GOPHERLLM_QWEN_IMAGE_MODEL")
	if path == "" {
		b.Skip("set GOPHERLLM_QWEN_IMAGE_MODEL to the local Turbo directory")
	}
	model, err := OpenQwenImage21(context.Background(), path)
	if err != nil {
		b.Fatal(err)
	}
	defer model.Close()
	opts := QwenImage21Options{Prompt: "A red ceramic teapot on a pale blue table, studio photograph.", Width: 256, Height: 256, Steps: 8, Seed: 42}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := model.Generate(context.Background(), opts); err != nil {
			b.Fatal(err)
		}
	}
}
