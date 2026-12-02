package engine

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"
)

// Time the complete distilled pipeline, excluding model loading and PNG encoding.
func BenchmarkFlux3Generate(b *testing.B) {
	path := os.Getenv("GOPHERLLM_FLUX3_MODEL")
	if path == "" {
		b.Skip("set GOPHERLLM_FLUX3_MODEL to the local distilled FLUX directory")
	}
	ctx := b.Context()
	model, err := OpenFlux3ImageKlein(ctx, path)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { model.Close() })
	opts := ImageGenerationOptions{
		Prompt: "A studio photograph of a red ceramic teapot on a pale blue table. The teapot is centered in the frame, with a curved handle on the left and a short spout pointing right. Soft light from a large window reveals the glossy glaze. The background is plain cream, with a gentle shadow beneath the teapot.",
		Width:  256,
		Height: 256,
		Steps:  16,
		Seed:   42,
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := model.Generate(ctx, opts); err != nil {
			b.Fatal(err)
		}
	}
}

// FLUX uses an 80-row text stream and 336 combined rows for a 256×256 image
// and a prompt that fits in one text block.
func BenchmarkFlux3Projection(b *testing.B) {
	for _, tokens := range []int{32, 48, 80, 96, 128, 256, 336, 513} {
		b.Run(fmt.Sprintf("tokens=%d", tokens), func(b *testing.B) {
			benchmarkImageQ8Projection(b, 3072, 3072, tokens, tokens)
		})
	}
}

// Compare the previous and wider FFN up-projection tiling for the same
// 336-token input and production weight dimensions.
func BenchmarkFlux3FFNUp(b *testing.B) {
	for _, tile := range []int{168, 336} {
		b.Run(fmt.Sprintf("rows=%d", tile), func(b *testing.B) {
			benchmarkImageQ8Projection(b, 18432, 3072, 336, tile)
		})
	}
}

// These small graph benchmarks test integration and allocation changes, not
// throughput of the pretrained checkpoint. Setup and loading are untimed.
func BenchmarkFlux3Stages(b *testing.B) {
	m, _, _, _ := flux3Fixture(b)
	ctx := context.Background()
	text, err := m.encoder.encode(ctx, "A blue cube.")
	if err != nil {
		b.Fatal(err)
	}
	b.Run("encoder", func(b *testing.B) {
		prompt := strings.Repeat("A blue cube. ", 12)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := m.encoder.encode(ctx, prompt); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("dit_step", func(b *testing.B) {
		state, err := m.transformer.newState(text, 16, 16)
		if err != nil {
			b.Fatal(err)
		}
		latents := benchFloatSlice(16 * 16 * 128)
		if _, err = state.predict(ctx, latents, 0.9, 0.7); err != nil {
			b.Fatal(err)
		}
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := state.predict(ctx, latents, 0.9, 0.7); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("vae_256", func(b *testing.B) {
		latents := benchFloatSlice(16 * 16 * 128)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := m.vae.decode(ctx, latents, 16, 16); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkImageUpsampleConv(b *testing.B) {
	for _, shape := range [][3]int{{64, 32, 32}, {256, 128, 128}} {
		for _, fused := range []bool{false, true} {
			b.Run(fmt.Sprintf("channels=%d/grid=%dx%d/fused=%t", shape[0], shape[1], shape[2], fused), func(b *testing.B) {
				c, h, w := shape[0], shape[1], shape[2]
				conv := qi21VAEConv{weight: benchFloatSlice(c * c * 9), bias: benchFloatSlice(c), in: c, out: c, kernel: 3}
				x := diffusionTensor{benchFloatSlice(c * h * w), c, h, w}
				s := &qi21VAEWorkspace{ctx: context.Background()}
				run := conv.upsample
				if !fused {
					run = func(s *qi21VAEWorkspace, x diffusionTensor) diffusionTensor {
						return conv.forward(s, imageUpsampleReference(x))
					}
				}
				run(s, x)
				b.ReportAllocs()
				b.ResetTimer()
				for range b.N {
					run(s, x)
					if s.err != nil {
						b.Fatal(s.err)
					}
				}
			})
		}
	}
}

func BenchmarkFlux3TextAttention(b *testing.B) {
	for _, real := range []int{160, 512} {
		for _, batched := range []bool{false, true} {
			b.Run(fmt.Sprintf("tokens=%d/batched=%t", real, batched), func(b *testing.B) {
				const heads, kvHeads, dim = 32, 8, 128
				n := real + 1
				q, k, v := benchFloatSlice(n*heads*dim), benchFloatSlice(real*kvHeads*dim), benchFloatSlice(real*kvHeads*dim)
				out := make([]float32, len(q))
				var scores []float32
				ctx := context.Background()
				if batched && !imageGroupedAttentionBLAS(ctx, q, k, v, out, n, real, heads, kvHeads, dim, 0, real, &scores) {
					b.Skip("Accelerate unavailable")
				}
				run := func() {
					if batched {
						imageGroupedAttention(ctx, q, k, v, out, n, real, heads, kvHeads, dim, 0, real, &scores)
					} else {
						imageGroupedAttentionOnline(ctx, q, k, v, out, n, real, heads, kvHeads, dim, 0, real)
					}
				}
				run()
				b.ReportAllocs()
				b.ResetTimer()
				for range b.N {
					run()
				}
			})
		}
	}
}
