// Command clipstral-embed embeds text, images, or an ordered sequence of
// decoded video frames with a local Mistral Multimodal Embed checkpoint.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"os"
	"os/signal"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

type imagePaths []string

func (p *imagePaths) String() string { return fmt.Sprint([]string(*p)) }
func (p *imagePaths) Set(path string) error {
	if path == "" {
		return errors.New("empty image path")
	}
	*p = append(*p, path)
	return nil
}

func decodeImage(path string) (image.Image, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	img, _, err := image.Decode(file)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", path, err)
	}
	return img, nil
}

func run(ctx context.Context, args []string, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("clipstral-embed", flag.ContinueOnError)
	flags.SetOutput(stderr)
	modelDir := flags.String("model", "", "local Clipstral checkpoint directory or GGUF")
	convert := flags.String("convert-q8", "", "convert the Safetensors checkpoint to a new Q8_0 GGUF file")
	int8 := flags.Bool("int8-activations", false, "dynamically quantize compatible Q8_0 projection inputs")
	metal := flags.Bool("metal", false, "use the Apple Metal encoder (build with -tags metal)")
	text := flags.String("text", "", "input text")
	size := flags.Int("size", 0, "resize longest side (default 448 for images, 224 for frames)")
	var images, frames imagePaths
	flags.Var(&images, "image", "input image (PNG, JPEG or GIF), repeat to embed multiple images")
	flags.Var(&frames, "frame", "input video frame, repeat in temporal order")
	if err := flags.Parse(args); err != nil {
		return err
	}
	hasText := false
	flags.Visit(func(f *flag.Flag) { hasText = hasText || f.Name == "text" })
	modes := 0
	for _, enabled := range []bool{hasText, len(images) > 0, len(frames) > 0, *convert != ""} {
		if enabled {
			modes++
		}
	}
	if *modelDir == "" || flags.NArg() != 0 || modes != 1 || *size < 0 ||
		(hasText || *convert != "") && *size != 0 || *convert != "" && (*int8 || *metal) {
		return errors.New("specify -model and exactly one of -text, -image, repeated -frame or -convert-q8")
	}
	if *convert != "" {
		return gopherllm.ConvertClipstralQ8(ctx, *modelDir, *convert)
	}
	model, err := gopherllm.OpenClipstral(ctx, *modelDir, gopherllm.ClipstralOptions{INT8Activations: *int8, Metal: *metal})
	if err != nil {
		return err
	}
	defer model.Close()
	var embedding []float32
	if hasText {
		embedding, err = model.EmbedText(ctx, *text)
	} else {
		paths := images
		if len(frames) != 0 {
			paths = frames
		}
		decoded := make([]image.Image, len(paths))
		for i, path := range paths {
			if err := ctx.Err(); err != nil {
				return err
			}
			decoded[i], err = decodeImage(path)
			if err != nil {
				return err
			}
		}
		switch {
		case len(frames) != 0:
			embedding, err = model.EmbedVideoFrames(ctx, decoded, *size)
		case len(decoded) == 1:
			embedding, err = model.EmbedImage(ctx, decoded[0], *size)
		default:
			batch, batchErr := model.EmbedImages(ctx, decoded, *size)
			if batchErr != nil {
				return batchErr
			}
			return json.NewEncoder(out).Encode(struct {
				Embeddings [][]float32 `json:"embeddings"`
			}{Embeddings: batch})
		}
	}
	if err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(struct {
		Embedding []float32 `json:"embedding"`
	}{Embedding: embedding})
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdout, os.Stderr); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
