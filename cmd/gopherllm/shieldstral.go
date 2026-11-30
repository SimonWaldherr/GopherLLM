package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/huggingface"
)

func runShieldstral(ctx context.Context, args []string, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("shieldstral", flag.ContinueOnError)
	flags.SetOutput(stderr)
	flags.Usage = func() {
		fmt.Fprintln(stderr, "Usage: gopherllm shieldstral --model <gguf|hf:repo> --instruction TEXT --query TEXT [options]")
		flags.PrintDefaults()
	}
	modelPath := flags.String("model", "", "Shieldstral checkpoint GGUF or explicit Hugging Face reference")
	instruction := flags.String("instruction", "", "policy and evaluation instructions")
	query := flags.String("query", "", "yes/no question about the document")
	document := flags.String("document", "", "document text")
	documentFile := flags.String("document-file", "", "read document text from a file instead")
	imageFile := flags.String("image", "", "image in the document (requires --mmproj)")
	projector := flags.String("mmproj", "", "companion Pixtral projector GGUF")
	threshold := flags.Float64("threshold", 0.5, "yes score above which the document is flagged")
	offline := flags.Bool("hf-offline", false, "use the Hugging Face cache without network access")
	metal := flags.Bool("metal", false, "use Metal where available")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *modelPath == "" || strings.TrimSpace(*instruction) == "" || strings.TrimSpace(*query) == "" || flags.NArg() != 0 {
		return errors.New("shieldstral requires --model, --instruction and --query")
	}
	if *document != "" && *documentFile != "" {
		return errors.New("choose --document or --document-file")
	}
	if *document == "" && *documentFile == "" && *imageFile == "" {
		return errors.New("shieldstral requires --document, --document-file or --image")
	}
	if *imageFile != "" && *projector == "" {
		return errors.New("--image requires --mmproj")
	}
	if !(*threshold >= 0 && *threshold <= 1) {
		return errors.New("shieldstral threshold must be between 0 and 1")
	}

	request := gopherllm.ShieldstralRequest{
		Instruction: *instruction, Query: *query, Document: *document, Threshold: threshold,
	}
	if *documentFile != "" {
		data, err := os.ReadFile(*documentFile)
		if err != nil {
			return err
		}
		request.Document = string(data)
	}
	if *imageFile != "" {
		data, err := os.ReadFile(*imageFile)
		if err != nil {
			return err
		}
		request.Image = &gopherllm.ImageContent{Bytes: data}
	}
	path := *modelPath
	if strings.HasPrefix(path, "hf:") {
		var err error
		path, err = huggingface.Resolve(ctx, path, stderr, huggingface.Options{Offline: *offline})
		if err != nil {
			return err
		}
	}
	options := []gopherllm.Option{gopherllm.WithMetal(*metal), gopherllm.WithLogWriter(stderr)}
	if *projector != "" {
		options = append(options, gopherllm.WithVisionProjector(*projector))
	}
	model, err := gopherllm.Open(ctx, path, options...)
	if err != nil {
		return err
	}
	defer model.Close()
	result, err := model.ClassifyShieldstral(ctx, request)
	if err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(result)
}
