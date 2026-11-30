package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func runFIM(ctx context.Context, args []string, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("fim", flag.ContinueOnError)
	flags.SetOutput(stderr)
	flags.Usage = func() {
		fmt.Fprintln(stderr, "Usage: gopherllm fim --model FILE --prefix TEXT --suffix TEXT")
		flags.PrintDefaults()
	}
	modelPath := flags.String("model", "", "local Codestral GGUF file")
	prefix := flags.String("prefix", "", "code before the insertion point")
	prefixFile := flags.String("prefix-file", "", "read the prefix from a file instead")
	suffix := flags.String("suffix", "", "code after the insertion point")
	suffixFile := flags.String("suffix-file", "", "read the suffix from a file instead")
	maxTokens := flags.Int("max-tokens", 256, "maximum number of tokens to generate")
	temperature := flags.Float64("temp", 0, "sampling temperature (0 = greedy)")
	seed := flags.Uint64("seed", 0, "sampling seed")
	metal := flags.Bool("metal", false, "use Metal acceleration when available")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *modelPath == "" || flags.NArg() != 0 {
		return errors.New("fim requires --model with a local GGUF path")
	}
	provided := make(map[string]bool)
	flags.Visit(func(f *flag.Flag) { provided[f.Name] = true })
	if provided["prefix"] == provided["prefix-file"] || provided["suffix"] == provided["suffix-file"] {
		return errors.New("fim requires exactly one of --prefix or --prefix-file and exactly one of --suffix or --suffix-file")
	}
	options := gopherllm.DefaultGenerationOptions().WithContext(ctx)
	options.MaxTokens = *maxTokens
	options.Sampler.Temperature = float32(*temperature)
	options.Seed = *seed
	if err := options.Validate(); err != nil {
		return err
	}
	if provided["prefix-file"] {
		data, err := os.ReadFile(*prefixFile)
		if err != nil {
			return fmt.Errorf("read FIM prefix: %w", err)
		}
		*prefix = string(data)
	}
	if provided["suffix-file"] {
		data, err := os.ReadFile(*suffixFile)
		if err != nil {
			return fmt.Errorf("read FIM suffix: %w", err)
		}
		*suffix = string(data)
	}
	model, err := gopherllm.Open(ctx, *modelPath, gopherllm.WithMetal(*metal), gopherllm.WithLogWriter(stderr))
	if err != nil {
		return err
	}
	defer model.Close()

	result, err := model.Runner().GenerateFIM(*prefix, *suffix, options)
	if err != nil {
		return err
	}
	_, err = io.WriteString(out, result.Text)
	return err
}
