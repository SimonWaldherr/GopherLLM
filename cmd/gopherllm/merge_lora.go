package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

const mergeLoRAUsage = "gopherllm merge-lora <model.gguf> <adapter.gguf> <output.gguf>"

func runMergeLoRA(ctx context.Context, args []string, log io.Writer) error {
	if log == nil {
		log = io.Discard
	}
	flags := flag.NewFlagSet("merge-lora", flag.ContinueOnError)
	flags.SetOutput(log)
	flags.Usage = func() {
		fmt.Fprintln(log, "Usage: "+mergeLoRAUsage)
		fmt.Fprintln(log, "Merge a compatible LoRA GGUF adapter into a local dense Ministral model.")
		fmt.Fprintln(log, "The output path must be new.")
	}
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if flags.NArg() != 3 {
		return fmt.Errorf("usage: %s", mergeLoRAUsage)
	}
	if err := gopherllm.MergeLoRA(ctx, flags.Arg(0), flags.Arg(1), flags.Arg(2)); err != nil {
		return err
	}
	fmt.Fprintf(log, "Wrote %s\n", flags.Arg(2))
	return nil
}
