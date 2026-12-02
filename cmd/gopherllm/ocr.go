package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"

	"github.com/SimonWaldherr/GopherLLM/ocr/applevision"
)

func runOCR(ctx context.Context, args []string, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("ocr", flag.ContinueOnError)
	flags.SetOutput(stderr)
	flags.Usage = func() {
		fmt.Fprintln(stderr, "Usage: gopherllm ocr [options] <image|pdf>")
		flags.PrintDefaults()
	}
	backend := flags.String("backend", "local", "OCR backend (local, using macOS Apple Vision)")
	format := flags.String("format", "text", "text or json")
	languages := flags.String("languages", "", "priority-ordered language tags, e.g. de-DE,en-US")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if flags.NArg() != 1 {
		return errors.New("ocr requires one image or PDF path")
	}
	if *format != "text" && *format != "json" {
		return fmt.Errorf("unknown OCR output format %q", *format)
	}
	if *backend == "mistral" {
		return errors.New("Mistral OCR has moved out of the CLI. Use the optional ocr/mistral Go package")
	}
	if *backend != "local" {
		return fmt.Errorf("unknown OCR backend %q", *backend)
	}
	var tags []string
	if *languages != "" {
		tags = strings.Split(*languages, ",")
		for i, tag := range tags {
			tags[i] = strings.TrimSpace(tag)
			if tags[i] == "" {
				return errors.New("--languages contains an empty language tag")
			}
		}
	}
	result, err := applevision.RecognizeFile(ctx, flags.Arg(0), applevision.Options{Languages: tags})
	if err != nil {
		return err
	}
	if *format == "json" {
		return json.NewEncoder(out).Encode(result)
	}
	texts := make([]string, len(result))
	for i, page := range result {
		texts[i] = page.Text
	}
	_, err = fmt.Fprintln(out, strings.Join(texts, "\n\n"))
	return err
}
