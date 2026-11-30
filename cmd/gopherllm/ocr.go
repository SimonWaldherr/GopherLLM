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

	"github.com/SimonWaldherr/GopherLLM/ocr/applevision"
	mistralocr "github.com/SimonWaldherr/GopherLLM/ocr/mistral"
)

func runOCR(ctx context.Context, args []string, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("ocr", flag.ContinueOnError)
	flags.SetOutput(stderr)
	flags.Usage = func() {
		fmt.Fprintln(stderr, "Usage: gopherllm ocr [options] <image|pdf>")
		flags.PrintDefaults()
	}
	backend := flags.String("backend", "local", "local (macOS Apple Vision) or mistral (send the file to the Mistral OCR API)")
	format := flags.String("format", "text", "text (Markdown with mistral) or json")
	languages := flags.String("languages", "", "priority-ordered language tags, e.g. de-DE,en-US (local)")
	pages := flags.String("pages", "", "zero-based pages, e.g. 0,2-4 (mistral)")
	blocks := flags.Bool("blocks", false, "include layout blocks in JSON output (mistral)")
	confidence := flags.String("confidence", "", "include page, block or word confidence in JSON output (mistral)")
	tableFormat := flags.String("table-format", "", "extract tables as markdown or html in JSON output (mistral)")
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

	var texts []string
	switch *backend {
	case "local":
		if *pages != "" || *blocks || *confidence != "" || *tableFormat != "" {
			return errors.New("--pages, --blocks, --confidence and --table-format require --backend mistral")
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
		for _, page := range result {
			texts = append(texts, page.Text)
		}
	case "mistral":
		if *languages != "" {
			return errors.New("--languages applies to the local OCR backend")
		}
		if (*blocks || *confidence != "" || *tableFormat != "") && *format != "json" {
			return errors.New("--blocks, --confidence and --table-format require --format json")
		}
		client := mistralocr.Client{APIKey: os.Getenv("MISTRAL_API_KEY")}
		result, err := client.ProcessFile(ctx, flags.Arg(0), mistralocr.Options{
			Pages: *pages, IncludeBlocks: *blocks || *confidence == "block",
			ConfidenceScoresGranularity: *confidence, TableFormat: *tableFormat,
		})
		if err != nil {
			return err
		}
		if *format == "json" {
			return json.NewEncoder(out).Encode(result)
		}
		for _, page := range result.Pages {
			texts = append(texts, page.Markdown)
		}
	default:
		return fmt.Errorf("unknown OCR backend %q", *backend)
	}
	_, err := fmt.Fprintln(out, strings.Join(texts, "\n\n"))
	return err
}
