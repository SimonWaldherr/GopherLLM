// Package applevision performs on-device OCR using macOS Vision.
package applevision

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

const maxInputBytes = 128 << 20

// ErrUnavailable is returned on builds without macOS Vision support.
var ErrUnavailable = errors.New("applevision: OCR requires macOS and cgo")

// Options controls text recognition.
type Options struct {
	// Languages specifies Vision language identifiers such as "de-DE" in
	// priority order. Leave it empty to use automatic detection where available.
	Languages []string
}

// Box is a normalized rectangle in the displayed page. Its origin is the
// top-left corner, and its dimensions are relative to the page dimensions.
type Box struct {
	X      float64 `json:"x"`
	Y      float64 `json:"y"`
	Width  float64 `json:"width"`
	Height float64 `json:"height"`
}

// Line describes a recognized string with its Vision confidence and location.
type Line struct {
	Text       string  `json:"text"`
	Confidence float64 `json:"confidence"`
	Box        Box     `json:"box"`
}

// Page holds the OCR result for one zero-indexed page. Text joins the
// recognized lines using newline separators.
type Page struct {
	Index int    `json:"index"`
	Text  string `json:"text"`
	Lines []Line `json:"lines"`
}

// RecognizeFile reads an image or PDF from a local regular file and runs OCR.
// The input may be at most 128 MiB.
func RecognizeFile(ctx context.Context, path string, options Options) ([]Page, error) {
	if !Available() {
		return nil, ErrUnavailable
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	info, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("applevision: %w", err)
	}
	if !info.Mode().IsRegular() {
		return nil, errors.New("applevision: input must be a regular file")
	}
	if info.Size() > maxInputBytes {
		return nil, errors.New("applevision: input exceeds 128 MiB")
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("applevision: %w", err)
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxInputBytes+1))
	if err != nil {
		return nil, fmt.Errorf("applevision: reading input: %w", err)
	}
	return Recognize(ctx, data, options)
}

// Recognize reads an image or PDF from memory and runs OCR. Each PDF page is
// rasterized separately. For an image with more than one frame, only the first
// frame is used. Cancellation is checked between page requests.
func Recognize(ctx context.Context, data []byte, options Options) ([]Page, error) {
	if !Available() {
		return nil, ErrUnavailable
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(data) == 0 || len(data) > maxInputBytes {
		return nil, errors.New("applevision: input must contain between 1 byte and 128 MiB")
	}
	for _, language := range options.Languages {
		if language == "" || strings.TrimSpace(language) != language || strings.ContainsAny(language, ",\x00") {
			return nil, fmt.Errorf("applevision: invalid recognition language %q", language)
		}
	}
	return recognize(ctx, data, strings.Join(options.Languages, ","))
}
