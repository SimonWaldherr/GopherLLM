package applevision

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRecognizePDF(t *testing.T) {
	requireVisionRuntime(t)
	path := filepath.Join(t.TempDir(), "scans.pdf")
	want := []string{"ALPHA PAGE", "SECOND PAGE"}
	if err := os.WriteFile(path, samplePDF(want), 0o600); err != nil {
		t.Fatal(err)
	}
	pages, err := RecognizeFile(t.Context(), path, Options{Languages: []string{"en-US"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(pages) != len(want) {
		t.Fatalf("got %d pages, want %d", len(pages), len(want))
	}
	for i, page := range pages {
		if page.Index != i || strings.TrimSpace(page.Text) != want[i] {
			t.Errorf("page %d = %+v, want %q", i, page, want[i])
		}
		if len(page.Lines) != 1 {
			t.Fatalf("page %d has %d lines, want 1", i, len(page.Lines))
		}
		line := page.Lines[0]
		if line.Confidence <= 0 || line.Confidence > 1 {
			t.Errorf("page %d: unexpected confidence %g", i, line.Confidence)
		}
		box := line.Box
		if box.X < 0 || box.Y < 0 || box.Width <= 0 || box.Height <= 0 ||
			box.X+box.Width > 1 || box.Y+box.Height > 1 {
			t.Errorf("page %d: unexpected normalized box %+v", i, box)
		}
	}
}

func TestRecognizeBlankImage(t *testing.T) {
	requireVisionRuntime(t)
	img := image.NewRGBA(image.Rect(0, 0, 256, 256))
	draw.Draw(img, img.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	var data bytes.Buffer
	if err := png.Encode(&data, img); err != nil {
		t.Fatal(err)
	}
	pages, err := Recognize(t.Context(), data.Bytes(), Options{})
	if err != nil {
		t.Fatal(err)
	}
	if len(pages) != 1 || pages[0].Index != 0 || len(pages[0].Lines) != 0 || pages[0].Text != "" {
		t.Fatalf("expected one empty page, got %+v", pages)
	}
}

func requireVisionRuntime(t *testing.T) {
	t.Helper()
	if !Available() {
		t.Skip("macOS Vision is unavailable")
	}
	if os.Getenv("GOPHERLLM_TEST_APPLE_VISION") != "1" {
		t.Skip("set GOPHERLLM_TEST_APPLE_VISION=1 on a Mac with access to the Vision runtime")
	}
}

func TestRecognizeInputErrors(t *testing.T) {
	ctx := t.Context()
	if !Available() {
		if _, err := Recognize(ctx, nil, Options{}); !errors.Is(err, ErrUnavailable) {
			t.Fatalf("Recognize on unsupported platform: %v", err)
		}
		if _, err := RecognizeFile(ctx, "", Options{}); !errors.Is(err, ErrUnavailable) {
			t.Fatalf("RecognizeFile on unsupported platform: %v", err)
		}
		return
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Recognize(cancelled, []byte("not an image"), Options{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("Recognize on cancelled context: %v", err)
	}
	if _, err := Recognize(ctx, []byte("not an image"), Options{}); err == nil {
		t.Error("Recognize accepted invalid image")
	}
	if _, err := Recognize(ctx, []byte("%PDF-1.4\nbroken"), Options{}); err == nil {
		t.Error("Recognize accepted invalid PDF")
	}
	if _, err := Recognize(ctx, []byte("x"), Options{Languages: []string{"de-DE,en-US"}}); err == nil ||
		!strings.Contains(err.Error(), "recognition language") {
		t.Errorf("Recognize accepted an invalid language identifier: %v", err)
	}
	path := filepath.Join(t.TempDir(), "too-large")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := f.Truncate(maxInputBytes + 1); err != nil {
		t.Fatal(err)
	}
	if _, err := RecognizeFile(ctx, path, Options{}); err == nil || !strings.Contains(err.Error(), "128 MiB") {
		t.Errorf("RecognizeFile accepted an oversized input: %v", err)
	}
}

func samplePDF(labels []string) []byte {
	var kids strings.Builder
	for i := range labels {
		fmt.Fprintf(&kids, "%d 0 R ", 4+2*i)
	}
	objects := []string{
		"<< /Type /Catalog /Pages 2 0 R >>",
		fmt.Sprintf("<< /Type /Pages /Kids [%s] /Count %d >>", kids.String(), len(labels)),
		"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
	}
	for i, label := range labels {
		objects = append(objects, fmt.Sprintf("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 360 180] /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>", 5+2*i))
		stream := fmt.Sprintf("BT /F1 38 Tf 30 118 Td (%s) Tj ET\n", label)
		objects = append(objects, fmt.Sprintf("<< /Length %d >>\nstream\n%sendstream", len(stream), stream))
	}
	var data bytes.Buffer
	data.WriteString("%PDF-1.4\n")
	offsets := make([]int, 0, len(objects))
	for i, object := range objects {
		offsets = append(offsets, data.Len())
		fmt.Fprintf(&data, "%d 0 obj\n%s\nendobj\n", i+1, object)
	}
	xref := data.Len()
	fmt.Fprintf(&data, "xref\n0 %d\n0000000000 65535 f \n", len(objects)+1)
	for _, offset := range offsets {
		fmt.Fprintf(&data, "%010d 00000 n \n", offset)
	}
	fmt.Fprintf(&data, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(objects)+1, xref)
	return data.Bytes()
}
