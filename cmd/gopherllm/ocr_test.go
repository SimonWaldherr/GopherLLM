package main

import (
	"context"
	"io"
	"strings"
	"testing"
)

func TestOCRRejectsUnsupportedOptions(t *testing.T) {
	tests := []struct {
		args []string
		want string
	}{
		{[]string{"--pages", "0", "doc.pdf"}, "flag provided but not defined"},
		{[]string{"--backend", "mistral", "doc.pdf"}, "optional ocr/mistral Go package"},
		{[]string{"--format", "markdown", "doc.pdf"}, "unknown OCR output format"},
		{[]string{"--languages", "de-DE,,en-US", "doc.pdf"}, "empty language tag"},
		{[]string{"--backend", "auto", "doc.pdf"}, "unknown OCR backend"},
	}
	for _, tt := range tests {
		t.Run(strings.Join(tt.args, " "), func(t *testing.T) {
			err := runOCR(context.Background(), tt.args, io.Discard, io.Discard)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("runOCR(%v) = %v, want %q", tt.args, err, tt.want)
			}
		})
	}
}
