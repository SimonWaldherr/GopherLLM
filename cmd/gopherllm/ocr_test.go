package main

import (
	"context"
	"io"
	"strings"
	"testing"
)

func TestOCRRejectsIncompatibleOptions(t *testing.T) {
	tests := []struct {
		args []string
		want string
	}{
		{[]string{"--pages", "0", "doc.pdf"}, "require --backend mistral"},
		{[]string{"--backend", "mistral", "--languages", "de-DE", "doc.pdf"}, "local OCR backend"},
		{[]string{"--backend", "mistral", "--blocks", "doc.pdf"}, "require --format json"},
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
