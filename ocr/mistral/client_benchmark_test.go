package mistral

import (
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func BenchmarkProcessFileUpload(b *testing.B) {
	const size = 8 << 20
	path := filepath.Join(b.TempDir(), "document.pdf")
	if err := os.WriteFile(path, make([]byte, size), 0600); err != nil {
		b.Fatal(err)
	}
	client := Client{APIKey: "benchmark", HTTPClient: &http.Client{Transport: testTransport(func(req *http.Request) (*http.Response, error) {
		if _, err := io.Copy(io.Discard, req.Body); err != nil {
			return nil, err
		}
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(`{"pages":[]}`))}, nil
	})}}
	ctx := b.Context()
	b.SetBytes(size)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := client.ProcessFile(ctx, path, Options{}); err != nil {
			b.Fatal(err)
		}
	}
}
