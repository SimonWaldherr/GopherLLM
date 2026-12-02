package server

import (
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestChatUILegacyMermaidSettingKeepsSameOriginPolicy(t *testing.T) {
	srv := newTestServer(t, HandlerOptions{ChatUI: true})
	for _, path := range []string{
		"/chat",
		"/chat?mermaid=jsdelivr",
		"/chat?mermaid=unpkg",
		"/chat?mermaid=cdnjs",
		"/chat?mermaid=https://example.com",
		"/script.js?mermaid=jsdelivr",
		"/style.css?mermaid=jsdelivr",
	} {
		t.Run(path, func(t *testing.T) {
			resp, err := http.Get(srv.URL + path)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("unexpected status %d", resp.StatusCode)
			}
			csp := resp.Header.Get("Content-Security-Policy")
			if !strings.HasSuffix(csp, "; script-src 'self'; style-src 'self'") {
				t.Fatalf("expected same-origin script and style policies, got %q", csp)
			}
			body, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatal(err)
			}
			for _, obsolete := range []string{"mermaid.min.js", "data-mermaid-cdn", "mermaidCDN"} {
				if strings.Contains(string(body), obsolete) {
					t.Errorf("response includes the old Mermaid integration: %q", obsolete)
				}
			}
		})
	}
}
