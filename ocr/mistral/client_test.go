package mistral

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type testTransport func(*http.Request) (*http.Response, error)

func (t testTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return t(req)
}

func mockClient(handler http.HandlerFunc) Client {
	return Client{APIKey: "test-key", HTTPClient: &http.Client{Transport: testTransport(func(req *http.Request) (*http.Response, error) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		return rec.Result(), nil
	})}}
}

func TestProcessFilePDF(t *testing.T) {
	const serviceResponse = `{
		"model": "mistral-ocr-4-1",
		"usage_info": {"pages_processed": 1, "doc_size_bytes": 4},
		"pages": [{
			"index": 2, "markdown": "# Budget", "images": [],
			"dimensions": {"dpi": 200, "height": 2200, "width": 1700},
			"header": "Header", "footer": "Footer",
			"blocks": [{"type": "title", "content": "Budget", "top_left_x": 0, "top_left_y": 20,
				"bottom_right_x": 50, "bottom_right_y": 35, "confidence_scores": {
					"average_content_confidence_score": 0.99, "block_type_confidence_score": 0.97,
					"minimum_content_confidence_score": null
			}}],
			"confidence_scores":{"average_page_confidence_score":0.97,"minimum_page_confidence_score":0.94},
			"tables": [{"id": "tbl-0.md", "format": "markdown", "content": "|a|b|"}]
		}]
	}`
	client := mockClient(func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost || req.URL.String() != defaultEndpoint {
			t.Fatalf("unexpected request %s %s", req.Method, req.URL)
		}
		if req.Header.Get("Authorization") != "Bearer test-key" || req.Header.Get("Content-Type") != "application/json" {
			t.Fatalf("incorrect request headers: %v", req.Header)
		}
		var request struct {
			Options
			Document documentInput `json:"document"`
		}
		if err := json.NewDecoder(req.Body).Decode(&request); err != nil {
			t.Fatal(err)
		}
		if request.Document != (documentInput{Type: "document_url", DocumentURL: "data:application/pdf;base64,JVBERg=="}) {
			t.Fatalf("incorrect document: %+v", request.Document)
		}
		want := Options{Model: DefaultModel, Pages: "0,2-4", IncludeBlocks: true, ExtractHeader: true,
			ExtractFooter: true, TableFormat: "markdown", ConfidenceScoresGranularity: "block"}
		if request.Options != want {
			t.Fatalf("got options %+v, want %+v", request.Options, want)
		}
		fmt.Fprint(w, serviceResponse)
	})
	doc := filepath.Join(t.TempDir(), "sample.PDF")
	if err := os.WriteFile(doc, []byte("%PDF"), 0600); err != nil {
		t.Fatal(err)
	}
	result, err := client.ProcessFile(t.Context(), doc, Options{
		Pages: "0,2-4", IncludeBlocks: true, ExtractHeader: true, ExtractFooter: true,
		TableFormat: "markdown", ConfidenceScoresGranularity: "block",
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Model != DefaultModel || result.UsageInfo.PagesProcessed != 1 || len(result.Pages) != 1 {
		t.Fatalf("unexpected result: %+v", result)
	}
	page := result.Pages[0]
	if page.Index != 2 || page.Markdown != "# Budget" || page.Header == nil || *page.Header != "Header" ||
		page.Dimensions == nil || page.Dimensions.Width != 1700 ||
		len(page.Tables) != 1 || page.Tables[0].Content != "|a|b|" {
		t.Fatalf("unexpected page: %+v", page)
	}
	if len(page.Blocks) != 1 || page.Blocks[0].Type != "title" || page.Blocks[0].BottomRightX != 50 {
		t.Fatalf("unexpected blocks: %+v", page.Blocks)
	}
	scores := page.Blocks[0].ConfidenceScores
	if scores == nil || scores.MinimumContentConfidenceScore != nil ||
		scores.AverageContentConfidenceScore == nil || *scores.AverageContentConfidenceScore != 0.99 ||
		page.ConfidenceScores == nil || page.ConfidenceScores.MinimumPageConfidenceScore != 0.94 {
		t.Fatalf("incorrect confidence scores: %+v, %+v", scores, page.ConfidenceScores)
	}
}

func TestProcessImage(t *testing.T) {
	client := mockClient(func(w http.ResponseWriter, req *http.Request) {
		var request struct {
			Options
			Document documentInput `json:"document"`
		}
		if err := json.NewDecoder(req.Body).Decode(&request); err != nil {
			t.Fatal(err)
		}
		if request.Document != (documentInput{Type: "image_url", ImageURL: "data:image/png;base64,eyN9"}) {
			t.Fatalf("incorrect document: %+v", request.Document)
		}
		if request.Model != "mistral-ocr-latest" || !request.IncludeImageBase64 || request.IncludeBlocks {
			t.Fatalf("incorrect options: %+v", request.Options)
		}
		fmt.Fprint(w, `{"pages":[{"index":0,"markdown":"text","images":[{"id":"img-0.png","image_base64":"data:image/png;base64,AA=="}]}]}`)
	})
	result, err := client.Process(t.Context(), []byte("{#}"), "image/png", Options{
		Model: "mistral-ocr-latest", IncludeImageBase64: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	images := result.Pages[0].Images
	if len(images) != 1 || images[0].ImageBase64 == nil || *images[0].ImageBase64 != "data:image/png;base64,AA==" {
		t.Fatalf("incorrect images: %+v", images)
	}
}

func TestProcessRefusesRedirectAndHidesResponseBody(t *testing.T) {
	requests := 0
	client := mockClient(func(w http.ResponseWriter, req *http.Request) {
		requests++
		w.Header().Set("Location", "https://different.example/ocr")
		w.WriteHeader(http.StatusTemporaryRedirect)
		fmt.Fprint(w, "private document data")
	})
	_, err := client.Process(t.Context(), []byte("%PDF"), "application/pdf", Options{})
	var status *HTTPError
	if !errors.As(err, &status) || status.StatusCode != http.StatusTemporaryRedirect ||
		strings.Contains(err.Error(), "private document") || requests != 1 {
		t.Fatalf("got %v after %d requests", err, requests)
	}
}

func TestProcessValidatesInput(t *testing.T) {
	client := mockClient(func(http.ResponseWriter, *http.Request) {
		t.Fatal("invalid input reached the transport")
	})
	doc := []byte("%PDF")
	for _, tt := range []struct {
		name string
		data []byte
		mime string
		opts Options
	}{
		{name: "empty", mime: "application/pdf"},
		{name: "media type", data: doc, mime: "text/plain"},
		{name: "table format", data: doc, mime: "application/pdf", opts: Options{TableFormat: "text"}},
		{name: "confidence", data: doc, mime: "application/pdf", opts: Options{ConfidenceScoresGranularity: "all"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := client.Process(t.Context(), tt.data, tt.mime, tt.opts); err == nil {
				t.Fatal("expected validation to fail")
			}
		})
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := client.Process(ctx, doc, "application/pdf", Options{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want %v", err, context.Canceled)
	}
	path := filepath.Join(t.TempDir(), "big.pdf")
	if err := os.WriteFile(path, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, MaxDocumentBytes+1); err != nil {
		t.Fatal(err)
	}
	if _, err := client.ProcessFile(t.Context(), path, Options{}); err == nil || !strings.Contains(err.Error(), "limit") {
		t.Fatalf("oversized file returned %v", err)
	}
}

func TestDecodeResponseRejectsInvalidDocuments(t *testing.T) {
	for _, body := range []string{`null`, `{}`, `{"pages":[`, `{"pages":[]}{"pages":[]}`, `{"pages":[]}extra`} {
		if _, err := decodeResponse(strings.NewReader(body)); err == nil {
			t.Errorf("accepted %q", body)
		}
	}
}
