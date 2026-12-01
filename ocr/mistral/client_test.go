package mistral

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type documentInput struct {
	Type        string `json:"type"`
	DocumentURL string `json:"document_url,omitempty"`
	ImageURL    string `json:"image_url,omitempty"`
}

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

func TestProcessStreamsExactRequest(t *testing.T) {
	// Cross the upload chunk boundary and exercise both final padding bytes.
	payload := bytes.Repeat([]byte{0xff, 0x11, 0x00, 0x7f}, 4000)
	opts := Options{Model: "custom<&", Pages: "0,2-4", IncludeBlocks: true}
	for _, tt := range []struct {
		mediaType string
		file      bool
	}{
		{"application/pdf", true},
		{"image/x&y", false},
	} {
		t.Run(tt.mediaType, func(t *testing.T) {
			url := "data:" + tt.mediaType + ";base64," + base64.StdEncoding.EncodeToString(payload)
			document := documentInput{Type: "image_url", ImageURL: url}
			if tt.file {
				document = documentInput{Type: "document_url", DocumentURL: url}
			}
			want, err := json.Marshal(struct {
				Options
				Document documentInput `json:"document"`
			}{opts, document})
			if err != nil {
				t.Fatal(err)
			}
			client := mockClient(func(w http.ResponseWriter, req *http.Request) {
				if got := req.ContentLength; got != int64(len(want)) {
					t.Errorf("ContentLength = %d, want %d", got, len(want))
				}
				reader := make([]byte, 17)
				for start := 0; start < len(want); {
					n, err := req.Body.Read(reader)
					if err != nil {
						t.Fatalf("reading request after %d bytes: %v", start, err)
					}
					if n == 0 || n > len(want)-start || !bytes.Equal(reader[:n], want[start:start+n]) {
						t.Fatalf("different request bytes at offset %d", start)
					}
					start += n
				}
				if n, err := req.Body.Read(reader); n != 0 || err != io.EOF {
					t.Fatalf("unexpected trailing data: %d bytes, %v", n, err)
				}
				if req.GetBody == nil {
					t.Fatal("request body cannot be replayed")
				}
				replay, err := req.GetBody()
				if err != nil {
					t.Fatal(err)
				}
				defer replay.Close()
				if got, err := io.ReadAll(replay); err != nil || !bytes.Equal(got, want) {
					t.Fatalf("replayed request differs: read %d bytes, %v", len(got), err)
				}
				fmt.Fprint(w, `{"pages":[]}`)
			})
			if tt.file {
				path := filepath.Join(t.TempDir(), "sample.pdf")
				if err := os.WriteFile(path, payload, 0600); err != nil {
					t.Fatal(err)
				}
				_, err = client.ProcessFile(t.Context(), path, opts)
			} else {
				_, err = client.Process(t.Context(), payload, tt.mediaType, opts)
			}
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestProcessFileRejectsTruncationDuringUpload(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sample.pdf")
	if err := os.WriteFile(path, []byte("%PDF-1.0"), 0600); err != nil {
		t.Fatal(err)
	}
	client := Client{APIKey: "test-key", HTTPClient: &http.Client{Transport: testTransport(func(req *http.Request) (*http.Response, error) {
		if err := os.Truncate(path, 4); err != nil {
			t.Fatal(err)
		}
		_, err := io.Copy(io.Discard, req.Body)
		if err == nil {
			t.Fatal("sent truncated file")
		}
		return nil, err
	})}}
	if _, err := client.ProcessFile(t.Context(), path, Options{}); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("ProcessFile error = %v, want %v", err, io.ErrUnexpectedEOF)
	}
}

func TestProcessStopsReadingAfterCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	client := Client{APIKey: "test-key", HTTPClient: &http.Client{Transport: testTransport(func(req *http.Request) (*http.Response, error) {
		cancel()
		_, err := io.Copy(io.Discard, req.Body)
		return nil, err
	})}}
	if _, err := client.Process(ctx, []byte("%PDF-1.0"), "application/pdf", Options{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("Process error = %v, want %v", err, context.Canceled)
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
