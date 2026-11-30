// Package mistral sends explicitly selected documents to the hosted Mistral OCR API.
package mistral

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	// DefaultModel is the pinned Mistral OCR release used by zero Options.
	DefaultModel = "mistral-ocr-4-1"
	// MaxDocumentBytes is the OCR document limit before Base64 encoding.
	MaxDocumentBytes = 50_000_000
	defaultEndpoint  = "https://api.mistral.ai/v1/ocr"
	maxResponseBytes = 128 << 20
)

var defaultHTTPClient = http.Client{Timeout: 5 * time.Minute}

// Client calls the hosted Mistral OCR endpoint. It sends the full input document.
// HTTPClient is optional. Redirects are disabled so the document and credentials
// stay with the original request destination.
type Client struct {
	APIKey     string
	HTTPClient *http.Client
}

// Options selects the model and structure included in the OCR result.
type Options struct {
	// Model defaults to DefaultModel.
	Model string `json:"model"`
	// Pages selects zero-based page indices and ranges, e.g. "0,2-4".
	// An empty string processes every page.
	Pages              string `json:"pages,omitempty"`
	IncludeBlocks      bool   `json:"include_blocks"`
	IncludeImageBase64 bool   `json:"include_image_base64,omitempty"`
	ExtractHeader      bool   `json:"extract_header,omitempty"`
	ExtractFooter      bool   `json:"extract_footer,omitempty"`
	// TableFormat is "markdown", "html", or empty for inline tables.
	TableFormat string `json:"table_format,omitempty"`
	// ConfidenceScoresGranularity is "page", "block", "word", or empty.
	// Use IncludeBlocks with "block" to get per-block scores.
	ConfidenceScoresGranularity string `json:"confidence_scores_granularity,omitempty"`
}

type documentInput struct {
	Type        string `json:"type"`
	DocumentURL string `json:"document_url,omitempty"`
	ImageURL    string `json:"image_url,omitempty"`
}

// HTTPError reports a non-2xx response without including potentially
// sensitive content from the response body.
type HTTPError struct {
	StatusCode int
}

func (e *HTTPError) Error() string {
	return fmt.Sprintf("Mistral OCR returned HTTP %d %s", e.StatusCode, http.StatusText(e.StatusCode))
}

var fileMediaTypes = map[string]string{
	".pdf":  "application/pdf",
	".avif": "image/avif",
	".bmp":  "image/bmp",
	".gif":  "image/gif",
	".heic": "image/heic",
	".heif": "image/heif",
	".jpeg": "image/jpeg",
	".jpg":  "image/jpeg",
	".png":  "image/png",
	".tif":  "image/tiff",
	".tiff": "image/tiff",
	".webp": "image/webp",
}

// ProcessFile reads a local PDF or image and sends it to the hosted OCR API.
// Its filename is used to select the media type.
func (c Client) ProcessFile(ctx context.Context, path string, opts Options) (Response, error) {
	mediaType := fileMediaTypes[strings.ToLower(filepath.Ext(path))]
	if mediaType == "" {
		return Response{}, errors.New("Mistral OCR accepts PDF and supported image files")
	}
	info, err := os.Stat(path)
	if err != nil {
		return Response{}, fmt.Errorf("opening OCR document: %w", err)
	}
	if !info.Mode().IsRegular() {
		return Response{}, errors.New("OCR document must be a regular file")
	}
	if err := validateDocumentSize(info.Size()); err != nil {
		return Response{}, err
	}
	file, err := os.Open(path)
	if err != nil {
		return Response{}, fmt.Errorf("opening OCR document: %w", err)
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, MaxDocumentBytes+1))
	if err != nil {
		return Response{}, fmt.Errorf("reading OCR document: %w", err)
	}
	return c.Process(ctx, data, mediaType, opts)
}

// Process sends a PDF or image in memory to the hosted OCR API.
func (c Client) Process(ctx context.Context, data []byte, mediaType string, opts Options) (Response, error) {
	if err := ctx.Err(); err != nil {
		return Response{}, err
	}
	key := strings.TrimSpace(c.APIKey)
	if key == "" {
		return Response{}, errors.New("Mistral OCR requires an API key")
	}
	if err := validateDocumentSize(int64(len(data))); err != nil {
		return Response{}, err
	}
	mediaType, _, err := mime.ParseMediaType(mediaType)
	if err != nil || mediaType != "application/pdf" && !strings.HasPrefix(mediaType, "image/") {
		return Response{}, errors.New("Mistral OCR accepts application/pdf or an image media type")
	}
	if opts.Model == "" {
		opts.Model = DefaultModel
	}
	switch opts.TableFormat {
	case "", "markdown", "html":
	default:
		return Response{}, errors.New("OCR table format must be markdown or html")
	}
	switch opts.ConfidenceScoresGranularity {
	case "", "page", "block", "word":
	default:
		return Response{}, errors.New("OCR confidence granularity must be page, block, or word")
	}

	dataURL := "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(data)
	document := documentInput{Type: "document_url", DocumentURL: dataURL}
	if strings.HasPrefix(mediaType, "image/") {
		document = documentInput{Type: "image_url", ImageURL: dataURL}
	}
	body, err := json.Marshal(struct {
		Options
		Document documentInput `json:"document"`
	}{opts, document})
	if err != nil {
		return Response{}, fmt.Errorf("encoding OCR request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, defaultEndpoint, bytes.NewReader(body))
	if err != nil {
		return Response{}, fmt.Errorf("creating OCR request: %w", err)
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")

	client := defaultHTTPClient
	if c.HTTPClient != nil {
		client = *c.HTTPClient
	}
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := client.Do(req)
	if err != nil {
		return Response{}, fmt.Errorf("sending OCR request: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return Response{}, &HTTPError{StatusCode: resp.StatusCode}
	}
	return decodeResponse(resp.Body)
}

func validateDocumentSize(size int64) error {
	if size == 0 {
		return errors.New("OCR document is empty")
	}
	if size > MaxDocumentBytes {
		return fmt.Errorf("OCR document exceeds the %d byte limit", MaxDocumentBytes)
	}
	return nil
}

func decodeResponse(body io.Reader) (Response, error) {
	var response Response
	limited := &io.LimitedReader{R: body, N: maxResponseBytes + 1}
	decoder := json.NewDecoder(limited)
	if err := decoder.Decode(&response); err != nil {
		if limited.N == 0 {
			return Response{}, errors.New("Mistral OCR response exceeds size limit")
		}
		return Response{}, fmt.Errorf("decoding OCR response: %w", err)
	}
	// The API returns one JSON object. Consume any trailing whitespace within
	// the same bound, and reject a truncated or concatenated response.
	_, err := decoder.Token()
	if limited.N == 0 {
		return Response{}, errors.New("Mistral OCR response exceeds size limit")
	}
	if !errors.Is(err, io.EOF) {
		return Response{}, errors.New("invalid data after Mistral OCR response")
	}
	if response.Pages == nil {
		return Response{}, errors.New("Mistral OCR response did not contain pages")
	}
	return response, nil
}
