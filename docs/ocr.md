# OCR

`gopherllm ocr` reads images and PDFs on macOS using Apple Vision.

## On-device OCR on macOS

```sh
go build -o ./bin/gopherllm ./cmd/gopherllm
./bin/gopherllm ocr --languages de-DE,en-US ./scan.png
./bin/gopherllm ocr --format json ./document.pdf
```

The local backend requires a macOS build with cgo. It uses the system's
ImageIO, CoreGraphics and Vision frameworks. Images use their first frame.
PDF pages are rendered and processed in page order. JSON output contains
recognized lines, confidence scores and normalized bounding boxes with a
top-left origin. Page indices start at zero. Language tags are optional and
listed in priority order when supplied. Local files can be up to 128 MiB
and PDFs can contain up to 1,000 pages.

Local OCR makes no network requests and needs no API key or separate model
download. The Go package
[`ocr/applevision`](https://pkg.go.dev/github.com/SimonWaldherr/GopherLLM/ocr/applevision)
provides `Available`, `Recognize` for bytes and `RecognizeFile` for files.

## Optional Mistral OCR client for Go

The CLI now runs OCR locally. Existing integrations that need Mistral's
document layout or tables can explicitly import its Go client and pass
their API key. The client uploads the entire file over HTTPS, including
when `Pages` selects a subset for processing.
[`ocr/mistral` Go package](https://pkg.go.dev/github.com/SimonWaldherr/GopherLLM/ocr/mistral)

```go
import mistralocr "github.com/SimonWaldherr/GopherLLM/ocr/mistral"

// In the calling application, obtain apiKey from its configuration.
client := mistralocr.Client{APIKey: apiKey}
result, err := client.ProcessFile(ctx, "invoice.pdf", mistralocr.Options{
    Pages:                       "0,2-4",
    IncludeBlocks:               true,
    ConfidenceScoresGranularity: "block",
    TableFormat:                 "markdown",
})
```

The response includes the model, page Markdown and usage information.
Options cover layout blocks, confidence scores, Markdown or HTML tables,
extracted images, and separate headers and footers.

Mistral documents OCR 4.1 as an API model and offers a self-managed
container for the OCR 4 family to enterprise customers. No public OCR 4.1
checkpoint is documented for loading into GopherLLM. The offline backend
uses Apple's text recognizer.
[Mistral OCR 4.1](https://docs.mistral.ai/models/ocr-4-1) ·
[Mistral OCR API](https://docs.mistral.ai/api/endpoint/ocr) ·
[OCR 4 self-hosting](https://mistral.ai/news/ocr-4/)

## Tests

The client tests use a mock HTTP transport. The opt-in macOS tests use the
system recognizer on a generated PNG and a two-page PDF.

```sh
go test ./ocr/mistral
GOPHERLLM_TEST_APPLE_VISION=1 go test ./ocr/applevision
```
