# OCR

`gopherllm ocr` reads images and PDFs. The default backend uses Apple Vision
on the Mac. Use `--backend mistral` to send a document to Mistral OCR 4.1.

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

## Mistral OCR 4.1

Set `MISTRAL_API_KEY` in the environment and select the remote backend
explicitly. GopherLLM sends the document as a data URL to Mistral's
`POST /v1/ocr` endpoint over HTTPS. This applies to the whole file even when
`--pages` selects specific pages for processing. The client encodes the
file in chunks and sends a fixed HTTP content length.

```sh
./bin/gopherllm ocr --backend mistral ./invoice.pdf
./bin/gopherllm ocr --backend mistral --format json --pages 0,2-4 \
  --confidence block --table-format markdown ./invoice.pdf
```

The default output is page Markdown. JSON includes the model, per-page results
and usage information. `--blocks` adds structured layout and bounding boxes.
`--confidence` accepts `page`, `word` or `block`. Block confidence also
requests layout blocks. `--table-format markdown` or `--table-format html`
returns tables as separate entries. The Go package
[`ocr/mistral`](https://pkg.go.dev/github.com/SimonWaldherr/GopherLLM/ocr/mistral)
also exposes options for a different model ID, table format, extracted images
and separate headers and footers.

Mistral publishes OCR 4.1 as a hosted service. The offline backend uses Apple's
text recognizer. [Mistral OCR 4.1](https://docs.mistral.ai/models/ocr-4-1) ·
[Mistral OCR API](https://docs.mistral.ai/api/endpoint/ocr)

## Tests

The client tests use a mock HTTP transport. The opt-in macOS tests use the
system recognizer on a generated PNG and a two-page PDF.

```sh
go test ./ocr/mistral
GOPHERLLM_TEST_APPLE_VISION=1 go test ./ocr/applevision
```
