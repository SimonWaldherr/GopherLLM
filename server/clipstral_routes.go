package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"net/http"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

type clipstralRequest struct {
	Texts  []string `json:"texts"`
	Text   *string  `json:"text"`
	Image  []byte   `json:"image"`
	Images [][]byte `json:"images"`
	Frames [][]byte `json:"frames"`
	Size   int      `json:"size"`
}

const (
	clipstralRequestPixels      = 16 << 20
	clipstralRequestVideoPixels = 16 * 1036 * 1036
)

func decodeClipstralImages(data [][]byte, remaining int) ([]image.Image, error) {
	for i, raw := range data {
		cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
		if err != nil {
			return nil, fmt.Errorf("image %d: %w", i, err)
		}
		if cfg.Width <= 0 || cfg.Height <= 0 || cfg.Width > remaining/cfg.Height {
			return nil, fmt.Errorf("image %d exceeds the decoded pixel budget", i)
		}
		remaining -= cfg.Width * cfg.Height
	}
	out := make([]image.Image, len(data))
	for i, raw := range data {
		img, _, err := image.Decode(bytes.NewReader(raw))
		if err != nil {
			return nil, fmt.Errorf("image %d: %w", i, err)
		}
		out[i] = img
	}
	return out, nil
}

type clipstralIndexedEmbedding struct {
	Object    string    `json:"object"`
	Index     int       `json:"index"`
	Embedding []float32 `json:"embedding"`
}

func registerClipstralRoutes(mux *http.ServeMux, model *gopherllm.ClipstralModel) {
	if model == nil {
		return
	}
	// Vision requests can hold full-resolution frame inputs and a large
	// attention workspace while sharing the host's projection workers.
	sem := make(chan struct{}, 1)
	mux.HandleFunc("/v1/multimodal/embeddings", withLimit(sem, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", http.MethodPost)
			writeAPIError(w, 405, "method_not_allowed", "", "POST required")
			return
		}
		var b clipstralRequest
		d := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<20))
		d.DisallowUnknownFields()
		err := d.Decode(&b)
		if err == nil {
			if err = d.Decode(new(json.RawMessage)); err == io.EOF {
				err = nil
			} else if err == nil {
				err = errors.New("unexpected second JSON value")
			}
		}
		if err != nil {
			var limit *http.MaxBytesError
			if errors.As(err, &limit) {
				writeAPIError(w, 413, "request_too_large", "", "request exceeds 16 MiB")
				return
			}
			writeAPIError(w, 400, "invalid_input", "", "expected one JSON request")
			return
		}
		sources := 0
		for _, present := range []bool{b.Text != nil, b.Texts != nil, b.Image != nil, b.Images != nil, b.Frames != nil} {
			if present {
				sources++
			}
		}
		if sources != 1 || b.Size < 0 || b.Size > 1200 || b.Text != nil && (b.Size != 0 || len(*b.Text) > 256<<10) ||
			b.Frames != nil && (len(b.Frames) == 0 || len(b.Frames) > 16) {
			writeAPIError(w, 400, "invalid_input", "", "specify one of text, texts, image, images or 1–16 frames")
			return
		}
		if b.Images != nil && (len(b.Images) == 0 || len(b.Images) > 128) {
			writeAPIError(w, 400, "invalid_input", "images", "expected 1–128 images")
			return
		}
		if b.Texts != nil {
			total := 0
			for _, text := range b.Texts {
				total += len(text)
			}
			if len(b.Texts) == 0 || len(b.Texts) > 128 || b.Size != 0 || total > 256<<10 {
				writeAPIError(w, 400, "invalid_input", "texts", "expected 1–128 texts totaling at most 256 KiB and no resize")
				return
			}
			results, err := model.EmbedBatch(r.Context(), b.Texts)
			if err != nil {
				inferenceAPIError(w, err)
				return
			}
			data := make([]clipstralIndexedEmbedding, len(results))
			for i, result := range results {
				data[i] = clipstralIndexedEmbedding{Object: "embedding", Index: i, Embedding: result.Embedding}
			}
			writeJSON(w, map[string]any{"object": "list", "data": data})
			return
		}
		var embedding []float32
		switch {
		case b.Text != nil:
			embedding, err = model.EmbedText(r.Context(), *b.Text)
		default:
			input := b.Frames
			pixels := clipstralRequestPixels
			if b.Image != nil {
				input = [][]byte{b.Image}
			} else if b.Images != nil {
				input = b.Images
			} else {
				pixels = clipstralRequestVideoPixels
			}
			images, decodeErr := decodeClipstralImages(input, pixels)
			if decodeErr != nil {
				writeAPIError(w, 400, "invalid_input", "", decodeErr.Error())
				return
			}
			switch {
			case b.Image != nil:
				embedding, err = model.EmbedImage(r.Context(), images[0], b.Size)
			case b.Images != nil:
				results, batchErr := model.EmbedImages(r.Context(), images, b.Size)
				if batchErr != nil {
					inferenceAPIError(w, batchErr)
					return
				}
				data := make([]clipstralIndexedEmbedding, len(results))
				for i, result := range results {
					data[i] = clipstralIndexedEmbedding{Object: "embedding", Index: i, Embedding: result}
				}
				writeJSON(w, map[string]any{"object": "list", "data": data})
				return
			default:
				embedding, err = model.EmbedVideoFrames(r.Context(), images, b.Size)
			}
		}
		if err != nil {
			inferenceAPIError(w, err)
			return
		}
		writeJSON(w, map[string]any{"object": "embedding", "embedding": embedding})
	}))
}
