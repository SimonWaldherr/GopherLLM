package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func TestClipstralRouteValidatesRequest(t *testing.T) {
	mux := http.NewServeMux()
	registerClipstralRoutes(mux, new(gopherllm.ClipstralModel))
	for _, tc := range []struct {
		method, body string
		status       int
	}{
		{http.MethodGet, "", 405},
		{http.MethodPost, `{}`, 400},
		{http.MethodPost, `{"text":"x","image":"aA=="}`, 400},
		{http.MethodPost, `{"frames":[]}`, 400},
		{http.MethodPost, `{"images":[]}`, 400},
		{http.MethodPost, `{"images":["aA=="]}`, 400},
		{http.MethodPost, `{"images":["aA=="],"frames":["aA=="]}`, 400},
		{http.MethodPost, `{"texts":[]}`, 400},
		{http.MethodPost, `{"text":"x","texts":["x"]}`, 400},
		{http.MethodPost, `{"texts":["x"],"size":224}`, 400},
		{http.MethodPost, `{"image":"aA=="}`, 400},
		{http.MethodPost, `{"text":"x"} {}`, 400},
	} {
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(tc.method, "/v1/multimodal/embeddings", strings.NewReader(tc.body)))
		if rec.Code != tc.status {
			t.Errorf("%s %s: %d want %d (%s)", tc.method, tc.body, rec.Code, tc.status, rec.Body)
		}
	}
}

func TestClipstralVideoSourceBudget(t *testing.T) {
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, image.NewGray(image.Rect(0, 0, 1036, 1036))); err != nil {
		t.Fatal(err)
	}
	frames := slices.Repeat([][]byte{encoded.Bytes()}, 16)
	if _, err := decodeClipstralImages(frames, clipstralRequestPixels); err == nil {
		t.Fatal("expected sixteen full-resolution frames to exceed the image budget")
	}
	got, err := decodeClipstralImages(frames, clipstralRequestVideoPixels)
	if err != nil || len(got) != 16 {
		t.Fatalf("decoded source frames=%d, error=%v", len(got), err)
	}
}

func TestClipstralRouteWithCheckpoint(t *testing.T) {
	path := os.Getenv("GOPHERLLM_CLIPSTRAL_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_CLIPSTRAL_MODEL")
	}
	model, err := gopherllm.OpenClipstral(t.Context(), path, gopherllm.ClipstralOptions{Metal: os.Getenv("GOPHERLLM_CLIPSTRAL_METAL") == "1"})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	h := NewHandler(nil, HandlerOptions{ClipstralModel: model})
	defer h.Close()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/multimodal/embeddings", strings.NewReader(`{"text":"iconic windmill"}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("%d: %s", rec.Code, rec.Body)
	}
	var reply struct{ Embedding []float32 }
	if err := json.Unmarshal(rec.Body.Bytes(), &reply); err != nil {
		t.Fatal(err)
	}
	if err := validateEmbeddingVector(reply.Embedding, 1024); err != nil {
		t.Fatal(fmt.Errorf("clipstral reply: %w", err))
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/multimodal/embeddings",
		strings.NewReader(`{"texts":["iconic windmill","", "gothic cathedral"]}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("%d: %s", rec.Code, rec.Body)
	}
	var batch struct{ Data []clipstralIndexedEmbedding }
	if err := json.Unmarshal(rec.Body.Bytes(), &batch); err != nil {
		t.Fatal(err)
	}
	if len(batch.Data) != 3 {
		t.Fatalf("batch returned %d results", len(batch.Data))
	}
	for i, row := range batch.Data {
		if row.Index != i {
			t.Fatalf("got index %d, want %d", row.Index, i)
		}
		if err := validateEmbeddingVector(row.Embedding, 1024); err != nil {
			t.Fatal(err)
		}
	}
	for i, value := range batch.Data[0].Embedding {
		if diff := value - reply.Embedding[i]; diff < -1e-4 || diff > 1e-4 {
			t.Fatalf("batch changed the first text's vector at %d: %g", i, diff)
		}
	}
	t.Run("images", func(t *testing.T) {
		var images []image.Image
		var payload [][]byte
		for i, width := range []int{56, 112, 56} {
			img := image.NewRGBA(image.Rect(0, 0, width, 56))
			for y := range 56 {
				for x := range width {
					img.SetRGBA(x, y, color.RGBA{R: uint8(x * (i + 1)), G: uint8(y * (3 - i)), B: uint8(i * 83), A: 255})
				}
			}
			var encoded bytes.Buffer
			if err := png.Encode(&encoded, img); err != nil {
				t.Fatal(err)
			}
			images = append(images, img)
			payload = append(payload, encoded.Bytes())
		}
		raw, err := json.Marshal(clipstralRequest{Images: payload, Size: 56})
		if err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/multimodal/embeddings", bytes.NewReader(raw)))
		if rec.Code != http.StatusOK {
			t.Fatalf("%d: %s", rec.Code, rec.Body)
		}
		var response struct {
			Object string
			Data   []clipstralIndexedEmbedding
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
			t.Fatal(err)
		}
		if response.Object != "list" || len(response.Data) != len(images) {
			t.Fatalf("unexpected object %q with %d entries", response.Object, len(response.Data))
		}
		for i, row := range response.Data {
			if row.Index != i || row.Object != "embedding" {
				t.Fatalf("result %d: index %d, object %q", i, row.Index, row.Object)
			}
			if err := validateEmbeddingVector(row.Embedding, 1024); err != nil {
				t.Fatal(err)
			}
			want, err := model.EmbedImage(t.Context(), images[i], 56)
			if err != nil {
				t.Fatal(err)
			}
			for j, value := range row.Embedding {
				if diff := value - want[j]; diff < -1e-4 || diff > 1e-4 {
					t.Fatalf("batch changed image %d channel %d: %g", i, j, diff)
				}
			}
		}
	})
}
