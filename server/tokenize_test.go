package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/internal/tokenizer"
)

func TestTokenizeActiveModel(t *testing.T) {
	r, err := gopherllm.RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	var observed RequestObservation
	h := NewHandler(r, HandlerOptions{
		DeploymentMode: DeploymentManaged, AdminToken: "secret",
		ObserveRequest: func(o RequestObservation) { observed = o },
	})
	defer h.Close()
	for _, tc := range []struct {
		method, body string
		status       int
	}{
		{"GET", "", 405},
		{"POST", `{"text":"a","model":"other"}`, 404},
		{"POST", `{"text":"a","unknown":true}`, 400},
		{"POST", `{"text":null}`, 400},
		{"POST", `{"text":"` + strings.Repeat("x", 65537) + `"}`, 400},
		{"POST", `{"text":"ab","model":"tiny"}`, 200},
		{"POST", `{"text":"ab"}`, 200},
	} {
		req := httptest.NewRequest(tc.method, "/v1/tokenize", strings.NewReader(tc.body))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != tc.status || observed.Endpoint != req.URL.Path || observed.Status != tc.status {
			t.Fatalf("%s, status %d, observation %+v: %s", tc.method, rec.Code, observed, rec.Body.String())
		}
		if rec.Code == http.StatusOK {
			var got struct {
				Model string `json:"model"`
				tokenizer.Inspection
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
				t.Fatal(err)
			}
			if got.Model != "tiny" || got.TokenCount != 3 || !slices.Equal(got.IDs, []uint32{1, 3, 4}) ||
				!slices.Equal(got.Pieces, []tokenizer.InspectedPiece{{Text: "<s>"}, {Text: "a"}, {Text: "b"}}) {
				t.Fatalf("inspection: %s", rec.Body.String())
			}
		}
	}
}

func TestTokenizeRequiresLocalModel(t *testing.T) {
	for _, mode := range []DeploymentMode{DeploymentLocal, DeploymentBrowser} {
		h := NewHandler(nil, HandlerOptions{DeploymentMode: mode})
		req := httptest.NewRequest(http.MethodPost, "/v1/tokenize", strings.NewReader(`{"text":"abc"}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		h.Close()
		want := 503
		if mode == DeploymentBrowser {
			want = 404
		}
		if rec.Code != want {
			t.Fatalf("%s, status %d: %s", mode, rec.Code, rec.Body.String())
		}
	}
}
