package server

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func choiceRequest(h http.Handler, fields string) *httptest.ResponseRecorder {
	body := `{"messages":[{"role":"user","content":"a"}],` + fields + `}`
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	return w
}

func TestChatOutputChoicesAndBufferedStream(t *testing.T) {
	r, err := gopherllm.RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	opts := gopherllm.DefaultGenerationOptions()
	opts.SystemPrompt = ""
	opts.MaxTokens = 4
	opts.OutputChoices = []string{"ab"}
	// Implicit skills stay off for literal choices. Explicit requests
	// for skills are rejected in TestChatOutputChoiceConflicts.
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "lookup.md"), []byte("Example skill"), 0600); err != nil {
		t.Fatal(err)
	}
	h := NewHandler(r, HandlerOptions{Defaults: opts, SkillsDir: dir})
	for _, test := range []struct {
		fields string
		label  string
		stream bool
	}{
		{`"stream":false`, "ab", false},
		{`"gopherllm_choices":["cd"],"response_format":{"type":"text"}`, "cd", false},
		{`"gopherllm_choices":["bc"],"stream":true,"stream_options":{"include_usage":true}`, "bc", true},
		{`"stream":true,"stream_options":{"include_usage":true}`, "ab", true},
	} {
		w := choiceRequest(h, test.fields)
		body := w.Body.String()
		if w.Code != 200 || !strings.Contains(body, `"content":"`+test.label+`"`) {
			t.Fatalf("%s: %d %s", test.fields, w.Code, body)
		}
		if test.stream && (!strings.Contains(body, `"usage":{`) || !strings.HasSuffix(body, "data: [DONE]\n\n")) {
			t.Fatalf("invalid SSE %s", body)
		}
	}
	for _, fields := range []string{
		`"stream":true,"max_tokens":1`,
		`"stream":true,"gopherllm_choices":["z"]`,
	} {
		w := choiceRequest(h, fields)
		if w.Code != 422 || strings.Contains(w.Body.String(), "data:") || !strings.Contains(w.Body.String(), `"error":`) {
			t.Fatalf("published invalid choice for %s: %d %s", fields, w.Code, w.Body.String())
		}
	}
}

func TestChatOutputChoiceConflicts(t *testing.T) {
	r, err := gopherllm.RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	opts := gopherllm.DefaultGenerationOptions()
	opts.OutputChoices = []string{"a", "b"}
	h := NewHandler(r, HandlerOptions{Defaults: opts})
	for _, fields := range []string{
		`"gopherllm_choices":[]`,
		`"gopherllm_choices":["yes","yes"]`,
		`"gopherllm_choices":[""]`,
		`"response_format":{"type":"json_object"}`,
		`"tools":[{"type":"function","function":{"name":"f"}}]`,
		`"gopherllm_skills":true`,
		`"gopherllm_rag":true`,
		`"gopherllm_wikimedia":true`,
		`"gopherllm_openstreetmap":true`,
		`"stop":"x"`,
	} {
		w := choiceRequest(h, fields)
		if w.Code != 400 || !strings.Contains(w.Body.String(), `"error":`) {
			t.Errorf("expected a request error for %s, got %d %s", fields, w.Code, w.Body.String())
		}
	}
}

func TestChatOutputChoicesNeverForwarded(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("forwarded a constrained request to the upstream")
	}))
	defer upstream.Close()
	remote := newRemoteState()
	if err := remote.configure(remoteConfigRequest{BaseURL: upstream.URL}); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{`"gopherllm_choices":["a"]`, `"GopherLLM_Choices":["a"]`} {
		w := choiceRequest(http.HandlerFunc(remote.proxyChat), field)
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "unsupported_request") {
			t.Fatalf("remote choices: %d %s", w.Code, w.Body.String())
		}
	}
}
