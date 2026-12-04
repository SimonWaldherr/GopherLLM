// gopherllm-eval evaluates configurable Chat Completions endpoints. It owns no
// model and never downloads weights. Fixtures and predicates are replaceable.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"runtime"
	"strings"
	"time"
)

type fixture struct {
	ID             string           `json:"id"`
	MaxTokens      int              `json:"max_tokens,omitempty"`
	AllowLength    bool             `json:"allow_length,omitempty"`
	Equals         *string          `json:"equals,omitempty"`
	Task           string           `json:"task"`
	Messages       []map[string]any `json:"messages"`
	Tools          []map[string]any `json:"tools,omitempty"`
	ResponseFormat map[string]any   `json:"response_format,omitempty"`
	Contains       []string         `json:"contains,omitempty"`
	JSONEquals     map[string]any   `json:"json_equals,omitempty"`
	ToolArguments  map[string]any   `json:"tool_arguments,omitempty"`
	ToolName       string           `json:"tool_name,omitempty"`
}
type measurement struct {
	Fixture            string   `json:"fixture"`
	Task               string   `json:"task"`
	Repetition         int      `json:"repetition"`
	Conformant         bool     `json:"api_conformant"`
	OutputValid        bool     `json:"output_valid"`
	Semantic           *bool    `json:"semantic_predicate_pass"`
	TTFTMS             *float64 `json:"ttft_ms"`
	EndToEndMS         float64  `json:"end_to_end_ms"`
	MaxTokens          int      `json:"max_tokens"`
	PromptTokens       *int     `json:"prompt_tokens"`
	CachedPromptTokens *int     `json:"cached_prompt_tokens"`
	CompletionTokens   int      `json:"completion_tokens"`
	FinishReason       string   `json:"finish_reason,omitempty"`
	OutputSHA256       string   `json:"output_sha256,omitempty"`
	DecodeTPS          *float64 `json:"observed_decode_tokens_per_second"`
	ClientHeapBytes    uint64   `json:"client_heap_bytes_after"`
	ServerPeakRSSBytes *uint64  `json:"server_peak_rss_bytes"`
	Error              string   `json:"error,omitempty"`
}
type runConfig struct {
	endpoint, model, token string
	maxTokens              int
	seed                   int64
	timeout                time.Duration
	serverPID              int
}

func main() {
	if err := run(context.Background(), os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

type streamedCall struct {
	Name, Args, ID string
}

func evaluate(parent context.Context, client *http.Client, cfg runConfig, f fixture) measurement {
	if f.MaxTokens > 0 {
		cfg.maxTokens = f.MaxTokens
	}
	m := measurement{Fixture: f.ID, Task: f.Task, MaxTokens: cfg.maxTokens}
	stopMemory := sampleRSS(parent, cfg.serverPID)
	start := time.Now()
	finish := func() measurement {
		m.EndToEndMS = float64(time.Since(start)) / float64(time.Millisecond)
		m.ServerPeakRSSBytes = stopMemory()
		var stats runtime.MemStats
		runtime.ReadMemStats(&stats)
		m.ClientHeapBytes = stats.HeapAlloc
		return m
	}
	payload := map[string]any{"model": cfg.model, "messages": f.Messages, "max_tokens": cfg.maxTokens, "temperature": 0, "seed": cfg.seed, "stream": true, "stream_options": map[string]any{"include_usage": true}}
	if len(f.Tools) > 0 {
		payload["tools"] = f.Tools
		payload["tool_choice"] = "required"
	}
	if f.ResponseFormat != nil {
		payload["response_format"] = f.ResponseFormat
	}
	body, err := json.Marshal(payload)
	if err != nil {
		m.Error = "invalid_fixture"
		return finish()
	}
	ctx, cancel := context.WithTimeout(parent, cfg.timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "POST", cfg.endpoint, bytes.NewReader(body))
	if err != nil {
		m.Error = "invalid_endpoint"
		return finish()
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.token != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.token)
	}
	resp, err := client.Do(req)
	if err != nil {
		m.Error = "transport_error"
		return finish()
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		m.Error = fmt.Sprintf("http_%d", resp.StatusCode)
		return finish()
	}
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		m.Error = "not_sse"
		return finish()
	}
	scanner := bufio.NewScanner(io.LimitReader(resp.Body, 16<<20))
	scanner.Buffer(make([]byte, 8192), 1<<20)
	scanner.Split(splitSSEEvents)
	var output strings.Builder
	calls := make(map[int]streamedCall)
	done, terminal, usageSeen := false, false, false
	valid := true
	reason := ""
	var first, last time.Time
	for scanner.Scan() {
		var lines []string
		for _, line := range strings.Split(scanner.Text(), "\n") {
			if strings.HasPrefix(line, "data:") {
				lines = append(lines, strings.TrimPrefix(strings.TrimPrefix(line, "data:"), " "))
			}
		}
		if len(lines) == 0 {
			continue
		}
		data := strings.Join(lines, "\n")
		if data == "[DONE]" {
			done = true
			break
		}
		var chunk struct {
			Object string          `json:"object"`
			Model  string          `json:"model"`
			Error  json.RawMessage `json:"error"`
			Usage  *struct {
				PromptTokens     *int `json:"prompt_tokens"`
				CompletionTokens int  `json:"completion_tokens"`
				PromptDetails    struct {
					CachedTokens *int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
			Choices []struct {
				Index  int     `json:"index"`
				Finish *string `json:"finish_reason"`
				Delta  struct {
					Content string `json:"content"`
					Calls   []struct {
						Index    int    `json:"index"`
						ID       string `json:"id"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(data), &chunk) != nil || chunk.Object != "chat.completion.chunk" || chunk.Model != cfg.model || len(chunk.Error) > 0 {
			valid = false
			continue
		}
		if chunk.Usage != nil {
			usageSeen = true
			m.PromptTokens = chunk.Usage.PromptTokens
			m.CachedPromptTokens = chunk.Usage.PromptDetails.CachedTokens
			m.CompletionTokens = chunk.Usage.CompletionTokens
		}
		for _, choice := range chunk.Choices {
			if choice.Index != 0 {
				valid = false
			}
			if choice.Finish != nil {
				if terminal {
					valid = false
				}
				terminal = true
				reason = *choice.Finish
			}
			if choice.Delta.Content != "" || len(choice.Delta.Calls) > 0 {
				now := time.Now()
				if first.IsZero() {
					first = now
					v := float64(now.Sub(start)) / float64(time.Millisecond)
					m.TTFTMS = &v
				}
				last = now
			}
			output.WriteString(choice.Delta.Content)
			for _, call := range choice.Delta.Calls {
				x := calls[call.Index]
				x.Name += call.Function.Name
				x.Args += call.Function.Arguments
				x.ID += call.ID
				calls[call.Index] = x
			}
		}
	}
	text := output.String()
	m.Conformant = valid && done && terminal && usageSeen && scanner.Err() == nil
	m.FinishReason = reason
	textFinished := reason == "stop" || f.AllowLength && reason == "length"
	m.OutputValid = (textFinished && strings.TrimSpace(text) != "") || (reason == "tool_calls" && len(calls) > 0)
	if f.ResponseFormat != nil {
		var obj map[string]any
		m.OutputValid = m.OutputValid && json.Unmarshal([]byte(text), &obj) == nil && obj != nil
	}
	ids := map[string]bool{}
	for index, call := range calls {
		if index < 0 || index >= len(calls) || ids[call.ID] {
			m.OutputValid = false
		}
		ids[call.ID] = true
		var obj map[string]any
		if call.ID == "" || call.Name == "" || json.Unmarshal([]byte(call.Args), &obj) != nil || obj == nil {
			m.OutputValid = false
		}
	}
	if !m.Conformant {
		m.Error = "invalid_or_incomplete_stream"
	} else if m.OutputValid {
		m.OutputSHA256 = outputDigest(text, calls)
	}
	if !first.IsZero() && last.After(first) && m.CompletionTokens > 1 && len(calls) == 0 {
		v := float64(m.CompletionTokens-1) / last.Sub(first).Seconds()
		m.DecodeTPS = &v
	}
	if f.Equals != nil || len(f.Contains) > 0 || len(f.JSONEquals) > 0 || f.ToolName != "" {
		pass := m.Conformant && m.OutputValid
		if f.Equals != nil {
			pass = pass && strings.TrimSpace(text) == *f.Equals
		}
		for _, word := range f.Contains {
			pass = pass && strings.Contains(strings.ToLower(text), strings.ToLower(word))
		}
		if len(f.JSONEquals) > 0 {
			var obj map[string]any
			if json.Unmarshal([]byte(text), &obj) != nil {
				pass = false
			}
			for k, want := range f.JSONEquals {
				actual, exists := obj[k]
				a, _ := json.Marshal(actual)
				b, _ := json.Marshal(want)
				pass = pass && exists && bytes.Equal(a, b)
			}
		}
		if f.ToolName != "" {
			found := false
			for _, c := range calls {
				matches := c.Name == f.ToolName
				var args map[string]any
				if json.Unmarshal([]byte(c.Args), &args) != nil {
					matches = false
				}
				for k, want := range f.ToolArguments {
					actual, exists := args[k]
					a, _ := json.Marshal(actual)
					b, _ := json.Marshal(want)
					matches = matches && exists && bytes.Equal(a, b)
				}
				found = found || matches
			}
			pass = pass && found
		}
		m.Semantic = &pass
	}
	return finish()
}
func syntheticFixtures() []fixture {
	msg := func(text string) []map[string]any { return []map[string]any{{"role": "user", "content": text}} }
	return []fixture{
		{ID: "extract", Task: "extraction", Messages: msg("Extract the integer count from: There are 7 blue boxes. Return JSON with key count."), ResponseFormat: map[string]any{"type": "json_object"}, JSONEquals: map[string]any{"count": 7}},
		{ID: "summary", Task: "summary", Messages: msg("Summarize in one sentence: The launch was scheduled Monday. Testing found a defect. The team moved the launch to Friday. Include Friday."), Contains: []string{"Friday"}},
		{ID: "tool", Task: "tool-use", Messages: msg("Call lookup with key alpha."), Tools: []map[string]any{{"type": "function", "function": map[string]any{"name": "lookup", "parameters": map[string]any{"type": "object", "properties": map[string]any{"key": map[string]any{"type": "string"}}, "required": []string{"key"}}}}}, ToolName: "lookup", ToolArguments: map[string]any{"key": "alpha"}},
		{ID: "german", Task: "multilingual", Messages: msg("Übersetze ins Englische, antworte nur mit dem Wort: Katze"), Contains: []string{"cat"}},
		{ID: "long", Task: "long-context", Messages: msg("Remember the code: ORBIT-732.\n" + strings.Repeat("This is irrelevant synthetic filler.\n", 120) + "Return only the remembered code."), Contains: []string{"ORBIT-732"}},
	}
}

// splitSSEEvents retains data lines until the empty line terminating an event.
// CRLF and LF framing are both accepted; incomplete EOF events are rejected.
func splitSSEEvents(data []byte, atEOF bool) (int, []byte, error) {
	end := bytes.Index(data, []byte("\n\n"))
	delimiter := 2
	if crlf := bytes.Index(data, []byte("\r\n\r\n")); crlf >= 0 && (end < 0 || crlf < end) {
		end, delimiter = crlf, 4
	}
	if end >= 0 {
		return end + delimiter, bytes.ReplaceAll(data[:end], []byte("\r\n"), []byte("\n")), nil
	}
	if atEOF && len(bytes.TrimSpace(data)) > 0 {
		return 0, nil, fmt.Errorf("unterminated SSE event")
	}
	return 0, nil, nil
}
