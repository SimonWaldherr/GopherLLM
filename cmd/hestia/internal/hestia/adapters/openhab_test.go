package adapters

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestStateEventsAndConservativeSelection(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/rest/items":
			io.WriteString(w, `[{"name":"Weather","type":"Number:Temperature","unit":"°C"},{"name":"Mystery","type":"String"}]`)
		case "/rest/items/Weather":
			io.WriteString(w, `{"name":"Weather","type":"Number:Temperature","state":"10 °C"}`)
		case "/rest/events":
			w.Header().Set("Content-Type", "text/event-stream")
			for _, kind := range []string{"ItemStateEvent", "ItemStatePredictedEvent"} {
				value := "68 °F"
				if kind != "ItemStateEvent" {
					value = "99 °C"
				}
				fmt.Fprintf(w, "data: {\"topic\":\"openhab/items/Weather/state\",\"type\":%q,\"payload\":\"{\\\"value\\\":\\\"%s\\\"}\"}\n\n", kind, value)
			}
		default:
			t.Error(r.URL)
		}
	}))
	defer server.Close()
	c := OpenConfig{Endpoint: server.URL, Items: []Selection{{Item: "Weather", Room: "Garden"}}}
	h, e := NewOpenHAB(t.Context(), c, "token")
	if e != nil {
		t.Fatal(e)
	}
	if e = h.Apply(t.Context(), "Weather", "set_temperature", map[string]any{"temperature": 26}); e == nil {
		t.Fatal("sensor accepted write")
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan struct{})
	go func() { defer close(done); h.Watch(ctx) }()
	deadline := time.Now().Add(2 * time.Second)
	for {
		h.mu.Lock()
		v := h.cache["Weather"].State["number"]
		h.mu.Unlock()
		if v == float64(20) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal(v)
		}
		time.Sleep(time.Millisecond * 10)
	}
	cancel()
	<-done
	st, at, e := h.Recent(t.Context(), "Weather")
	if e != nil || at.IsZero() || st["number"] != float64(20) {
		t.Fatal(st, at, e)
	}
	c.Items[0].Item = "Mystery"
	if _, e = NewOpenHAB(t.Context(), c, "token"); e == nil {
		t.Fatal("unknown item accepted")
	}
}
func TestOpenHABStates(t *testing.T) {
	for _, test := range []struct {
		kind, typ, raw, key string
		want                any
	}{
		{"contact", "Contact", "OPEN", "open", true},
		{"light", "Color", "120,80,30", "brightness", float64(30)},
		{"temperature", "Number:Temperature", "293.15 K", "number", float64(20)},
		{"shutter", "Rollershutter", "50", "number", float64(50)},
		{"energy", "Number:Energy", "2000 Wh", "number", float64(2)},
	} {
		st, e := parseState(Item{Kind: test.kind, Type: test.typ}, test.raw)
		if e != nil || st[test.key] != test.want {
			t.Fatal(test, st, e)
		}
	}
	for _, raw := range []string{"NULL", "UNDEF", "NaN", "Inf", "101"} {
		if _, e := parseState(Item{Kind: "light", Type: "Dimmer"}, raw); e == nil {
			t.Fatal(raw)
		}
	}
}
