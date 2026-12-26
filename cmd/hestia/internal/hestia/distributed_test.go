package hestia

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/SimonWaldherr/GopherLLM/cmd/hestia/internal/hestia/adapters"
)

func demo(t *testing.T) *App {
	t.Helper()
	cfg := DefaultConfig()
	cfg.DataDir = t.TempDir()
	cfg.LocalOnly = true
	cfg.Research.Wikipedia = true
	runtime, e := OpenRuntime(t.Context(), cfg, "", io.Discard)
	if e != nil {
		t.Fatal(e)
	}
	t.Cleanup(func() { runtime.Close() })
	if runtime.App.Wikipedia != nil {
		t.Fatal("local-only enabled external search")
	}
	return runtime.App
}
func TestRoomsAndPolicy(t *testing.T) {
	a := demo(t)
	run := func(conv, room, text string) *Turn {
		ctx := context.WithValue(t.Context(), sessionKey{}, session{Room: room, Control: true})
		turn, e := a.ProcessText(ctx, conv, text)
		if e != nil {
			t.Fatal(e)
		}
		return turn
	}
	check := func(id, key string, want any) {
		st, e := a.Adapter.State(t.Context(), "sim:"+id)
		if e != nil || st[key] != want {
			t.Fatalf("%s %v expected %v, got %v", id, key, want, st)
		}
	}
	run("a", "Küche", "Hey Hestia, mach hier das Licht an.")
	check("light_kitchen", "power", true)
	run("b", "Flur", "turn on the light")
	check("hall", "power", true)
	run("a", "Küche", "Mach's hier zwei Grad wärmer.")
	check("heat", "number", float64(22))
	run("b", "Flur", "Mach's a bisserl dunkler.")
	check("hall", "brightness", float64(90))
	run("a", "Küche", "Mach das Licht aus")
	run("a", "Küche", "Und im Flur auch.")
	check("hall", "power", false)
	q := run("a", "Küche", "Wie warm ist es bei uns im Wohnzimmer?")
	if !strings.Contains(q.Result, "21.5") {
		t.Fatal(q)
	}
	q = run("a", "Küche", "Ist irgendwo noch ein Fenster auf?")
	if !strings.Contains(q.Result, "OPEN") {
		t.Fatal(q)
	}
	group := run("a", "Küche", "Schalt überall das Licht aus, außer im Kinderzimmer.")
	if group.Status != TurnClarifying || len(group.Candidates) != 4 {
		t.Fatal(group)
	}
	for _, d := range group.Candidates {
		if d.Kind != "light" || d.Room == "Kinderzimmer" {
			t.Fatal(d)
		}
	}
	if run("a", "Küche", "Schalt überall das Licht aus, außer im Büro.").Status == TurnClarifying {
		t.Fatal("unknown exclusion broadened group")
	}
	for _, bad := range []string{`{"action":"on","target":"X","url":"oops"}`, `{"action":"on","target":"X"}{}`, `{"action":"toggle","target":"X"}`} {
		if _, ok := decodeSuggestion(bad); ok {
			t.Fatal(bad)
		}
	}
}
func TestPairedVoice(t *testing.T) {
	a := demo(t)
	a.Speech = &SpeechHost{backend: "test", transcribe: func(ctx context.Context, b []byte) (string, error) {
		if string(b) != "abcd" {
			return "", fmt.Errorf("bad audio")
		}
		return "Hey Hestia, turn on the light", nil
	}}
	h, e := startHub(a, "127.0.0.1:0")
	if e != nil {
		t.Fatal(e)
	}
	a.hub = h
	cert, e := x509.ParseCertificate(h.server.TLSConfig.Certificates[0].Certificate[0])
	if e != nil {
		t.Fatal(e)
	}
	roots := x509.NewCertPool()
	roots.AddCert(cert)
	client := http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: roots, ServerName: "hestia.local", MinVersion: tls.VersionTLS13}}, Timeout: 5 * time.Second}
	defer client.CloseIdleConnections()
	call := func(want int, key, path, b, clip string, out any) {
		t.Helper()
		req, e := http.NewRequest("POST", "https://"+h.server.Addr+"/v1/"+path, strings.NewReader(b))
		if e != nil {
			t.Fatal(e)
		}
		req.Header.Set("Authorization", "Bearer "+key)
		req.Header.Set("X-Clip", clip)
		req.Header.Set("Origin", "https://"+h.server.Addr)
		req.Header.Set("X-Wake", "Hey Hestia")
		req.Header.Set("Content-Type", "audio/pcm;rate=16000;channels=1;format=s16le")
		r, e := client.Do(req)
		if e != nil {
			t.Fatal(e)
		}
		defer r.Body.Close()
		if r.StatusCode != want {
			t.Fatalf("%s: got %d want %d", path, r.StatusCode, want)
		}
		if out != nil {
			if e = json.NewDecoder(r.Body).Decode(out); e != nil {
				t.Fatal(e)
			}
		}
	}
	pair := func(control bool) string {
		inv, e := a.Admin(t.Context(), AdminRequest{Action: "invite", Name: "iPad", Room: "Küche", Control: control, Language: "en"})
		if e != nil {
			t.Fatal(e)
		}
		pin, code, _ := strings.Cut(inv.Code, ".")
		if pin != digest(cert.Raw) {
			t.Fatal("pin mismatch")
		}
		var reply struct{ Token string }
		call(200, code, "pair", "", "", &reply)
		call(403, code, "pair", "", "", nil)
		return reply.Token
	}
	call(401, "", "status", "", "", nil)
	one, two := pair(true), pair(false)
	var clip string
	call(200, one, "begin", "", "", &clip)
	call(200, one, "chunk", "ab", clip, nil)
	call(400, two, "finish", "cd", clip, nil)
	var turn Turn
	call(200, one, "finish", "cd", clip, &turn)
	if turn.Status != TurnCompleted || turn.ResolvedTarget == nil || turn.ResolvedTarget.ID != "sim:light_kitchen" {
		t.Fatal(turn)
	}
	call(400, one, "finish", "cd", clip, nil)
	call(200, one, "begin", "", "", &clip)
	call(200, one, "cancel", "", "", nil)
	call(400, one, "finish", "abcd", clip, nil)
	call(200, two, "text", `{"Text":"turn off the light"}`, "", &turn)
	if turn.Status != TurnFailed {
		t.Fatal(turn)
	}
	call(200, one, "text", `{"Text":"turn off all lights"}`, "", &turn)
	if turn.Status != TurnClarifying {
		t.Fatal(turn)
	}
	confirm := fmt.Sprintf(`{"Turn":%q}`, turn.ID)
	call(403, two, "confirm", confirm, "", nil)
	call(200, one, "confirm", confirm, "", &turn)
	if turn.Status != TurnCompleted {
		t.Fatal(turn)
	}
	call(409, one, "confirm", confirm, "", nil)
	_, e = a.Admin(t.Context(), AdminRequest{Action: "revoke", ID: digest([]byte(one))})
	if e != nil {
		t.Fatal(e)
	}
	call(401, one, "status", "", "", nil)
}
func TestOpenHABFlow(t *testing.T) {
	var posts, reads atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		token, _, _ := r.BasicAuth()
		if token != "api-token" {
			w.WriteHeader(401)
			return
		}
		switch r.URL.Path {
		case "/rest/items":
			fmt.Fprint(w, `[
 {"name":"Kitchen","type":"Group","label":"Küche","tags":["Kitchen"]},
 {"name":"Fixture","type":"Group","groupNames":["Kitchen"],"tags":["Lightbulb"]},
 {"name":"Lamp","label":"Insel","type":"Switch","groupNames":["Fixture"]},
 {"name":"Status","type":"Switch"},{"name":"Auto","type":"Dimmer"},
 {"name":"Meter","type":"Number:Energy","unit":"Wh"},{"name":"Lock","type":"String"}]`)
		case "/rest/items/Status":
			state := "OFF"
			if posts.Load() > 0 && reads.Add(1) >= 2 {
				state = "ON"
			}
			fmt.Fprintf(w, `{"name":"Status","type":"Switch","state":%q}`, state)
		case "/rest/items/Lamp", "/rest/items/Auto":
			if r.Method == "GET" {
				fmt.Fprint(w, `{"name":"Auto","type":"Dimmer","state":"50"}`)
				return
			}
			b, _ := io.ReadAll(r.Body)
			if r.Method != "POST" || string(b) != "ON" || r.Header.Get("Content-Type") != "text/plain" {
				t.Errorf("unexpected command %s %s", r.Method, b)
			}
			posts.Add(1)
			w.WriteHeader(202)
		case "/rest/persistence/items/Meter":
			start, _ := time.Parse(time.RFC3339, r.URL.Query().Get("starttime"))
			end, _ := time.Parse(time.RFC3339, r.URL.Query().Get("endtime"))
			fmt.Fprintf(w, `{"data":[{"time":%d,"state":"3500"},{"time":%d,"state":"500"}]}`, end.UnixMilli(), start.UnixMilli())
		case "/rest/events":
			w.WriteHeader(503)
		default:
			t.Errorf("unexpected request %s", r.URL)
			w.WriteHeader(404)
		}
	}))
	defer server.Close()
	c := DefaultConfig()
	c.OpenToken = "api-token"
	c.OpenHAB = adapters.OpenConfig{Endpoint: server.URL, Persistence: true, Items: []adapters.Selection{{Item: "Lamp", Control: true, Feedback: "Status"}, {Item: "Auto", Room: "Flur", Control: true}, {Item: "Meter", Room: "Haus"}}}
	rt, e := OpenRuntime(t.Context(), c, "", io.Discard)
	if e != nil {
		t.Fatal(e)
	}
	defer rt.Close()
	a := rt.App
	q, e := a.ProcessText(t.Context(), "test", "turn on the light in the kitchen")
	if e != nil || q.Status != TurnCompleted || q.ResolvedTarget == nil || q.ResolvedTarget.ID != "oh:Lamp" || posts.Load() != 1 {
		t.Fatal(q, e)
	}
	q, e = a.ProcessText(t.Context(), "test", "turn on the light in the hallway")
	if e != nil || q.Status != TurnOutcomeUnknown || posts.Load() != 2 {
		t.Fatal(q, e)
	}
	q, e = a.ProcessText(t.Context(), "test", "How much electricity did we use yesterday?")
	if e != nil || !strings.Contains(q.Result, "3.000 kWh") {
		t.Fatal(q, e)
	}
}

func TestSceneValidation(t *testing.T) {
	a := demo(t)
	raw := `[{"action":"on","target":"light","room":"Küche"},{"action":"off","target":"Flurlicht","room":"Flur"}]`
	proposal, ok := decodeSuggestion(raw)
	if !ok {
		t.Fatal("valid structured plan rejected")
	}
	for _, bad := range []string{raw + raw, strings.Replace(raw, "on\"", "on\",\"action\":\"off\"", 1), strings.Replace(raw, "\"target\"", "\"url\"", 1), strings.Replace(raw, "off", "toggle", 1)} {
		if _, ok := decodeSuggestion(bad); ok {
			t.Fatal(bad)
		}
	}
	a.scenes = map[string][]Step{"Abend": proposal.Steps}
	turn, e := a.ProcessText(t.Context(), "a", "Aktiviere Szene Abend")
	if e != nil || turn.Status != TurnClarifying {
		t.Fatal(turn, e)
	}
	st, _ := a.Adapter.State(t.Context(), "sim:light_kitchen")
	if st["power"] != false {
		t.Fatal("early execution")
	}
	turn, e = a.Confirm(t.Context(), turn.ID, "")
	if e != nil || turn.Status != TurnCompleted {
		t.Fatal(turn, e)
	}
	st, _ = a.Adapter.State(t.Context(), "sim:light_kitchen")
	if st["power"] != true {
		t.Fatal("missing scene effect")
	}
}

func TestSensitiveAndMirror(t *testing.T) {
	c := DefaultConfig()
	c.Mirrors = map[string]string{"sim:hall": "sim:light_kitchen"}
	c.Sensitive = []string{"sim:hall"}
	rt, e := OpenRuntime(t.Context(), c, "", io.Discard)
	if e != nil {
		t.Fatal(e)
	}
	defer rt.Close()
	a := rt.App
	if _, e = a.Adapter.State(t.Context(), "sim:hall"); e == nil {
		t.Fatal("mirror has a write route")
	}
	ctx := context.WithValue(t.Context(), sessionKey{}, session{Room: "Küche", Control: true})
	turn, e := a.ProcessText(ctx, "one", "turn on the light")
	if e != nil || turn.Status != TurnClarifying {
		t.Fatal(turn, e)
	}
	turn, e = a.Confirm(ctx, turn.ID, "sim:light_kitchen")
	if e != nil || turn.Status != TurnFailed {
		t.Fatal(turn, e)
	}
	st, _ := a.Adapter.State(ctx, "sim:light_kitchen")
	if st["power"] != false {
		t.Fatal(st)
	}
	turn, e = a.ProcessText(t.Context(), "local", "turn on the light in the kitchen")
	if e != nil || turn.Status != TurnClarifying {
		t.Fatal(turn, e)
	}
	turn, e = a.Confirm(t.Context(), turn.ID, "sim:light_kitchen")
	if e != nil || turn.Status != TurnCompleted {
		t.Fatal(turn, e)
	}
}

func TestDiscussionAndCompoundInstructions(t *testing.T) {
	a := demo(t)
	for _, test := range []struct {
		text   string
		intent Intent
	}{
		{"Why is the moon not always visible?", IntentConversation},
		{"Do not turn on the light", IntentCancel},
		{"Schalte die Lampe in der Küche nicht ein", IntentCancel},
		{"Bitte aktiviere die Lampe in der Küche und deaktiviere das Flurlicht im Flur.", IntentDeviceAction},
	} {
		turn, e := a.ProcessText(t.Context(), "test", test.text)
		if e != nil || turn.Proposal.Intent != test.intent {
			t.Fatalf("%s: %v %v", test.text, turn, e)
		}
		if test.intent == IntentDeviceAction && (turn.Status != TurnClarifying || len(turn.Candidates) != 2 || len(turn.Proposal.Steps) != 2) {
			t.Fatal(turn)
		}
	}
	state, e := a.Adapter.State(t.Context(), "sim:light_kitchen")
	if e != nil || state["power"] != false {
		t.Fatal(state)
	}
}
