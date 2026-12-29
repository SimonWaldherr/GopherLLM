package hestia

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/SimonWaldherr/GopherLLM/cmd/hestia/internal/hestia/adapters"
	"github.com/SimonWaldherr/GopherLLM/speech"
)

type AdminRequest struct {
	Action, Endpoint, Token, ID string
	Name, Room, Language        string
	Control                     bool
}
type HostStatus struct {
	Code    string
	Peers   map[string]session
	Devices []Device
	Items   []adapters.Item
	Active  bool
	Speech  string
}
type grant struct {
	session
	id      string
	cancel  context.CancelFunc
	busy    bool
	pcm     []byte
	capture string
	until   time.Time
}
type Hub struct {
	app       *App
	server    *http.Server
	mu        sync.Mutex
	peers     map[string]*grant
	pending   session
	code, pin string
	expires   time.Time
	slots     chan struct{}
	decode    chan struct{}
	lastWake  time.Time
	lastID    string
	closed    bool
	wg        sync.WaitGroup
}

func digest(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }
func secret() string         { b := make([]byte, 32); rand.Read(b); return hex.EncodeToString(b) }
func identity(dir string) (tls.Certificate, error) {
	if e := os.MkdirAll(dir, 0700); e != nil {
		return tls.Certificate{}, e
	}
	path := filepath.Join(dir, "host.p256")
	data, e := os.ReadFile(path)
	if os.IsNotExist(e) {
		k, e := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
		if e != nil {
			return tls.Certificate{}, e
		}
		data, e = x509.MarshalECPrivateKey(k)
		if e != nil {
			return tls.Certificate{}, e
		}
		if e = os.WriteFile(path, data, 0600); e != nil {
			return tls.Certificate{}, e
		}
	} else if e != nil {
		return tls.Certificate{}, e
	}
	key, e := x509.ParseECPrivateKey(data)
	if e != nil {
		return tls.Certificate{}, e
	}
	// Pin the persistent public key through a stable self-signed certificate.
	certPath := path + ".der"
	der, e := os.ReadFile(certPath)
	if os.IsNotExist(e) {
		now := time.Now()
		template := &x509.Certificate{SerialNumber: big.NewInt(1), NotBefore: now.Add(-time.Hour), NotAfter: now.AddDate(5, 0, 0), DNSNames: []string{"hestia.local"}, KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}}
		der, e = x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
		if e == nil {
			e = os.WriteFile(certPath, der, 0600)
		}
	}
	return tls.Certificate{Certificate: [][]byte{der}, PrivateKey: key}, e
}
func (a *App) Admin(ctx context.Context, r AdminRequest) (HostStatus, error) {
	var status HostStatus
	status.Speech = a.Speech.Backend()
	switch r.Action {
	case "discover":
		items, e := adapters.Discover(ctx, r.Endpoint, r.Token)
		status.Items = items
		return status, e
	case "devices":
		// Explicit host refresh is also used to check an uncertain outcome.
		ctx, cancel := context.WithTimeout(ctx, 8*time.Second)
		defer cancel()
		status.Devices = a.dashboard(ctx, false)
		return status, nil
	}
	a.adminMu.Lock()
	defer a.adminMu.Unlock()
	if r.Action == "stop" {
		if a.hub != nil {
			a.hub.close()
			a.hub = nil
		}
		return status, nil
	}
	if r.Action == "start" && a.hub == nil {
		h, e := startHub(a, ":8788")
		if e != nil {
			return status, e
		}
		a.hub = h
	}
	h := a.hub
	if h == nil {
		return status, errors.New("satellites disabled")
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	switch r.Action {
	case "invite":
		if strings.TrimSpace(r.Name) == "" || strings.TrimSpace(r.Room) == "" || len(h.peers) >= 32 {
			return status, errors.New("provide a name and room (32 peers maximum)")
		}
		h.pending = session{Name: r.Name, Room: r.Room, Control: r.Control, Language: r.Language}
		h.code = secret()
		h.expires = time.Now().Add(2 * time.Minute)
	case "revoke":
		if p := h.peers[r.ID]; p != nil {
			if p.cancel != nil {
				p.cancel()
			}
			p.pcm = nil
			delete(h.peers, r.ID)
			if e := h.persist(); e != nil {
				return status, e
			}
		}
	}
	if time.Now().Before(h.expires) && h.code != "" {
		status.Code = h.pin + "." + h.code
	}
	status.Active = true
	status.Peers = h.snapshot()
	return status, nil
}
func (h *Hub) snapshot() map[string]session {
	out := map[string]session{}
	for k, p := range h.peers {
		out[k] = p.session
	}
	return out
}
func (h *Hub) persist() error {
	path := filepath.Join(h.app.directory, "satellites.json")
	b, e := json.Marshal(h.snapshot())
	if e != nil {
		return e
	}
	if e = os.WriteFile(path+".tmp", b, 0600); e != nil {
		return e
	}
	return os.Rename(path+".tmp", path)
}
func startHub(a *App, addr string) (*Hub, error) {
	cert, e := identity(a.directory)
	if e != nil {
		return nil, e
	}
	h := &Hub{app: a, pin: digest(cert.Certificate[0]), peers: map[string]*grant{}, slots: make(chan struct{}, 8), decode: make(chan struct{}, 1)}
	b, e := os.ReadFile(filepath.Join(a.directory, "satellites.json"))
	if e == nil {
		var saved map[string]session
		if e = json.Unmarshal(b, &saved); e != nil {
			return nil, e
		}
		for k, s := range saved {
			h.peers[k] = &grant{session: s, id: newID("sat")}
		}
	} else if !os.IsNotExist(e) {
		return nil, e
	}
	l, e := net.Listen("tcp", addr)
	if e != nil {
		return nil, e
	}
	h.server = &http.Server{Addr: l.Addr().String(), Handler: h, ReadHeaderTimeout: 4 * time.Second, ReadTimeout: 12 * time.Second, WriteTimeout: 65 * time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 8192, TLSConfig: &tls.Config{MinVersion: tls.VersionTLS13, Certificates: []tls.Certificate{cert}}}
	go h.server.ServeTLS(l, "", "")
	return h, nil
}
func (h *Hub) close() {
	h.mu.Lock()
	h.closed = true
	for _, p := range h.peers {
		if p.cancel != nil {
			p.cancel()
		}
		p.pcm = nil
	}
	h.mu.Unlock()
	h.server.Close()
	h.wg.Wait()
}
func (h *Hub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	origin := r.Header.Get("Origin")
	if r.Method != "POST" || r.TLS == nil || (origin != "" && !strings.EqualFold(origin, "https://"+r.Host)) {
		w.WriteHeader(403)
		return
	}
	select {
	case h.slots <- struct{}{}:
		defer func() { <-h.slots }()
	default:
		w.WriteHeader(429)
		return
	}
	token, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if !ok || len(token) != 64 {
		w.WriteHeader(401)
		return
	}
	h.mu.Lock()
	if h.closed {
		h.mu.Unlock()
		w.WriteHeader(503)
		return
	}
	h.wg.Add(1)
	defer h.wg.Done()
	if r.URL.Path == "/v1/pair" {
		defer h.mu.Unlock()
		if token != h.code || time.Now().After(h.expires) {
			w.WriteHeader(403)
			return
		}
		h.code = ""
		key := secret()
		id := digest([]byte(key))
		h.peers[id] = &grant{session: h.pending, id: newID("sat")}
		if h.persist() != nil {
			delete(h.peers, id)
			w.WriteHeader(500)
			return
		}
		writeJSON(w, 200, map[string]string{"Token": key})
		return
	}
	p := h.peers[digest([]byte(token))]
	if p == nil {
		h.mu.Unlock()
		w.WriteHeader(401)
		return
	}
	if r.URL.Path == "/v1/cancel" {
		if p.cancel != nil {
			p.cancel()
		}
		p.pcm = nil
		p.capture = ""
		h.mu.Unlock()
		writeJSON(w, 200, true)
		return
	}
	if r.URL.Path == "/v1/status" {
		h.mu.Unlock()
		ctx, cancel := context.WithTimeout(r.Context(), 4*time.Second)
		defer cancel()
		writeJSON(w, 200, struct {
			Profile session
			Speech  string
			Devices []Device
		}{p.session, h.app.Speech.Backend(), h.app.Dashboard(ctx)})
		return
	}
	if p.busy {
		h.mu.Unlock()
		w.WriteHeader(409)
		return
	}
	ctx, cancel := context.WithTimeout(context.WithValue(r.Context(), sessionKey{}, p.session), 55*time.Second)
	p.busy = true
	p.cancel = cancel
	h.mu.Unlock()
	defer func() { cancel(); h.mu.Lock(); p.busy = false; p.cancel = nil; h.mu.Unlock() }()
	a := h.app
	var req struct{ Text, Turn, Device, Wake string }
	var t *Turn
	var e error
	switch r.URL.Path {
	case "/v1/begin":
		h.mu.Lock()
		if r.Header.Get("X-Hands-Free") == "1" {
			if time.Since(h.lastWake) < 2*time.Second && h.lastID != p.id {
				h.mu.Unlock()
				w.WriteHeader(409)
				return
			}
			h.lastWake = time.Now()
			h.lastID = p.id
		}
		id := newID("clip")
		p.capture = id
		p.pcm = nil
		p.until = time.Now().Add(35 * time.Second)
		h.mu.Unlock()
		time.AfterFunc(35*time.Second, func() {
			h.mu.Lock()
			defer h.mu.Unlock()
			if p.capture == id {
				p.pcm = nil
				p.capture = ""
			}
		})
		writeJSON(w, 200, id)
		return
	case "/v1/chunk", "/v1/finish":
		b, err := io.ReadAll(http.MaxBytesReader(w, r.Body, MaxVoicePCMBytes))
		h.mu.Lock()
		if err != nil || p.capture == "" || p.capture != r.Header.Get("X-Clip") || time.Now().After(p.until) || checkVoicePCM(len(b), len(p.pcm)) != nil || r.Header.Get("Content-Type") != "audio/pcm;rate=16000;channels=1;format=s16le" {
			h.mu.Unlock()
			w.WriteHeader(400)
			return
		}
		p.pcm = append(p.pcm, b...)
		if r.URL.Path == "/v1/chunk" {
			pcm := p.pcm
			h.mu.Unlock()
			// Partial ASR is opt-in. Never queue preview work ahead of a final
			// decode, journal partial text, or pass it to the planner.
			if r.Header.Get("X-Preview") == "1" {
				partial := ""
				if len(pcm) >= voicePCMBytesPerSecond && len(pcm) <= voicePCMBytesPerSecond*8 {
					select {
					case h.decode <- struct{}{}:
						preview, stop := context.WithTimeout(ctx, 2*time.Second)
						partial, _ = a.Speech.TranscribePCM16(preview, pcm)
						stop()
						<-h.decode
					default:
					}
				}
				writeJSON(w, 200, partial)
				return
			}
			writeJSON(w, 200, true)
			return
		}
		pcm := p.pcm
		p.pcm = nil
		p.capture = ""
		h.mu.Unlock()
		start := time.Now()
		select {
		case h.decode <- struct{}{}:
		case <-ctx.Done():
			w.WriteHeader(408)
			return
		}
		transcript, err := a.Speech.TranscribePCM16(ctx, pcm)
		<-h.decode
		if err != nil {
			w.WriteHeader(503)
			return
		}
		ms := time.Since(start).Milliseconds()
		if wake := r.Header.Get("X-Wake"); wake != "" {
			phrase, err := speech.ParseWakePhrase(wake)
			rest, match := phrase.Match(transcript)
			if err != nil || !match || rest == "" {
				writeJSON(w, 200, &Turn{Status: TurnCancelled})
				return
			}
			transcript = rest
		}
		if transcript == "" {
			w.WriteHeader(422)
			return
		}
		t, e = a.ProcessText(ctx, p.id, transcript)
		if e == nil {
			copy := *t
			copy.Timing = map[string]int64{"speech_ms": ms}
			for k, v := range t.Timing {
				copy.Timing[k] = v
			}
			copy.Timing["total_ms"] += ms
			t = &copy
		}
	case "/v1/text", "/v1/confirm":
		if !decodeJSON(w, r, &req) {
			return
		}
		if r.URL.Path == "/v1/text" {
			if len(req.Text) > 4096 || strings.TrimSpace(req.Text) == "" {
				w.WriteHeader(400)
				return
			}
			t, e = a.ProcessText(ctx, p.id, req.Text)
		} else {
			old, ok := a.Turn(req.Turn)
			if !ok || old.ConversationID != p.id || time.Since(old.created) > 90*time.Second {
				w.WriteHeader(403)
				return
			}
			t, e = a.Confirm(ctx, req.Turn, req.Device)
		}
	default:
		w.WriteHeader(404)
		return
	}
	if e != nil {
		w.WriteHeader(409)
		return
	}
	writeJSON(w, 200, t)
}
