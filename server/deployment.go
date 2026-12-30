package server

import (
	"crypto/sha256"
	"crypto/subtle"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"path/filepath"
	"strings"
)

// DeploymentMode describes where GopherLLM runs and who may change shared
// server state. It deliberately does not model end-user authentication: a
// managed deployment can put its normal users behind an identity-aware reverse
// proxy while this package keeps its own small, explicit admin boundary.
type DeploymentMode string

const (
	// DeploymentLocal is the single-user profile. A loopback listener is the
	// default; binding it to the network is allowed but locks the privileged
	// routes off, since local mode has no token to check. See
	// NetworkExposureWarning and HandlerOptions.NetworkExposed.
	DeploymentLocal DeploymentMode = "local"
	// DeploymentManaged is for a server shared by users. Generation remains
	// publicly available to the surrounding deployment, but shared settings and
	// host-side actions require the configured administrator token.
	DeploymentManaged DeploymentMode = "managed"
	// DeploymentBrowser serves the chat application and its WASM runtime, but
	// deliberately never runs a model in the server process. Each browser tab
	// loads its own GGUF and uses WebGPU when available.
	DeploymentBrowser DeploymentMode = "browser"
)

const (
	// AdminTokenHeader is the preferred header for API clients and the Web UI.
	// Authorization: Bearer <token> is accepted as well for standard tooling.
	AdminTokenHeader = "X-GopherLLM-Admin-Token"
)

// ParseDeploymentMode parses a stable deployment-mode value. The empty value
// intentionally preserves the original, local-only behavior for existing
// HandlerOptions users.
func ParseDeploymentMode(value string) (DeploymentMode, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", string(DeploymentLocal):
		return DeploymentLocal, nil
	case string(DeploymentManaged), "server":
		return DeploymentManaged, nil
	case string(DeploymentBrowser), "wasm", "wasm-webgpu":
		return DeploymentBrowser, nil
	default:
		return "", fmt.Errorf("deployment mode must be local, managed, or browser")
	}
}

func (m DeploymentMode) browserOnly() bool { return m == DeploymentBrowser }

func (m DeploymentMode) adminRequired() bool { return m == DeploymentManaged }

// validateDeploymentOptions catches configurations for which there is no safe
// or useful server behavior. NewHandler cannot return an error for historical
// API reasons, so Serve calls this before opening a listener; NewHandler still
// fails closed for privileged routes if it is called directly with bad input.
func validateDeploymentOptions(mode DeploymentMode, adminToken, wasmDir string, chatUI bool) error {
	if mode == DeploymentManaged && strings.TrimSpace(adminToken) == "" {
		return errors.New("managed deployment requires an admin token (use --admin-token-file or GOPHERLLM_ADMIN_TOKEN)")
	}
	if mode == DeploymentBrowser {
		if !chatUI {
			return errors.New("browser deployment requires the chat UI")
		}
		if !wasmRuntimeAvailable(wasmDir) {
			return errors.New("browser deployment requires a WasmDir containing gopherllm.wasm and wasm_exec.js")
		}
	}
	return nil
}

// NetworkExposureWarning returns the operator-facing warning for a listener
// that is reachable beyond loopback, or "" for a loopback-only one.
//
// Binding to the network is allowed — sharing a model with a phone or a second
// machine is a real and reasonable thing to want — but it is never the quiet
// default. The warning says what actually changes, because "listening on
// 0.0.0.0" does not tell a first-time user that the whole subnet can now spend
// their CPU. Local deployment additionally locks the privileged routes off
// when it is exposed this way; see deploymentAccess.adminAuthorized.
func NetworkExposureWarning(mode DeploymentMode, addr, adminToken string) string {
	if isLoopbackListenAddress(addr) {
		return ""
	}
	var b strings.Builder
	fmt.Fprintf(&b, "WARNING: listening on %s, which is reachable from your network, not just this machine.\n", strings.TrimSpace(addr))
	b.WriteString("         Anyone who can reach this port can send prompts and use your CPU.\n")
	switch {
	case mode == DeploymentManaged && strings.TrimSpace(adminToken) != "":
		b.WriteString("         Managed deployment is active, so server settings stay behind the admin token.\n")
	default:
		b.WriteString("         Model loading, downloads, autotune, remote forwarding and OS commands are\n")
		b.WriteString("         disabled while exposed this way. Use --deployment managed with an admin\n")
		b.WriteString("         token to keep them available, or bind 127.0.0.1 to stay local-only.\n")
	}
	return b.String()
}

func wasmRuntimeAvailable(dir string) bool {
	return strings.TrimSpace(dir) != "" && fileReadable(filepath.Join(dir, "gopherllm.wasm")) && fileReadable(filepath.Join(dir, "wasm_exec.js"))
}

// deploymentAccess owns request-time authorization. The token is never put in
// a template, status document, error, or log line.
type deploymentAccess struct {
	mode       DeploymentMode
	adminToken string
	// lockPrivileged denies the admin-only routes outright rather than
	// checking a token. It is set for a local deployment on a listener that
	// reaches the network: local mode has no token to check, and "anyone on
	// the subnet is an administrator" is not a boundary worth having.
	lockPrivileged bool
	// networkExposed is the raw fact, reported by GET /deployment so the Web
	// UI can say so; lockPrivileged is what it implies for local mode.
	networkExposed bool
}

func newDeploymentAccess(raw DeploymentMode, adminToken string, networkExposed bool) deploymentAccess {
	mode, err := ParseDeploymentMode(string(raw))
	if err != nil {
		// Invalid direct-library input must not quietly become a permissive
		// profile. Managed without a token leaves all privileged routes denied.
		mode = DeploymentManaged
		adminToken = ""
	}
	return deploymentAccess{
		mode:           mode,
		adminToken:     strings.TrimSpace(adminToken),
		lockPrivileged: networkExposed && mode == DeploymentLocal,
		networkExposed: networkExposed,
	}
}

func (a deploymentAccess) adminAuthorized(req *http.Request) bool {
	if a.mode != DeploymentManaged {
		return !a.lockPrivileged
	}
	if a.adminToken == "" || req == nil {
		return false
	}
	provided := strings.TrimSpace(req.Header.Get(AdminTokenHeader))
	if provided == "" {
		authorization := strings.TrimSpace(req.Header.Get("Authorization"))
		if len(authorization) >= len("Bearer ") && strings.EqualFold(authorization[:len("Bearer ")], "Bearer ") {
			provided = strings.TrimSpace(authorization[len("Bearer "):])
		}
	}
	// Hash both values first so the comparison runs over a fixed-size input;
	// a malformed token therefore does not disclose the configured token's
	// length before the constant-time equality check.
	expected := sha256.Sum256([]byte(a.adminToken))
	candidate := sha256.Sum256([]byte(provided))
	return subtle.ConstantTimeCompare(candidate[:], expected[:]) == 1
}

func (a deploymentAccess) status(req *http.Request) map[string]any {
	return map[string]any{
		"mode":              string(a.mode),
		"browser_inference": a.mode.browserOnly(),
		"server_inference":  !a.mode.browserOnly(),
		"admin_required":    a.mode.adminRequired(),
		"admin":             a.adminAuthorized(req),
		"network_exposed":   a.networkExposed,
	}
}

// crossSiteRequest reports whether a browser has told us that this
// state-changing request originated on some other site.
//
// A loopback bind is not an authorization boundary. Any page the user happens
// to visit can issue requests to 127.0.0.1, and a JSON body sent as
// Content-Type: text/plain is a CORS *simple* request: no preflight is made,
// so nothing on the server side is consulted before the request arrives. The
// attacker cannot read the opaque response, but several endpoints here are
// damaging write-only: POST /remote points every subsequent completion at a
// base URL of the caller's choosing, which is enough to capture the whole
// conversation and to choose the assistant's replies.
//
// Only requests that positively identify themselves as cross-site are
// rejected. Browsers attach Sec-Fetch-Site to everything and older ones at
// least attach Origin to cross-origin writes, while ordinary API clients —
// curl, the OpenAI SDKs, an agent framework — attach neither and are therefore
// untouched. That asymmetry is the whole reason this is safe to apply
// unconditionally: it costs a non-browser caller nothing.
//
// Safe methods are exempt. They are not free of consequence here (a cross-site
// GET can still make this process talk to the Hugging Face API), but that is a
// budgeting problem rather than a forgery one, and refusing cross-site GETs
// would break ordinary linking without closing anything.
func crossSiteRequest(req *http.Request) bool {
	if req == nil {
		return false
	}
	switch req.Method {
	case http.MethodGet, http.MethodHead, http.MethodOptions:
		return false
	}
	// Fetch metadata is authoritative where the browser sends it. "none" means
	// the user typed the URL or used a bookmark; "same-origin" is our own page.
	// "same-site" is deliberately refused along with "cross-site": it means a
	// different origin that merely shares a registrable domain, which is not a
	// relationship this server has with anything it trusts.
	switch strings.ToLower(strings.TrimSpace(req.Header.Get("Sec-Fetch-Site"))) {
	case "same-origin", "none":
		return false
	case "cross-site", "same-site":
		return true
	}
	origin := strings.TrimSpace(req.Header.Get("Origin"))
	if origin == "" {
		// No fetch metadata and no Origin: not a browser-initiated write.
		return false
	}
	parsed, err := url.Parse(origin)
	if err != nil || parsed.Host == "" {
		return true
	}
	return !strings.EqualFold(parsed.Host, req.Host)
}

func (a deploymentAccess) wrap(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if a.mode.browserOnly() && browserDisabledPath(req.URL.Path) {
			http.Error(w, "server inference and model controls are disabled in browser deployment", http.StatusNotFound)
			return
		}
		if crossSiteRequest(req) {
			w.Header().Set("Cache-Control", "no-store")
			http.Error(w, "cross-site requests are not accepted for this method", http.StatusForbidden)
			return
		}
		// Not gated on adminRequired(): a local deployment exposed to the
		// network has no token to present, and adminAuthorized reports the
		// denial for it too.
		if adminOnlyRequest(req) && !a.adminAuthorized(req) {
			w.Header().Set("Cache-Control", "no-store")
			if a.lockPrivileged {
				http.Error(w, "server settings are disabled while this local server is exposed to the network", http.StatusForbidden)
				return
			}
			http.Error(w, "administrator authorization is required for this server setting", http.StatusForbidden)
			return
		}
		next.ServeHTTP(w, req)
	})
}

// adminOnlyRequest covers changes to process-wide model/runtime state and
// every route that is exclusively used to make those changes. Per-request
// generation settings intentionally remain user-controlled in managed mode.
func adminOnlyRequest(req *http.Request) bool {
	if req == nil {
		return false
	}
	switch req.URL.Path {
	case "/models/load", "/models/embed/load", "/models/download", "/models/download/variants", "/models/search", "/autotune", "/autotune/run":
		return true
	case "/remote", "/rag/documents", "/rag/upload", "/rag/fetch", "/rag/reload":
		return req.Method != http.MethodGet
	default:
		return strings.HasPrefix(req.URL.Path, "/agentos/")
	}
}

// browserDisabledPath is intentionally broader than the generation endpoints:
// browser profile users must not accidentally trigger a server model load or
// discover an abandoned server catalog. Static UI/WASM assets and local-only
// workspace helpers remain available.
func browserDisabledPath(path string) bool {
	if strings.HasPrefix(path, "/v1/images/") || strings.HasPrefix(path, "/v1/audio/") || strings.HasPrefix(path, "/v1/vision/") || strings.HasPrefix(path, "/v1/multimodal/") {
		return true
	}
	if strings.HasPrefix(path, "/models") || strings.HasPrefix(path, "/autotune") || strings.HasPrefix(path, "/remote") || strings.HasPrefix(path, "/agentos") || strings.HasPrefix(path, "/rag") {
		return true
	}
	switch path {
	case "/classify", "/v1/systemone/csv", "/v1/systemone", "/v1/audio/transcriptions", "/generate", "/v1/chat/completions", "/v1/completions", "/v1/tokenize", "/v1/embeddings", "/v1/skills", "/api/generate", "/api/chat", "/api/embeddings", "/api/embed", "/api/tags", "/api/ps", "/api/show":
		return true
	default:
		return false
	}
}

func isLoopbackListenAddress(addr string) bool {
	host, _, err := net.SplitHostPort(strings.TrimSpace(addr))
	if err != nil {
		return false
	}
	host = strings.Trim(strings.TrimSpace(host), "[]")
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}
