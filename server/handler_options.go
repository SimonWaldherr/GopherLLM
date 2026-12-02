package server

import (
	"context"
	"io"
	"sync"
	"time"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/agentos"
	"github.com/SimonWaldherr/GopherLLM/rag"
)

// HandlerOptions configures the mountable HTTP API handler.
type HandlerOptions struct {
	// ClipstralModel enables POST /v1/multimodal/embeddings. The caller owns
	// the model and closes it after the server stops accepting requests.
	ClipstralModel *gopherllm.ClipstralModel
	// DecisionModel enables native POST /v1/systemone classification. The caller
	// owns the model and must close it after the handler/server stops.
	DecisionModel *gopherllm.LayaModel
	// DecisionModelID is the optional public identifier accepted in requests.
	DecisionModelID string
	// RequestTimeout bounds inference requests; default two minutes (images: ten minutes).
	RequestTimeout time.Duration
	// ObserveRequest is called once per HTTP request, including admission errors.
	// It must be concurrency-safe and return promptly. It receives no payloads.
	ObserveRequest func(RequestObservation)
	// Features selects the optional capabilities this server exposes. The zero
	// value enables none of them, which is the safe default for a machine a
	// beginner just started: see Features. AllFeatures() restores the full
	// surface in one line.
	Features Features
	// NetworkExposed marks a listener reachable beyond loopback. Local
	// deployment then refuses the privileged routes — model load and download,
	// autotune, remote, agentos — instead of trusting every caller that can
	// reach the port. Serve sets it from the listen address; hosts that create
	// their own listener set it themselves.
	NetworkExposed bool
	// DeploymentMode selects the ownership boundary for inference and shared
	// server settings. The zero value is DeploymentLocal for backward
	// compatibility. See DeploymentMode for the semantics of local, managed,
	// and browser deployments.
	DeploymentMode DeploymentMode
	// AdminToken protects server-wide management routes in managed mode. It is
	// never returned by an endpoint or inserted into the Web UI. API clients may
	// send it through X-GopherLLM-Admin-Token or Authorization: Bearer.
	AdminToken string
	// Defaults are the generation settings requests inherit unless they
	// override individual fields.
	Defaults gopherllm.GenerationOptions
	// MaxConcurrentRequests bounds in-flight requests (default 8), applied as
	// a SEPARATE pool per route category (chat/completions, audio, model
	// management, autotune, agentOS, RAG) so a burst in one category cannot
	// starve admission for another. Requests beyond a category's bound fail
	// with HTTP 429; no unbounded HTTP queue.
	MaxConcurrentRequests int
	// ChatUI serves the embedded browser chat at /chat (plus its assets).
	ChatUI bool
	// ChatHistoryPath enables the opt-in server-side browser workspace. The
	// history is compressed and atomically replaced at this path; an empty path
	// keeps browser-local IndexedDB/localStorage as the default.
	ChatHistoryPath string
	// ModelDir enables GET /models discovery and POST /models/load hot-swap.
	// A load request is resolved against this directory's discovered,
	// supported GGUF files; arbitrary filesystem paths are never loaded.
	ModelDir string
	// ModelPath is the initially loaded model's path (reported by /models).
	ModelPath string
	// ImageModelDir enables native Qwen/FLUX image generation from this local
	// model directory. Requests cannot select paths or download weights.
	ImageModelDir string
	// WasmDir, if it contains both gopherllm.wasm and wasm_exec.js (see
	// `make wasm-build`), enables the chat UI's "run locally in this
	// browser tab" mode: those two files are served at /wasm/gopherllm.wasm
	// and /wasm/wasm_exec.js, and chatTemplateData.HasLocalRuntime is set so
	// the page can offer the toggle. Either file missing (or WasmDir unset)
	// means that mode simply isn't offered — the rest of the server is
	// unaffected either way.
	WasmDir string
	// ModelLoadOptions are retained for catalog hot-swaps, so a server started
	// in out-of-core mode does not accidentally load the next model eagerly.
	ModelLoadOptions gopherllm.LoadOptions
	// ModelLoaded is called after a local model has been successfully loaded or
	// hot-swapped. It is useful for hosts that persist the active selection.
	// Callback failures are the host's responsibility and never undo a load.
	ModelLoaded func(path string)
	// SkillsDir, if set, is scanned once at handler construction for SKILL.md
	// files (see skills.go). Every chat/generate endpoint offers a load_skill
	// tool and resolves it server-side via gopherllm.RunAgenticChat.
	SkillsDir string
	// AppliedAutoTune, if set, is a tuning already applied to initialRunner
	// before the handler was built (e.g. by the CLI's --auto flag). GET
	// /autotune reports it as active from the very first request, rather than
	// only after someone hits POST /autotune/run through the web UI.
	AppliedAutoTune *gopherllm.AutoTuneResult
	// BaselineRuntimeTuning is the process-wide configuration to restore after
	// a hot-swap to an uncalibrated model. When absent, NewHandler captures the
	// settings visible at construction time.
	BaselineRuntimeTuning *gopherllm.RuntimeTuning
	// LogWriter receives handler diagnostics (skill load notes). Defaults to
	// io.Discard.
	LogWriter io.Writer
	// AgentOS enables the agentic OS-command feature (a model proposes a local
	// shell command, this Runner's Policy decides whether it needs a human
	// click before it runs) when non-nil. Nil, the default, registers no
	// /agentos endpoints at all — the feature does not exist on this server
	// unless an operator deliberately configured a policy for it. See the
	// agentos package for the safety model.
	AgentOS *agentos.Runner
	// OSMSearchURL optionally replaces the public Nominatim endpoint with an
	// operator-managed compatible endpoint. The source remains disabled until
	// a request explicitly sets gopherllm_openstreetmap to true.
	OSMSearchURL string
	// RAGDocsDir, if set, is indexed once at handler construction into the
	// server-side knowledge base a search_documents tool searches (see
	// Features.RAG and registerRAGRoutes). Uses the same default plain-text
	// ingestion as rag.Index.AddFS and agent.Agent's WithDocuments. Ignored
	// unless Features.RAG is also set — a directory named without the feature
	// enabled would otherwise index documents nothing can ever search or
	// list. POST /rag/reload re-runs this scan on a running server, so files
	// added or edited under this directory need not restart the process.
	RAGDocsDir string
	// RAGEmbedModelPath, if set, is loaded once at handler construction as a
	// dedicated embedding model for the RAG knowledge base, giving it real
	// vector (not just BM25 keyword) search — see rag.Options.Embedder. This
	// is independent of /models/embed/load, which loads the model backing
	// the browser's own client-side RAG mode: the knowledge base's Embedder
	// is fixed for the process lifetime (rag.Index does not support swapping
	// it), so it is configured the same way RAGDocsDir and SkillsDir are,
	// not through a runtime HTTP route. Ignored unless Features.RAG is set.
	RAGEmbedModelPath string
	// RAGEmbedder optionally supplies a dedicated encoder, such as a Core ML
	// embedder. It takes precedence over RAGEmbedModelPath. The caller retains
	// ownership and must close it only after the handler stops using it.
	// RAGEmbedderID is required; without it, vector search is disabled and the
	// configuration error is logged. Ignored unless Features.RAG is set.
	RAGEmbedder rag.Embedder
	// RAGEmbedderID identifies the model, tokenizer and embedding conventions
	// of RAGEmbedder. Change it whenever the vector space changes; snapshots
	// from a different identity are refused rather than mixed.
	RAGEmbedderID string
	// RAGChunker bounds document windows before embedding. The zero value
	// uses rag's defaults. For a fixed S-token encoder, set Tokenizer to its
	// matching base GGUF tokenizer and MaxRunes to S minus the boundary-token
	// count (typically S-2), with a small OverlapRunes. TitlePrefix requires
	// additional token reserve; leave it false without that reserve. Inputs
	// exceeding the encoder limit are rejected, never silently truncated.
	RAGChunker rag.Chunker
	// RAGSnapshotPath, if set, persists the RAG knowledge base to this file
	// (encoding/gob, written by rag.Index.Save) after every add or remove,
	// and restores it from that file at handler construction. Without this,
	// a document added through POST /rag/documents, /rag/upload, or
	// /rag/fetch exists only for the life of the process; RAGDocsDir content
	// is unaffected either way, since it is always re-read from disk.
	// Ignored unless Features.RAG is set.
	RAGSnapshotPath string
}

// ServeOptions is HandlerOptions plus the listen address, for the Serve
// convenience wrapper (used by the CLI). ChatHistoryLock remains for source
// compatibility with older hosts; the handler serializes its own file access.
type ServeOptions struct {
	// ClipstralModel is borrowed for multimodal embeddings until Serve returns.
	ClipstralModel  *gopherllm.ClipstralModel
	DecisionModel   *gopherllm.LayaModel
	DecisionModelID string
	// ObserveRequest forwards transport observations to the embedding host.
	ObserveRequest func(RequestObservation)
	RequestTimeout time.Duration
	// Context controls the lifetime of the listener. Cancelling it gracefully
	// stops accepting requests and releases the active runner.
	Context context.Context
	// Features selects the optional capabilities; see HandlerOptions.Features.
	Features                 Features
	Addr                     string
	DeploymentMode           DeploymentMode
	AdminToken               string
	Defaults                 gopherllm.GenerationOptions
	MaxConcurrentConnections int
	ChatUI                   bool
	ChatHistoryPath          string
	ChatHistoryLock          *sync.Mutex
	ModelDir                 string
	ImageModelDir            string
	ModelPath                string
	// WasmDir is forwarded to HandlerOptions.WasmDir.
	WasmDir          string
	ModelLoadOptions gopherllm.LoadOptions
	ModelLoaded      func(path string)
	SkillsDir        string
	// AppliedAutoTune carries forward a tuning already applied before Serve
	// was called (e.g. by --auto), so GET /autotune reports it from the start.
	AppliedAutoTune *gopherllm.AutoTuneResult
	// BaselineRuntimeTuning forwards the pre-auto runtime settings captured by
	// a host such as the CLI, so a later model hot-swap can restore them.
	BaselineRuntimeTuning *gopherllm.RuntimeTuning
	// LogWriter receives startup and handler diagnostics; Serve defaults it
	// to os.Stderr (CLI behavior), unlike NewHandler's io.Discard.
	LogWriter io.Writer
	// AgentOS enables the agentic OS-command feature; see HandlerOptions.AgentOS.
	AgentOS *agentos.Runner
	// OSMSearchURL is forwarded to HandlerOptions.OSMSearchURL.
	OSMSearchURL string
	// RAGDocsDir is forwarded to HandlerOptions.RAGDocsDir.
	RAGDocsDir string
	// RAGEmbedModelPath is forwarded to HandlerOptions.RAGEmbedModelPath.
	RAGEmbedModelPath string
	// RAGEmbedder and RAGEmbedderID forward the caller-owned encoder identity.
	RAGEmbedder   rag.Embedder
	RAGEmbedderID string
	// RAGChunker is forwarded to HandlerOptions.RAGChunker.
	RAGChunker rag.Chunker
	// RAGSnapshotPath is forwarded to HandlerOptions.RAGSnapshotPath.
	RAGSnapshotPath string
}
