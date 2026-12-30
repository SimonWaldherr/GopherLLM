# GopherLLM demo application

This directory contains GopherLLM's optional demo application: the `server`
Go package, its OpenAI-/Ollama-compatible HTTP API, and the embedded browser
chat. It is built on the in-process `gopherllm` inference package; the core
package and command-line inference workflow are documented in the
[repository root](../README.md).

## Contents

- [Start locally](#start-locally)
- [Embed the handler](#embed-the-handler)
- [Optional features](#optional-features)
- [Configuration and deployment profiles](#configuration-and-deployment-profiles)
- [Remote OpenAI-compatible APIs](#remote-openai-compatible-apis)
- [Browser workspace](#browser-workspace)
- [Voxtral audio transcription](#voxtral-audio-transcription)
- [Context and prefix cache](#context-and-prefix-cache)
- [HTTP API](#http-api)
  - [GGUF analysis](#gguf-analysis)
  - [Local output choices and token inspection](#local-output-choices-and-token-inspection)
- [Tools, skills, and research](#tools-skills-and-research)
  - [Knowledge base search (RAG)](#knowledge-base-search-rag)
- [Autotuning from the UI](#autotuning-from-the-ui)
- [Server Make targets](#server-make-targets)
- [Privacy](#privacy)

## Start locally

Build the CLI, load a local GGUF, and serve the embedded chat UI:

```sh
make build
bin/gopherllm --model-dir "$HOME/.cache/lm-studio/models" \
  --model "model-name-or-file-fragment" \
  --serve \
  --chat
```

Open <http://127.0.0.1:8080/chat>. The application is optional: importing the
root Go package or using the CLI for local generation does not start it.

`--serve` without an address binds `127.0.0.1:8080`. What you get is a chat and
completions server plus the model catalog for `--model-dir`; everything that
reaches the internet or the host is off until you name it with `--enable`. See
[Optional features](#optional-features).

The chat UI opens in **Simple** mode, which shows the settings most people
actually change. The **Advanced** toggle in the settings header reveals the
rest; the choice is remembered per browser and changes nothing on the server.
Settings search covers all available sections and selects a matching tab.
In Simple mode, a separate button reveals matches in Advanced settings.
Clear the search (or press Escape) to return to the previous section; use the
arrow keys, Home, and End to navigate tabs. Scope labels distinguish options
for this chat, this browser, and the server.

With a Voxtral Realtime GGUF in the model directory, the audio panel can also
start **live transcription**. The browser sends 16 kHz PCM while the microphone
is open and replaces the draft transcript as the server returns updates. One
live audio model is held at a time and is released when recording stops; the
regular file/upload transcription remains limited to 30 seconds.

The CLI remembers the successfully loaded local GGUF in `last-model.json`
below the platform configuration directory (override with
`GOPHERLLM_MODEL_STATE_PATH`). Subsequent server starts can omit the model
selector; an explicit selector always wins. If the saved model is unavailable,
choose a discovered model in the browser picker or call `POST /models/load`.

## Embed the handler

Applications that already own an HTTP server can mount the entire API under
their own router, path prefix, and middleware stack:

```go
import (
    "net/http"

    gopherllm "github.com/SimonWaldherr/GopherLLM"
    "github.com/SimonWaldherr/GopherLLM/server"
)

model, err := gopherllm.Open(ctx, "model.gguf")
if err != nil {
    return err
}
defer model.Close()

mux.Handle("/llm/", http.StripPrefix("/llm",
    server.HandlerForModel(model, server.HandlerOptions{
        Defaults: gopherllm.DefaultGenerationOptions(),
    }),
))
```

`server.NewHandler` returns a closeable `*server.Handler`. A host that enables
model hot-swapping should stop its HTTP server and call `handler.Close()` to
release the active chat and embedding model mappings; `server.Serve` does this
when it returns.

The server API moved out of the root package: use `server.NewHandler`,
`server.HandlerOptions`, `server.ServeOptions`, and
`server.HandlerForModel(model, opts)` instead of the former `gopherllm.*`
server symbols.

## Optional features

A server nobody configured answers chat, completions, and embeddings, and lists
the GGUFs in `--model-dir`. Every capability that reaches the network, rewrites
process-wide state, or benchmarks the machine is opt-in:

| `--enable` name  | `server.Features` field | Adds |
| ---------------- | ----------------------- | ---- |
| `model-download` | `ModelDownload` | `/models/search`, `/models/download`, `/models/download/variants` — outbound Hugging Face requests that write GGUFs to disk |
| `autotune`       | `AutoTune`      | `/autotune`, `/autotune/run` — saturates the machine, then changes runtime tuning for every later request |
| `remote`         | `RemoteProxy`   | `/remote`, `/remote/models` — points every subsequent completion at another endpoint |
| `web-lookup`     | `WebLookup`     | The Wikimedia and OpenStreetMap tools. Requests still ask for them per call; this is the outer switch |
| `spreadsheet`    | `Spreadsheet`   | `/batch/parse` for the batch runner |
| `rag`            | `RAG`           | Knowledge-base status, document, upload, URL-import, reload, and search routes, plus a `search_documents` tool chat requests can opt into — see [Knowledge base search (RAG)](#knowledge-base-search-rag) |
| `model-catalog`  | `ModelCatalog`  | `/models`, `/models/load`, `/models/architecture`, `/models/analysis`, embedding-model and Voxtral audio routes. On by default in the CLI, off in the zero-value `Features` |
| `all`            | `AllFeatures()` | Everything above; `--full` is the same thing |

```sh
bin/gopherllm --model-dir /path/to/models --serve --chat \
  --enable model-download,autotune
```

A disabled capability is not registered, so its path answers 404 rather than
presenting a permission check, and `GET /deployment` reports the enabled set so
the Web UI can drop the panels nothing backs. `--enable` may be repeated and
adds up. Library users pass `server.Features` in `HandlerOptions`; its zero
value enables nothing, and `server.AllFeatures()` restores the pre-`Features`
surface in one line.

Agentic OS commands are separate and stay off unless `--os-commands` sets a
policy (or `HandlerOptions.AgentOS` is non-nil).

## Configuration and deployment profiles

The server portion of an explicit `--config` file lives under `server`:

```json
{
  "version": 1,
  "model_dir": "/path/to/models",
  "server": {
    "address": "127.0.0.1:8080",
    "features": ["model-download", "autotune"],
    "chat": true,
    "max_connections": 16
  }
}
```

Choose an explicit deployment profile when exposing the app. The policy is
enforced by the HTTP server; a hidden browser control is never the only
protection.

| Profile | Intended use | Inference and control boundary |
| --- | --- | --- |
| `local` (default) | One person on one laptop | Loopback by default. The owner may select models, download, tune, and change settings. A non-loopback listener is allowed, prints a warning saying so, and switches those privileged routes off for everyone — there is no token in this profile to distinguish the owner from the rest of the network. |
| `managed` | Shared server | Users can generate replies. Model changes, downloads, embedding-model loads, tuning, remote credentials, and agentic OS actions require the administrator token. |
| `browser` | Browser-hosted local inference | The app serves only the UI and WASM runtime. Each tab selects and runs its own GGUF through WASM/WebGPU; server inference and model controls are disabled. |

Local setup:

```sh
bin/gopherllm --model-dir /path/to/models --serve --chat \
  --deployment local
```

Managed setup (keep the token file readable only by the service account):

```sh
bin/gopherllm --model-dir /srv/gopherllm/models --model my-model \
  --serve 0.0.0.0:8080 --chat --deployment managed \
  --admin-token-file /etc/gopherllm/admin-token
```

Send the token as `X-GopherLLM-Admin-Token` or
`Authorization: Bearer ...`, or enter it in **Server administration** in the
browser for the current tab. It is not written to browser storage, URLs, logs,
or `--print-config` output. The built-in token protects operational controls,
not user identity or transport: use HTTPS and normal authentication at a
reverse proxy before exposing a managed server.

Browser-only setup:

```sh
make wasm-build
bin/gopherllm --serve 0.0.0.0:8080 --deployment browser --wasm-dir ./bin
```

This mode intentionally rejects a server-side `--model`: prompts, images, and
model bytes remain in the browser. WebGPU, camera, and screen capture require
HTTPS outside `localhost`.

## Remote OpenAI-compatible APIs

The local server can proxy `/v1/chat/completions` to an existing
OpenAI-compatible upstream. This keeps the chat UI/API available alongside
Ollama, llama.cpp, LM Studio, RustyLLM, or a hosted provider. It is a chat-only
proxy; the local engine remains independent of it.

Configure the upstream on a trusted server. The API key remains only in server
memory and is never returned by the configuration endpoint:

```sh
curl http://127.0.0.1:8080/remote \
  -H 'Content-Type: application/json' \
  -d '{"base_url":"http://127.0.0.1:11434","model":"llama3.2"}'
```

For OpenAI, use a body such as
`{"base_url":"https://api.openai.com/v1","api_key":"…","model":"…"}`.
`DELETE /remote` switches back to the local model and `GET /remote/models`
lists the upstream's advertised models.

## Browser workspace

The browser chat is a local workspace, not just a request form. Conversations,
drafts, per-chat instructions, sampling settings, and appearance are stored in
the browser's IndexedDB. It supports search, rename/delete, non-destructive
edit and retry branches, local text-file insertion, and JSON/Markdown export.
Changing a model creates a comparison branch and resubmits the same question.
Pinned chats stay above normal history and are preferred during bounded history
cleanup.

Nothing is synchronised to a third party by default. Assets use `no-store` and
same-origin security headers; run on a trusted local address unless a reverse
proxy adds network security. The embedded UI uses same-origin scripts and
styles with system fonts. Fenced Mermaid sources are displayed as copyable
code blocks.

**Model & chat** presents discovered GGUFs as a searchable library with
architecture, file size, context length, compatibility, load progress, and the
active model. Unsupported or auxiliary GGUFs stay hidden unless requested.
Settings separate model/chat, capabilities, generation, and workspace controls
without replacing manual sampling or context choices.

The model picker renders the selected card or table view when its settings
tab is open. In a local Chromium comparison with a 300-model test catalog,
a chat turn with settings closed created 17 HTML elements instead of 12,659.
Opening a 240-message history produced 2 transcript child-list mutations
instead of 242. Both runs streamed the same reply from a local Ministral model.

For a shared-device workspace, opt into server-backed history:

```sh
bin/gopherllm --chat-history ./gopherllm-chats.json.gz --serve 127.0.0.1:8080 --chat
```

Alternatively set `server.chat_history_path` in the JSON config and select
**GopherLLM server** under Settings → Workspace → Chat data. The server writes
a compact gzip file atomically with mode `0600`, caps the uncompressed workspace
at 64 MiB, and uses ETags to reject stale writes. It has no built-in user
authentication, so protect it before sharing.

The composer accepts any file type. Text files up to 500 KB are included in the
request; `.xlsx` and `.ods` are parsed locally into bounded tabular text.
Images, audio, video, PDFs, archives, and other binary files remain in the
browser as attachment cards unless a matching model path handles them; the
text-only server sends only their filename, type, and size. Batch mode accepts
JSON arrays/JSONL, CSV/TSV, Markdown chapters, text, `.xlsx`, and `.ods`.

With **Power commands**, `/goal` accepts `--rounds 2..8` and an optional
`--focus "…"`; `/review` audits the current conversation and `/plan` produces
an ordered implementation plan. Intermediate prompts are retained as ordinary
workspace history and passed to the model with an explicit untrusted-reference
boundary.

## Voxtral audio transcription

Place a **Voxtral Realtime GGUF** (`general.architecture=voxtral_realtime`) in
`--model-dir`, rebuild/restart the server, and open `/chat`:

```sh
go run ./cmd/gopherllm --model-dir /path/to/models --serve --chat
```

1. Click **Audio** below the message field.
2. Select the Voxtral model. **Refresh models** rescans the directory after
   adding a GGUF.
3. Choose an audio file or click **Record microphone**, then **Stop & transcribe**.
4. Review the transcript and click **Use in message**. It is appended to the
   current draft; sending the chat message remains a separate action.

The audio model is separate from the chat model. A chat model need not be
loaded to transcribe, and transcription does not replace it. This feature is
included in `model-catalog` (enabled by default in the CLI); embedders enable
`HandlerOptions.Features.ModelCatalog`. Browser-only deployment and the
on-device browser inference mode do not offer server transcription.

Audio stays between the browser and this server. Browser-supported formats
such as WAV, MP3, and WebM are decoded, averaged to mono, and resampled to
16 kHz by Web Audio before upload; no server-side ffmpeg is required for the
Web UI. Microphone access requires localhost or HTTPS and browser permission.
Recordings stop automatically at 30 seconds. File inputs are limited to
25 MiB and 30 seconds; the server accepts at most 2 MiB of WAV per request.

**Start live transcription** continuously captures audio with an AudioWorklet
in 200 ms blocks. Each session retains STFT/convolution tails and bounded
encoder/decoder attention caches; it processes only newly arrived audio.
Queued blocks are combined without waiting for a fixed recording length.
The draft updates while speaking, and stopping flushes the model's delayed
last words. No speech-boundary pause is required. Model loading and silence
warmup finish before capture starts. Only idle sessions expire after two
minutes; active capture can continue longer than 30 seconds.

On Apple Silicon, build with `go build -tags metal ./cmd/gopherllm` for the
fused GPU decoder and Accelerate encoder. The portable CPU path remains
available, but may not keep pace with microphone input. Realtime throughput
depends on hardware and competing inference; the UI reports a backlog and
stops with an error if more than ten seconds queue up. The model itself also
has a configured transcription delay, so 200 ms capture does not promise
200 ms word latency.

**Record microphone** and file uploads use the separate complete-clip path:
transcription begins after recording stops, with one model load per request.
**Cancel** stops either path at the next encoder frame/layer or decoder step.

The live API is `POST /v1/audio/realtime/sessions` with JSON `{"model":"…"}`,
followed by sequential `POST /v1/audio/realtime/sessions/{id}` requests with
raw mono 16 kHz little-endian PCM16 (at most two seconds per request).
Responses contain cumulative `text`. Add `?final=1` to flush and close; an
empty final body is valid. `DELETE` cancels a session. One live model is held
at a time and its weights are released on finalization, cancellation or idle
timeout.

The HTTP surface is `GET /models/audio` for audio model IDs and
`POST /v1/audio/transcriptions` with multipart `model` and `file` fields.
API clients must send **mono 16 kHz PCM16 or IEEE float32 WAV**. Optional
`response_format` accepts `json` (default, `{"text":"…"}`) or `text`.
Use the exact ID returned by `/models/audio`, not an arbitrary file path:

```sh
curl http://127.0.0.1:8080/models/audio
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F 'model=Voxtral-Mini-4B-Realtime-2602-Q6_K' \
  -F 'file=@clip-16k-mono.wav'
```

The standalone CLI uses the same model loading and decode schedule:

```sh
go run ./cmd/voxtral-transcribe --model /path/to/voxtral.gguf --audio clip.wav
```

It accepts PCM16 or IEEE float32 WAV, averages channels and linearly
resamples to 16 kHz. Export MP3 and other formats as WAV before using the
CLI. The `--max-extra-steps` flag adds encoded silence on the right
(default zero). Decoding never repeats the final embedding beyond the
encoded audio span. GGUF Q/K projections use split-half RoPE to match
their permuted rows. Control tokens such as `[STREAMING_WORD]` are
excluded from the transcript.

### Object detection

`GET /models/detection` lists YOLOv8/YOLO11 checkpoints (`.safetensors` or
Ultralytics `.pt`) found under `--model-dir`, plus the stock models
`yolo11n` … `yolo11x` and `yolov8n` … `yolov8x`. A stock entry reports `"available": false` until it is
in the Hugging Face cache. It is never downloaded implicitly: fetch it through
the admin-controlled `POST /models/download` with the entry's `download_ref`
and `download_file`:

```sh
curl http://127.0.0.1:8080/models/download \
  -d '{"ref":"Ultralytics/YOLO11@8b8ac7d1fae7468f85dbf89670dd66f41f485aab","files":["yolo11n.pt"]}'
```

`POST /v1/vision/detections` takes multipart `model` (an `id` from the
listing) and `file` (JPEG or PNG, at most 16 MiB and 40 megapixels). Optional
fields:

- `conf`: score threshold, default 0.25
- `iou`: NMS threshold, default 0.45
- `size`: square input size, a multiple of 32, default 640
- `classes`: comma-separated labels to keep

```sh
curl http://127.0.0.1:8080/v1/vision/detections \
  -F model=yolo11n -F file=@street.jpg -F classes=person,car
# {"model":"yolo11n","version":"yolo11","width":800,"height":556,
#  "detections":[{"class_id":0,"label":"person","confidence":0.89,
#                 "box":{"x_min":104,"y_min":91,"x_max":249,"y_max":464}}, …]}
```

In the chat UI, the same detector is used three ways:

- **Object detection** (the viewfinder button in the composer) opens a
  workbench that runs YOLO alone, with no language model involved. It works
  with a text-only chat model or with none loaded. It detects on an image
  (chosen or dropped) or live on the camera or a screen share, and filters
  by label and confidence. It shows counts per label, a box table, and for
  live feeds a log of objects appearing and leaving, with an optional beep.
  Results export as JSON or as an annotated PNG. If a vision chat model is
  loaded, the image or the selected regions can be handed to the chat.
- **Find objects** on an attached image lets you click boxes. Only those
  regions, or a numbered collage of up to four of them, are sent to the
  vision model, together with what the detector saw.
- **Detector gate** in live camera mode runs YOLO on every frame. It asks
  the vision model only when a watched label is in view and the detections
  changed since its last answer (or that answer is older than 15 s), and
  then sends just the crops.

Boxes are in source-image pixels. Loaded networks stay cached (two at a time),
and at most two detections run concurrently. Like the audio routes, these
routes are part of the model catalog feature and are disabled in the browser
deployment profile.

## Context and prefix cache

The chat defaults to **Smart — recent complete turns**. Full history stays in
IndexedDB, but each request selects the newest complete turns that fit the
loaded model's actual template and token budget. Leading system instructions
stay pinned, tool calls stay with the originating user turn, and the latest
turn is never cut mid-message.

**Auto-compress — dense technical context** acts only when the original prompt
does not fit. It conservatively shortens older plain assistant prose only when
the active tokenizer confirms fewer tokens, then selects complete recent turns
if needed. Compression preserves user/system messages, the newest complete turn,
tool/image payloads and formatted content. **Full history — stop when full**
preserves the strict behaviour used by normal API clients. The API can opt into
the local modes with:

```json
{"gopherllm_context_mode":"autoCompress"}
```

Allowed values are `recent`, `autoCompress`, and `full`. Non-streaming replies
include `X-GopherLLM-Context-*` headers and a `gopherllm_context` object;
streaming replies carry the final data in the terminal SSE choice.

**Recall relevant earlier turns** is a separate, off-by-default checkbox for
local server models using Smart or Auto-compress context. When older history
has been dropped, BM25 can add up to three complete earlier text turns as
quoted reference data. The real model template and tokenizer limit the extra
prompt tokens to 512 or one eighth of the prompt budget, whichever is smaller.
Tool/image turns are excluded; past tool actions are never replayed. This uses
only the history supplied in the current request, with no persistent index or
embedding model. Edits, branches, deletions and resets therefore search only
their own submitted history. It is independent of the document search tool and
saved-chat embedding search, and unavailable with Full history, browser
inference or a remote API. API callers enable it with:

```json
{"gopherllm_context_mode":"recent","gopherllm_context_rag":true}
```

When turns are added, `gopherllm_context.recall` reports `mode` (`bm25`),
`indexed_turns`, `token_budget`, `added_tokens`, and `sources`. Each source has
an `id`, one-based `turn`, zero-based `start_message`, exclusive `end_message`,
a non-cryptographic 32-hex-character `hash` checksum and BM25 `score`. The UI
shows the recalled turn count and added prompt tokens. This metadata is also
included in the terminal SSE choice for structured JSON replies.

While a local server runs, it retains one bounded KV prefix cache for the most
recent rendered prompt. Follow-up turns can process only the changed suffix;
edits and branches reuse only an exact unchanged prefix. The cache uses the
normal generation workspace, is capped at 512 MiB, and is memory-only. Responses
expose `gopherllm_cache` with `mode`, `hit`, `reused_tokens`, and
`prompt_tokens`; OpenAI-compatible usage also reports
`usage.prompt_tokens_details.cached_tokens`.

Local server generation can opt into exact greedy prompt lookup through its
startup defaults:

```sh
bin/gopherllm model.gguf --serve --chat --temp 0 --prompt-lookup-tokens 7
```

The equivalent config is `generation.prompt_lookup_tokens: 7` with
`generation.temperature: 0`; embedded handlers set
`HandlerOptions.Defaults.PromptLookupTokens`. The range is 0–7, with zero
disabled. Requests must retain deterministic sampling (temperature zero or
top-k one); JSON-object constrained output cannot use speculation. These are
local inference defaults, with no additional per-request HTTP field or browser
setting. A matching history continuation takes precedence over an enabled Qwen
MTP head; a miss falls back to MTP. Short block verification, adaptive windows
and `GenerationResult.Stats.Speculation` are described in the
[core documentation](../README.md#speculative-decoding). Throughput depends on
the model, accepted candidates and target hardware.

## HTTP API

Chat, completions, embeddings, `/health`, `/deployment`, and `/privacy` are
always present. The model, download, autotune, remote, and batch routes below
exist only where the matching capability is enabled; see
[Optional features](#optional-features). `GET /deployment` lists what this
server actually registered:

```sh
curl -s http://127.0.0.1:8080/deployment
# {"admin":true,"admin_required":false,...,"features":{"autotune":false,"model-catalog":true,...}}
```

A closed connection or client-side timeout cancels the request's generation
and any in-flight agentic tool call, rather than letting either run to
completion for nobody to read.

Minimal OpenAI-compatible request:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Write a haiku about Go."}],
    "max_tokens": 64,
    "temperature": 0.7
  }'
```

Set `"stream": true` for SSE streaming. The handler exposes:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness and loaded-model id |
| POST | `/generate` | Native generation API (prompt/messages, tools) |
| POST | `/v1/chat/completions` | OpenAI-compatible chat, streaming, tools, and reasoning |
| POST | `/v1/completions` | OpenAI-compatible text completion |
| POST | `/v1/tokenize` | Encode standalone text with the loaded local tokenizer |
| POST | `/v1/embeddings` | OpenAI-compatible embeddings |
| POST | `/v1/multimodal/embeddings` | Clipstral text, image and video-frame embeddings with `--clipstral-model`. [Request format](../docs/clipstral.md#run-locally) |
| GET | `/v1/models` | OpenAI-compatible loaded-model listing |
| GET | `/v1/skills` | Configured skill names and descriptions |
| POST | `/api/generate` | Ollama-compatible generation |
| POST | `/api/chat` | Ollama-compatible chat with tools |
| POST | `/api/embeddings` | Ollama-compatible embeddings |
| GET | `/models` | Discover GGUFs under `--model-dir` |
| GET | `/models/analysis` | Inspect GGUF layout, tensor storage and KV cache, optionally comparing two headers |
| POST | `/models/load` | Hot-swap a supported discovered GGUF |
| POST | `/models/embed/load` | Load an embedding GGUF for API embeddings/history search |
| GET / POST / DELETE | `/remote` | Inspect, configure, or clear an upstream chat proxy |
| GET | `/remote/models` | List upstream models |
| GET | `/autotune` | Report active/cached Auto Mode state |
| POST | `/autotune/run` | Run or apply Auto Mode tuning |
| GET | `/chat`, `/style.css`, `/script.js` | Browser UI (`--chat`) |
| GET | `/chat/storage` | Report server-history availability |
| GET / PUT / DELETE | `/chat/workspace` | Read, replace, or clear server workspace |
| GET | `/models/audio` | List local Voxtral Realtime models |
| POST | `/v1/audio/transcriptions` | Transcribe mono 16 kHz WAV (multipart `model`, `file`) |
| GET | `/models/detection` | List YOLO checkpoints under `--model-dir` and stock YOLO models |
| POST | `/v1/vision/detections` | Detect objects in a JPEG/PNG (multipart `model`, `file`) |
| POST | `/batch/parse` | Parse local `.xlsx`/`.ods` batch data |
| GET | `/rag/status` | Document/chunk counts for the knowledge base |
| GET / POST / DELETE | `/rag/documents` | List, add, or remove an indexed document |
| POST | `/rag/search` | Preview a search against the knowledge base without a chat turn |

### GGUF analysis

Open **Model architecture → GGUF analysis** in the chat UI. Select a local
file, optionally select another to compare with, then choose **Analyze**.
The viewer can inspect a catalog file without loading it for chat. **Save
JSON** exports the current report, including the displayed tensor page.

```sh
curl -sS http://127.0.0.1:8080/models
curl -sS -G http://127.0.0.1:8080/models/analysis \
  --data-urlencode 'model=base' --data-urlencode 'compare=smaller' \
  --data-urlencode 'tensor=blk.0.' -d 'context=4096&offset=0&limit=10'
```

Replace `base` and `smaller` with exact IDs returned by `/models`. Omit
`model` to inspect the active runner and omit `compare` for a single model.
Both selectors use catalog IDs only. The handler accepts no arbitrary paths
or URLs. It requires the model catalog feature in local or managed deployment.

The response contains the original Go `Analysis` in `summary`, a physical
`layout` when available, `components`, `blocks` and a page of `tensors`.
`matches` counts all matching names. Optional `context` and `compare`
add `kv` and `comparison`. A successful HTTP request can still report
structural errors. Check `layout.complete`, `layout.errors` and
`layout.issues` before using the file. See [GGUF Analyzer](../README.md#gguf-analyzer)
for limits, units and the scope of each check.

### Local output choices and token inspection

Use the `gopherllm_choices` extension to restrict successful chat responses to
one literal answer. Describe the alternatives in the prompt.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role":"user","content":"Classify a refund request as billing, shipping or other."}],
    "gopherllm_choices": ["billing","shipping","other"],
    "temperature": 0, "max_tokens": 8
  }'
```

With `stream: true`, the server sends the complete answer in one content
delta. This avoids publishing an ambiguous prefix such as `on` when
`online` is also allowed. Invalid lists, remote forwarding, tools, explicit
skills, research, JSON constraints and stop sequences produce HTTP 400.
If no choice can be completed, the server returns HTTP 422 before sending
any stream data. See [label limits and token budgets](../README.md#choosing-a-label).

To inspect up to 64 KiB of text without running inference, use the local
tokenizer. An optional `model` must match the loaded model.

```sh
curl -sS http://127.0.0.1:8080/v1/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"text":"Grüße aus Wien! 🙂"}'
```

The result includes `model`, `token_count` and parallel arrays `ids` and
`pieces`. Each piece contains `text`. When one token holds only part of a
UTF-8 character, `text` is empty and `bytes_hex` preserves the raw bytes.
Encoding uses the model's standalone boundary tokens without a chat template.
The endpoint requires a loaded local model even if chat uses a remote API.

## Tools, skills, and research

`/v1/chat/completions`, `/generate`, and `/api/chat` accept an OpenAI-shaped
`tools` array. A model that requests a tool returns
`finish_reason: "tool_calls"`; append that assistant message and a `role: "tool"` result to
the next request. Mistral-family models use their native tool format; other
templates use the generic `<tool_call>{...}</tool_call>` convention. Set
`"tool_choice":"none"` to disable offering tools for one request.

Models that emit `<think>...</think>` (and gpt-oss channels) return reasoning
separately as `reasoning_content`, including streaming deltas, rather than
leaving it mixed into visible text.

### Skills

Point `--skills-dir` at a directory of `SKILL.md` files:

```text
skills/
  pdf-fill/SKILL.md
  git-review/SKILL.md
```

```markdown
---
name: pdf-fill
description: Fill out a PDF form given field values.
---
Full instructions the model receives once it loads this skill...
```

The model sees each name/description through a `load_skill` tool and receives a
full skill body only if it asks for it. In the server application that loop is
resolved internally before a response is returned; callers still receive their
own non-skill tool calls as usual. `GET /v1/skills` lists configured skills.
`--skills-dir` also works in CLI one-shot and REPL mode.

### Knowledge base search (RAG)

`--enable rag` turns on a server-side document index (the `rag` package's
hybrid BM25/vector search) and offers chat requests a `search_documents`
tool built from the `agent` package's `agent.SearchDocumentsTool`:

```sh
bin/gopherllm --model-dir /path/to/models --serve --chat \
  --enable rag --rag-docs ./docs
```

`--rag-docs <dir>` indexes every plain-text file under `dir` at startup. The
same directory can be scanned again with `POST /rag/reload`. The Web UI's
**Knowledge base** panel (Settings → Capabilities) can also paste text, upload
several supported text files at once, and import up to 20 public HTTP(S)
sources per request. A ZIP upload expands into one document per supported
entry without writing the archive to disk; archives are bounded to 200
entries, 4 MiB per extracted file, and 20 MiB total extracted text.
Wikipedia article URLs use MediaWiki's plaintext API, including article
redirects, so the complete article is indexed without Wikipedia navigation or
page chrome. Other HTML pages are reduced to readable text; scripts, styles,
navigation, headers, and footers are discarded. URL-based documents receive a
stable ID derived from their normalized source URL: importing the same source
again updates it instead of creating a duplicate. The Web UI exposes the same
operation as **Refresh** next to every imported web source.
The panel's **Test retrieval** form previews the same ranked chunks and source
metadata that `search_documents` can return to a chat, making it possible to
check ingestion and chunking before asking the model a question.

The default file allowlist and 4 MiB per-file cap match `rag.Index.AddFS` and
`agent.Agent`'s `WithDocuments`. URL imports are capped at 2 MiB and protected
against requests to loopback, private, link-local, and metadata addresses.
Examples:

```sh
curl -X POST http://127.0.0.1:8080/rag/documents \
  -H 'Content-Type: application/json' \
  -d '{"title": "Return Policy", "text": "Products may be returned within 30 days..."}'

curl -X POST http://127.0.0.1:8080/rag/upload \
  -F 'files=@handbook.md' -F 'files=@faq.txt'

curl -X POST http://127.0.0.1:8080/rag/upload \
  -F 'files=@engineering-docs.zip'

curl -X POST http://127.0.0.1:8080/rag/fetch \
  -H 'Content-Type: application/json' \
  -d '{"url": "https://de.wikipedia.org/wiki/Retrieval-Augmented_Generation"}'

curl -X POST http://127.0.0.1:8080/rag/fetch \
  -H 'Content-Type: application/json' \
  -d '{"sources": [
    {"url": "https://example.com/handbook"},
    {"url": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"}
  ]}'

curl -X POST http://127.0.0.1:8080/rag/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "return window", "top_k": 5}'

curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is our return policy?"}], "gopherllm_rag": true}'
```

The model decides whether to call `search_documents` at all — an empty index
offers no tool, and a request that does not set `"gopherllm_rag": true` never
sees it. `search_documents` is offered only once the corpus is non-empty, the
same `Len() > 0` gate `agent.Agent`'s default `RetrieveByTool` mode uses.

Adding, uploading, importing, reloading, or removing a document changes a
corpus every user's chat then searches, so in `managed` deployment those
actions require the administrator token; listing, status, and search stay
public reads (like `GET /remote`). Use `--rag-snapshot <path>` to persist
runtime additions across restarts, and `--rag-embed-model <model.gguf>` to
enable hybrid vector + keyword search instead of the default keyword-only
mode. See [Configuration and deployment
profiles](#configuration-and-deployment-profiles).

### Wikimedia and OpenStreetMap

The browser can opt into **Wikipedia & Wikidata research** per chat; API
clients set `"gopherllm_wikimedia": true`. The model can use bounded
`wikipedia_search`, `wikipedia_summary`, `wikidata_entity`, and read-only
`wikidata_sparql` tools. Only the selected search term/title/Q-ID/query is sent
to Wikimedia, never the full chat transcript. SPARQL permits only `SELECT` or
`ASK`, rejects `SERVICE`/updates, and caps results at 25 rows.

**OpenStreetMap place research** is separately opt-in with
`"gopherllm_openstreetmap": true`. Only the bounded model-selected place query
is sent to the configured Nominatim endpoint. The public endpoint is limited to
direct low-volume lookups (at most one request per second); configure a
self-hosted compatible service with `server.HandlerOptions{OSMSearchURL: "..."}`
for larger workloads. See the [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/).

Go hosts can construct the same optional research tools directly:

```go
tools := server.NewResearchTools(server.ResearchOptions{
    Wikimedia:     true,
    OpenStreetMap: true,
})
result, err := gopherllm.RunAgenticChatWithTools(
    model.Runner(),
    []gopherllm.ChatMessage{gopherllm.UserMessage("Where is the Brandenburg Gate?")},
    gopherllm.DefaultGenerationOptions(), nil, tools, nil,
)
```

Every result carries a source URL and attribution. No research source is active
by default.

## Autotuning from the UI

With `--chat`, Settings contains a **Performance** panel with an effort
selector and **Tune now** button. It uses `GET /autotune` and
`POST /autotune/run`, and distinguishes a tuning active in this process from a
cached result from an earlier run. Tuning pauses generation while measurement
holds the shared runner lock. The underlying `--auto` modes and methodology are
documented in the [root README](../README.md#auto-mode-hardware-autotuning).

## Server Make targets

`make serve MODEL=... CHAT=1` starts the HTTP server and chat UI. On macOS,
`make serve` auto-detects Metal when Xcode Command Line Tools are present;
`METAL=0` forces the portable CPU build.

```sh
make serve MODEL="my-model.gguf" CHAT=1
make serve-metal MODEL="my-model.gguf" CHAT=1 THREADS=8
make serve-auto MODEL="my-model.gguf" CHAT=1
make serve-auto-metal MODEL="my-model.gguf" CHAT=1
```

`serve-metal` prepares CPU fallback kernels by default
(`PREPARE_QUANT=0` disables preparation). Add `AUTO=1` to tune before accepting
requests; `AUTO_EFFORT=quick|balanced|thorough` selects calibration depth.
`SKILLS_DIR=path/to/skills` enables skills for `serve`, as it does for the CLI
inference modes.

## Privacy

Local inference makes no network request and GopherLLM has no telemetry. Use:

```sh
gopherllm --privacy
curl http://127.0.0.1:8080/privacy
```

The report names every opt-in feature that can send data externally, its
destination, and the limited data it may send. Hugging Face imports, remote
proxies, and factual research sources remain opt-in.

## Native typed decisions

To serve Laya classification, start `gopherllm --laya-model hf:convaiinnovations/laya
--laya-subfolder multilingual --serve` (on one line). `POST /v1/systemone` accepts
state and typed questions; `GET /v1/models` lists the configured classifier.
See [native Laya classification](../docs/laya.md) for complete CLI, API and Go examples.
The model executes locally. API requests cannot download or select filesystem paths.

For record-by-record file processing, open `/classify` in the browser or send
`file` and `options` multipart fields to `POST /v1/systemone/csv`. The returned
CSV has one extra result column. See the [CSV workflow](../docs/laya.md#csv-as-a-unix-filter)
for upload limits, options, pipes and examples.
