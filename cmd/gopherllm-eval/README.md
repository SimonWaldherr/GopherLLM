# gopherllm-eval

Run the same streamed Chat Completions fixtures against two running servers.
Pass the full completion URLs and configure each server before the run. The KV
format flags record the server settings as labels.

```sh
mkdir -p .cache/eval
run_dir=$(mktemp -d .cache/eval/ministral-kv.XXXXXX)
go run ./cmd/gopherllm-eval \
  -url http://127.0.0.1:8080/v1/chat/completions \
  -candidate-url http://127.0.0.1:8081/v1/chat/completions \
  -model ministral-3b -model-file /path/to/ministral-3b.gguf \
  -candidate-model-file /path/to/ministral-3b.gguf \
  -kv-format FP32 -candidate-kv-format FP16 \
  -fixtures ./fixtures.json -warmup 1 -n 4 -seed 1 \
  -manifest "$run_dir/run.json" > "$run_dir/run.jsonl"
```

Use the served model ID. By default the candidate uses the baseline ID. Set
`-candidate-model` for a different ID. Pass `-model-file` and
`-candidate-model-file` for the weights you want to fingerprint, even when both
servers use the same file. Two servers can have the same model ID with different
weights.
Set `GOPHERLLM_EVAL_TOKEN` and `GOPHERLLM_EVAL_CANDIDATE_TOKEN` for authenticated
endpoints. Use `-server-pid` and `-candidate-server-pid` for optional RSS sampling
with local loopback endpoints. `-hardware`, `-backend`, `-build-tags`,
`-quantization` and `-server-revision` record the shared test setup. Omitting
`-candidate-url` runs the single-endpoint evaluation.

Fixture files are JSON arrays. The built-in suite runs when `-fixtures` is
omitted. Each fixture needs a unique `id` and a nonempty `messages` array. Use
`max_tokens` to override the run-wide budget or `allow_length` to accept a
nonempty text response that ends at that budget. `equals` compares the text after
trimming surrounding whitespace. `contains` checks for case-insensitive
substrings. JSON and tool predicates are available through `response_format`,
`json_equals`, `tools`, `tool_name` and `tool_arguments`.

```json
[
  {
    "id": "recall",
    "task": "long-context",
    "messages": [{"role": "user", "content": "Repeat only the code ORBIT-732."}],
    "equals": "ORBIT-732",
    "max_tokens": 32
  }
]
```

The paired JSONL stream includes one environment record, one record per measured
pair and a summary. Both variants use the same fixture, seed and temperature,
and the request order alternates across repetitions for each fixture. For text
responses, `identical_output` compares hashes of the exact streamed text. For
tool calls, it compares the names and structured arguments in call order along
with any streamed text. A quality regression is a conformant candidate response
that fails a fixture whose baseline passed. HTTP or protocol failures also cause
a failing exit status and are recorded as evaluation errors.

The optional JSON manifest records the settings, SHA-256 of the fixture suite,
any supplied weights and the measured results. Its path must be new. The
example puts both reports in an ignored cache directory. Weight hashing runs
after the measurements so the sequential file read cannot warm the measured
model pages.

`prompt_tokens` and `cached_prompt_tokens` come from endpoint usage. A missing
value appears as `null`. Warm-ups and repeated prompts can populate a server's
prompt cache. Configure both endpoints consistently and check cache hits before
comparing cold prompt processing. `observed_decode_tokens_per_second` estimates
the client-observed rate from the first to last content chunk. It requires more
than one observed chunk and includes server flush and transport timing. RSS is
the sampled process peak during the request.
