# Timestral forecasting

GopherLLM executes Mistral's Timestral 5M, 28M, 123M and 209M checkpoints on
the CPU. The model directory contains the published `config.json` and
`model.safetensors`. Inference uses Go and the local weights.
[Timestral release](https://mistral.ai/news/timestral/) ·
[Published checkpoints](https://huggingface.co/models?author=mistralai&search=Timestral)

## Forecast from the CLI

```sh
go build -o ./bin/gopherllm ./cmd/gopherllm
printf '%s\n' '{"context":[[12,14,13,16,15,18,17,19]],"prediction_length":4}' |
  ./bin/gopherllm timestral --model hf:mistralai/Timestral-5M
```

An explicit `hf:` selector downloads both checkpoint files into the existing
Hugging Face cache. Use `--hf-offline` to read only complete cache entries,
or pass a local directory as `--model`. Use `--input request.json` to read
the request from a file. The forecast is written as JSON to stdout.

## Input and output

Each row in `context` is one target variate in a group forecast jointly.
All rows have the same number of equally spaced historical time steps.
`prediction_length` gives the number of steps to forecast for each target.
The output contains `quantile_levels`, `quantiles[target][step][quantile]`
and `median[target][step]`.

The four official checkpoints retain up to 32,768 historical steps. Horizons
longer than 1,024 steps feed each block's median back into the next block.
GopherLLM bounds the total forecast size and working set, so a request with
many variates and long histories may need smaller groups of related series.

Use JSON `null` for a missing numeric observation. An optional
`observation_mask` matches the shape of the target matrix and can mark more
points as unobserved by setting them to `false`.

Numeric `past_covariates` have one row per covariate and the same length as
the target history. Numeric `known_covariates` have the historical values
followed by `prediction_length` known future values.
The corresponding `categorical_past_covariates` and
`categorical_known_covariates` take numeric category IDs.

In Go, use `gopherllm.OpenTimestral(modelDir)` and
`model.Forecast(ctx, gopherllm.TimestralRequest{...})`. Pass
`float32(math.NaN())` for missing numeric observations and `math.NaN()` for
missing category IDs. The Go API accepts one group of variates per call.

The loader orders Q/K/V weights by attention head once. Each forecast reuses
its own work buffers across blocks and both signed passes. A forecast with
one target and zero covariates skips query and key projections in variate
attention.

The implementation follows [Mistral's Apache-2.0 reference code](https://github.com/mistralai/timestral)
for checkpoint compatibility. Model weights use the terms in their respective
model cards.

## Check against Mistral's reference

The optional parity test compares every forecast quantile with Mistral's
PyTorch output. Install the upstream Timestral package in a Python environment
for this check and point both commands at the same local checkpoint.

```sh
python scripts/timestral_reference.py ./Timestral-5M 5M /tmp/timestral-ref --long
GOPHERLLM_TIMESTRAL_MODEL=./Timestral-5M \
GOPHERLLM_TIMESTRAL_SIZE=5M GOPHERLLM_TIMESTRAL_REFERENCE=/tmp/timestral-ref \
  go test ./internal/engine -run '^TestTimestralOfficialCheckpoint$' -count=1 -v
```
