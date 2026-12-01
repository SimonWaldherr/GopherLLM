# European text models

GopherLLM runs these GGUF checkpoints locally. The examples use the normal
chat entry point and can also be used with the server and Go API.

| Checkpoint | Native support | Checkpoint used for validation |
| --- | --- | --- |
| Teuken 7B Instruct Commercial | SentencePiece Unigram, NFKC, and native multi-turn chat | Q4_K_S |
| EuroLLM 1.7B Instruct | Mandatory system turn and significant whitespace in the released ChatML format | Q4_K_M |
| Apertus v1.1 0.5B Instruct | Dense decoder with per-head Q/K RMSNorm and xIELU, plus native text chat | Q4_K_M |

## Teuken

GGUFs from the original conversion identify the vocabulary as `llama`.
GopherLLM recognizes the Teuken family metadata and vocabulary markers and
uses the original Unigram scoring. Chat preserves whitespace, includes the
assistant end token in history, and starts generation at `Assistant: `.
The system instruction can be supplied in the desired language.
[OpenGPT-X model card](https://huggingface.co/openGPT-X/Teuken-7B-instruct-commercial-v0.4) · [Published tokenizer](https://huggingface.co/openGPT-X/Teuken-7B-instruct-commercial-v0.4/blob/e91cc26f0a5b1082c1375fd161ccb8cc0a05b291/gptx_tokenizer.py)

```sh
gopherllm ./Teuken-7B-instruct-commercial-v0.4.Q4_K_S.gguf \
  --system-prompt 'Antworte auf Deutsch.' \
  --prompt 'Was ist die Hauptstadt von Frankreich?' --temp 0 --max-tokens 24
```

On the real GGUF, 87 token IDs matched the original SentencePiece model
across German, Greek, Polish, French and multi-turn prompts. The fixture
covers combining accents, compatibility characters and consecutive spaces.

## EuroLLM

The original 1.7B Instruct template emits a system turn even when the caller
omits it and preserves spaces inside each message. GopherLLM recognizes the
fixed-system form used in the published QuantFactory GGUF. The newer 2512
templates use the general ChatML path. The tokenizer test compared 53 IDs
against llama.cpp on the 1.7B release across two prompts.
[UTTER 1.7B tokenizer](https://huggingface.co/utter-project/EuroLLM-1.7B-Instruct/blob/main/tokenizer_config.json) · [Tested GGUF](https://huggingface.co/QuantFactory/EuroLLM-1.7B-Instruct-GGUF/blob/4126f034ddfe7fd39ca3378ae58d3b1d74065315/EuroLLM-1.7B-Instruct.Q4_K_M.gguf)

```sh
gopherllm ./EuroLLM-1.7B-Instruct.Q4_K_M.gguf \
  --prompt 'Was ist die Hauptstadt von Portugal?' --temp 0 --max-tokens 24
```

## Apertus

The `apertus` GGUF loader validates per-layer xIELU coefficients and Q/K
normalization weights. The decoder applies those coefficients in both decode
and batched prefill. The text renderer supports the numbered v1.1 markers
and the named 2509 markers. The real model check used the 0.5B v1.1 release.
The 2509 chat boundaries are covered by a synthetic fixture.
[Swiss AI model card](https://huggingface.co/swiss-ai/Apertus-v1.1-0.5B-Instruct) · [Tested GGUF](https://huggingface.co/NonMiFrega/Apertus-v1.1-0.5B-Instruct-Q4_K_M-GGUF/blob/e2a31fc510c3560ff7e8621466fc1f90c6091f70/apertus-v1.1-0.5b-instruct-q4_k_m.gguf)

```sh
gopherllm ./apertus-v1.1-0.5b-instruct-q4_k_m.gguf \
  --prompt 'What is the capital of France?' --temp 0 --max-tokens 24
```

## Tests

In a CPU check on the three GGUFs above, the first eight greedy positions
per model agreed with llama.cpp 1.1.0 (build 12774) on identical prompt and
continuation prefixes. The Teuken case includes the expected
end-of-generation position.

Each released checkpoint also generated 24 tokens in each of three
sequential CLI requests on an M2 Max with `--metal --threads 8`, temperature
zero, repeat penalty 1 and `GOPHERLLM_Q8_ACTIVATIONS=0`. Median decode was
13.53 tokens/s for Apertus, 18.15 for EuroLLM and 4.09 for Teuken. The
system prompt was “Antworte auf Deutsch.” and the question was “Erkläre in
vier vollständigen Sätzen, wie Regen aus Wolken entsteht. Verwende einfache
Sprache.” These are measurements of the tested GGUFs at 47, 44 and 34
prompt tokens, respectively.

```sh
GOPHERLLM_TEUKEN_TOKENIZER_GGUF=/path/to/Teuken.gguf \
GOPHERLLM_EUROLLM_TOKENIZER_GGUF=/path/to/EuroLLM.gguf \
  go test ./internal/engine ./internal/tokenizer -count=1 \
    -run 'Test(Apertus|.*Teuken|EuroLLMReleasedTokenizerGGUF|RenderEuroLLM)'
```

For Mistral-family acceleration, see the
[Ministral Metal benchmark](../benchmarks/metal/ministral-decode.md).
