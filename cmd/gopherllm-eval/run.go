package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"runtime"
	"time"

	"github.com/SimonWaldherr/GopherLLM/internal/outputfile"
)

type variant struct {
	Name      string      `json:"name"`
	Endpoint  string      `json:"endpoint"`
	Model     string      `json:"model"`
	ServerPID int         `json:"server_pid,omitempty"`
	KVFormat  string      `json:"kv_format,omitempty"`
	ModelFile *fileDigest `json:"model_file,omitempty"`
	modelPath string
	token     string
}

func (v variant) validate() error {
	u, err := url.Parse(v.Endpoint)
	if err != nil || u.Hostname() == "" || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		return fmt.Errorf("%s URL must be an HTTP(S) endpoint without credentials, query, or fragment", v.Name)
	}
	if v.ServerPID < 0 || v.ServerPID > 0 && u.Hostname() != "127.0.0.1" && u.Hostname() != "localhost" && u.Hostname() != "::1" {
		return fmt.Errorf("%s server PID requires a local loopback endpoint", v.Name)
	}
	if v.modelPath != "" {
		info, err := os.Stat(v.modelPath)
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("%s model file must be a regular file", v.Name)
		}
	}
	return nil
}

type pairResult struct {
	Kind              string      `json:"kind"`
	Fixture           string      `json:"fixture"`
	Task              string      `json:"task"`
	Repetition        int         `json:"repetition"`
	Order             string      `json:"order"`
	Baseline          measurement `json:"baseline"`
	Candidate         measurement `json:"candidate"`
	IdenticalOutput   bool        `json:"identical_output"`
	QualityRegression bool        `json:"quality_regression"`
}

type runSummary struct {
	Kind               string `json:"kind"`
	Evaluations        int    `json:"evaluations"`
	FailedEvaluations  int    `json:"failed_evaluations"`
	Pairs              int    `json:"pairs"`
	IdenticalOutputs   int    `json:"identical_outputs"`
	QualityRegressions int    `json:"quality_regressions"`
}

func (m measurement) passed() bool {
	return m.Conformant && m.OutputValid && (m.Semantic == nil || *m.Semantic)
}

func run(ctx context.Context, args []string, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("gopherllm-eval", flag.ContinueOnError)
	flags.SetOutput(stderr)
	baseline := variant{Name: "baseline", token: os.Getenv("GOPHERLLM_EVAL_TOKEN")}
	candidate := variant{Name: "candidate", token: os.Getenv("GOPHERLLM_EVAL_CANDIDATE_TOKEN")}
	flags.StringVar(&baseline.Endpoint, "url", "http://127.0.0.1:8080/v1/chat/completions", "compatible Chat Completions endpoint")
	flags.StringVar(&baseline.Model, "model", "", "exact served model ID (required)")
	flags.IntVar(&baseline.ServerPID, "server-pid", 0, "optional local server PID for 100ms RSS sampling; loopback endpoints only")
	flags.StringVar(&baseline.modelPath, "model-file", "", "optional local baseline GGUF to hash for the manifest")
	flags.StringVar(&baseline.KVFormat, "kv-format", "", "baseline KV format label for the report")
	flags.StringVar(&candidate.Endpoint, "candidate-url", "", "enable paired A/B comparison with this endpoint")
	flags.StringVar(&candidate.Model, "candidate-model", "", "candidate served model ID; defaults to -model")
	flags.IntVar(&candidate.ServerPID, "candidate-server-pid", 0, "optional candidate server PID for RSS sampling")
	flags.StringVar(&candidate.modelPath, "candidate-model-file", "", "optional local candidate GGUF to hash for the manifest")
	flags.StringVar(&candidate.KVFormat, "candidate-kv-format", "", "candidate KV format label for the report")
	manifestPath := flags.String("manifest", "", "new path for a versioned JSON run manifest")
	fixturesPath := flags.String("fixtures", "", "JSON fixture array; default synthetic suite")
	n := flags.Int("n", 3, "measured repetitions per fixture")
	warmup := flags.Int("warmup", 1, "unmeasured full-suite repetitions")
	maxTokens := flags.Int("max-tokens", 128, "default completion token budget")
	seed := flags.Int64("seed", 1, "sampling seed; temperature is fixed at zero")
	timeout := flags.Duration("timeout", time.Minute, "per-request deadline")
	hardware := flags.String("hardware", "unspecified", "server hardware description")
	backend := flags.String("backend", "unspecified", "server backend")
	tags := flags.String("build-tags", "unspecified", "server build tags")
	quant := flags.String("quantization", "unspecified", "server model quantization")
	revision := flags.String("server-revision", "unspecified", "server build revision")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if flags.NArg() != 0 || baseline.Model == "" || *n < 1 || *warmup < 0 || *maxTokens < 1 || *timeout <= 0 {
		return fmt.Errorf("model, n, max-tokens and timeout must be valid; positional arguments are unsupported")
	}
	if *manifestPath != "" {
		if err := outputfile.CheckNew(*manifestPath); err != nil {
			return err
		}
	} else if baseline.modelPath != "" || candidate.modelPath != "" {
		return fmt.Errorf("model-file flags require -manifest")
	}
	variants := []variant{baseline}
	paired := candidate.Endpoint != ""
	if paired {
		if candidate.Model == "" {
			candidate.Model = baseline.Model
		}
		variants = append(variants, candidate)
	} else if candidate.Model != "" || candidate.ServerPID != 0 || candidate.modelPath != "" || candidate.KVFormat != "" {
		return fmt.Errorf("candidate flags require -candidate-url")
	}
	for _, v := range variants {
		if err := v.validate(); err != nil {
			return err
		}
	}
	fixtures, fixtureSHA, err := loadFixtures(*fixturesPath)
	if err != nil {
		return err
	}
	env := map[string]any{
		"kind": "environment", "endpoint": baseline.Endpoint, "model": baseline.Model, "hardware": *hardware,
		"backend": *backend, "build_tags": *tags, "quantization": *quant, "server_revision": *revision,
		"temperature": 0, "seed": *seed, "max_tokens": *maxTokens, "timeout": timeout.String(), "server_pid": baseline.ServerPID,
		"warmup_repetitions": *warmup, "measured_repetitions": *n, "fixtures": len(fixtures), "fixtures_sha256": fixtureSHA,
		"client_go": runtime.Version(), "client_os": runtime.GOOS, "client_arch": runtime.GOARCH,
		"server_memory":   "optional local ps RSS, 100ms sampling; null when unavailable",
		"semantic_method": "fixture predicates, not an LLM judge",
	}
	if paired {
		env["comparison_order"] = "alternating within each fixture across repetitions"
		env["variants"] = variants
	}
	enc := json.NewEncoder(out)
	if err := enc.Encode(env); err != nil {
		return err
	}
	report := runManifest{SchemaVersion: 1, Environment: env, Variants: variants, StartedAt: time.Now().UTC()}
	report.Summary.Kind = "summary"
	client := &http.Client{Timeout: *timeout}
	for repeat := -*warmup; repeat < *n; repeat++ {
		for fi, f := range fixtures {
			measure := func(v variant) measurement {
				m := evaluate(ctx, client, runConfig{
					endpoint: v.Endpoint, model: v.Model, token: v.token, serverPID: v.ServerPID,
					maxTokens: *maxTokens, seed: *seed, timeout: *timeout,
				}, f)
				m.Repetition = repeat
				if repeat >= 0 {
					report.Summary.Evaluations++
					if !m.passed() {
						report.Summary.FailedEvaluations++
					}
				}
				return m
			}
			if !paired {
				m := measure(baseline)
				if repeat >= 0 {
					if err := enc.Encode(m); err != nil {
						return err
					}
					if *manifestPath != "" {
						report.Measurements = append(report.Measurements, m)
					}
				}
				continue
			}
			pair := pairResult{Kind: "pair", Fixture: f.ID, Task: f.Task, Repetition: repeat, Order: "baseline_first"}
			if (repeat+fi)%2 != 0 {
				pair.Order = "candidate_first"
				pair.Candidate, pair.Baseline = measure(candidate), measure(baseline)
			} else {
				pair.Baseline, pair.Candidate = measure(baseline), measure(candidate)
			}
			if repeat < 0 {
				continue
			}
			pair.IdenticalOutput = pair.Baseline.OutputSHA256 != "" && pair.Baseline.OutputSHA256 == pair.Candidate.OutputSHA256
			pair.QualityRegression = pair.Baseline.passed() && pair.Candidate.Conformant && !pair.Candidate.passed()
			report.Summary.Pairs++
			if pair.IdenticalOutput {
				report.Summary.IdenticalOutputs++
			}
			if pair.QualityRegression {
				report.Summary.QualityRegressions++
			}
			if err := enc.Encode(pair); err != nil {
				return err
			}
			if *manifestPath != "" {
				report.Pairs = append(report.Pairs, pair)
			}
		}
	}
	report.FinishedAt = time.Now().UTC()
	if paired {
		if err := enc.Encode(report.Summary); err != nil {
			return err
		}
	}
	if *manifestPath != "" {
		if err := report.write(*manifestPath); err != nil {
			return err
		}
	}
	if report.Summary.FailedEvaluations > 0 {
		return fmt.Errorf("%d measured evaluations failed; see JSONL results", report.Summary.FailedEvaluations)
	}
	return nil
}
