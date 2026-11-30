package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/huggingface"
)

func runTimestral(ctx context.Context, args []string, stdin io.Reader, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("timestral", flag.ContinueOnError)
	flags.SetOutput(stderr)
	flags.Usage = func() {
		fmt.Fprintln(stderr, "Usage: gopherllm timestral --model <dir|hf:owner/repo[@revision]> [--input <file|->]")
		flags.PrintDefaults()
	}
	modelRef := flags.String("model", "", "local Timestral checkpoint directory or explicit Hugging Face reference")
	input := flags.String("input", "-", "forecast request as JSON (file or stdin)")
	offline := flags.Bool("hf-offline", false, "use the Hugging Face cache without network access")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *modelRef == "" || flags.NArg() != 0 {
		return errors.New("timestral requires --model and accepts input through --input or stdin")
	}

	reader := stdin
	if *input != "-" {
		file, err := os.Open(*input)
		if err != nil {
			return err
		}
		defer file.Close()
		reader = file
	}
	request, err := decodeTimestralRequest(reader)
	if err != nil {
		return err
	}
	dir := *modelRef
	if strings.HasPrefix(dir, "hf:") {
		files, err := huggingface.DownloadFiles(ctx, dir, []string{"config.json", "model.safetensors"}, stderr, huggingface.Options{Offline: *offline})
		if err != nil {
			return err
		}
		dir = filepath.Dir(files[0])
	}
	forecaster, err := gopherllm.OpenTimestral(dir)
	if err != nil {
		return err
	}
	result, err := forecaster.Forecast(ctx, request)
	if err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(result)
}

func decodeTimestralRequest(reader io.Reader) (gopherllm.TimestralRequest, error) {
	var input struct {
		Context                    [][]*float32 `json:"context"`
		ObservationMask            [][]bool     `json:"observation_mask"`
		PredictionLength           int          `json:"prediction_length"`
		PastCovariates             [][]*float32 `json:"past_covariates"`
		KnownCovariates            [][]*float32 `json:"known_covariates"`
		CategoricalPastCovariates  [][]*float64 `json:"categorical_past_covariates"`
		CategoricalKnownCovariates [][]*float64 `json:"categorical_known_covariates"`
	}
	decoder := json.NewDecoder(reader)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&input); err != nil {
		return gopherllm.TimestralRequest{}, fmt.Errorf("decode Timestral request: %w", err)
	}
	if err := decoder.Decode(new(json.RawMessage)); err != io.EOF {
		if err == nil {
			err = errors.New("multiple JSON values")
		}
		return gopherllm.TimestralRequest{}, fmt.Errorf("decode Timestral request: %w", err)
	}
	if len(input.Context) == 0 || input.PredictionLength <= 0 {
		return gopherllm.TimestralRequest{}, errors.New("Timestral requires context and a positive prediction_length")
	}
	return gopherllm.TimestralRequest{
		Context:                    nullableTimestralRows(input.Context),
		ObservationMask:            input.ObservationMask,
		PredictionLength:           input.PredictionLength,
		PastCovariates:             nullableTimestralRows(input.PastCovariates),
		KnownCovariates:            nullableTimestralRows(input.KnownCovariates),
		CategoricalPastCovariates:  nullableTimestralRows(input.CategoricalPastCovariates),
		CategoricalKnownCovariates: nullableTimestralRows(input.CategoricalKnownCovariates),
	}, nil
}

func nullableTimestralRows[T float32 | float64](input [][]*T) [][]T {
	if input == nil {
		return nil
	}
	rows := make([][]T, len(input))
	for i, values := range input {
		row := make([]T, len(values))
		for j, v := range values {
			if v == nil {
				row[j] = T(math.NaN())
			} else {
				row[j] = *v
			}
		}
		rows[i] = row
	}
	return rows
}
