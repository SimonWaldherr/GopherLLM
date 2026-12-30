package server

import (
	"net/http"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/internal/tokenizer"
)

func tokenizeHandler(state *runnerState) http.HandlerFunc {
	return func(w http.ResponseWriter, req *http.Request) {
		ensureRequestID(w, req)
		var body struct {
			Model string  `json:"model"`
			Text  *string `json:"text"`
		}
		if !decodeAPIRequest(w, req, &body) {
			return
		}
		if body.Text == nil {
			writeAPIError(w, 400, "invalid_input", "text", "text is required")
			return
		}

		// Hold the active model through encoding, then release it before
		// writing a potentially large response to a slow client.
		var response struct {
			Model string `json:"model"`
			tokenizer.Inspection
		}
		var inspectErr error
		if err := state.withRunnerContext(req.Context(), func(r *gopherllm.Runner) {
			response.Model = modelID(r)
			if r != nil && (body.Model == "" || body.Model == response.Model) {
				response.Inspection, inspectErr = tokenizer.Inspect(r.Tokenizer(), *body.Text)
			}
		}); err != nil {
			inferenceAPIError(w, err)
			return
		}
		if !validateModel(w, body.Model, response.Model) {
			return
		}
		if inspectErr != nil {
			writeAPIError(w, 400, "invalid_input", "text", inspectErr.Error())
			return
		}
		if err := req.Context().Err(); err != nil {
			inferenceAPIError(w, err)
			return
		}
		writeJSON(w, response)
	}
}
