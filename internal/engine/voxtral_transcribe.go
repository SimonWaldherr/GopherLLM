package engine

import (
	"context"
	"fmt"
	"io"
	"strings"
	"time"
)

const (
	voxtralLeftPadTokens  = 32
	voxtralRightPadTokens = 17
)

// TranscribeVoxtralRealtime transcribes 16 kHz mono PCM using a local GGUF.
// Model mappings and weights are owned by this call and released on return.
// Cancellation is checked between encoder frames/layers and decoder steps.
// maxExtraSteps adds optional right-padding tokens (normally zero). Decoding
// always stays within the encoded audio span, matching the reference schedule.
//
// Uses the Metal fast decoder when available (MetalAvailable()), same as
// VoxtralModel/OpenVoxtral's own default; on a non-metal build or without a
// usable GPU this is always false, so behavior there is unchanged. A caller
// that already holds a loaded *VoxtralModel across multiple calls should
// still prefer VoxtralModel.TranscribeOffline, which shares this same
// decode algorithm but also skips the reload this function always pays.
func TranscribeVoxtralRealtime(ctx context.Context, modelPath string, samples []float32, maxExtraSteps int, logw io.Writer) (string, error) {
	// Cheap, load-independent checks first so an invalid request never pays
	// for opening and mapping the (potentially multi-GB) GGUF at all.
	if err := validateVoxtralOfflineInput(ctx, samples, maxExtraSteps); err != nil {
		return "", err
	}
	if logw == nil {
		logw = io.Discard
	}
	mmap, err := OpenMmap(modelPath)
	if err != nil {
		return "", fmt.Errorf("opening model: %w", err)
	}
	defer mmap.Close()
	data := mmap.Bytes()

	gguf, err := ParseGGUF(data)
	if err != nil {
		return "", fmt.Errorf("parsing GGUF: %w", err)
	}

	useMetal := MetalAvailable()
	cfg, w, err := loadVoxtralRealtimeModel(data, gguf, useMetal, logw, mmap.IsMapped())
	defer releaseVoxtralRealtimeWeights(&w)
	if err != nil {
		return "", fmt.Errorf("loading Voxtral Realtime model: %w", err)
	}
	// Expand the encoder's quantized weights to F32 once so blasMatvecBatch
	// can use Accelerate's batched GEMM kernel instead of falling back to the
	// scalar per-row dequant path -- the same preparation OpenVoxtral/
	// VoxtralModel already does; skipping it here made this entry point's
	// encoder several times slower for no benefit.
	if err := prepareVoxtralStreamWeights(ctx, &w); err != nil {
		return "", err
	}

	tok, err := TokenizerFromMetadata(gguf.Metadata)
	if err != nil {
		return "", fmt.Errorf("building tokenizer: %w", err)
	}

	// Read off the already-resolved Tokenizer rather than re-reading
	// "tokenizer.ggml.*" metadata directly: those keys don't exist at all
	// in the "voxtral.tokenizer.*" convention (see
	// voxtralTokenizerFromMetadata), where BOS/EOS instead come from
	// separate voxtral.token.bos/eos fields -- the 1/2 defaults below
	// happen to be numerically right for this checkpoint either way, but
	// reading a key that doesn't exist in that convention is fragile.
	tokenTypes, _ := gguf.Metadata["tokenizer.ggml.token_type"].AsU32Array()
	eosID := int(tok.EOSID)
	bosID := int(tok.BOSID)
	var metalMapping []byte
	if mmap.IsMapped() {
		metalMapping = data
	}

	return decodeVoxtralRealtimeOffline(ctx, cfg, w, tok, tokenTypes, eosID, bosID, samples, maxExtraSteps, !useMetal, logw, metalMapping)
}

// TranscribeVoxtralRealtimeFromSafetensors is TranscribeVoxtralRealtime's
// counterpart for mistralai's official (non-GGUF) release -- see
// LoadVoxtralRealtimeModelFromSafetensors's doc comment for the exact
// directory contents expected. Shares the identical decode algorithm via
// decodeVoxtralRealtimeOffline; only how the config/weights/tokenizer are
// obtained differs.
func TranscribeVoxtralRealtimeFromSafetensors(ctx context.Context, dir string, samples []float32, maxExtraSteps int, logw io.Writer) (string, error) {
	if err := validateVoxtralOfflineInput(ctx, samples, maxExtraSteps); err != nil {
		return "", err
	}
	if logw == nil {
		logw = io.Discard
	}
	useMetal := MetalAvailable()
	cfg, w, tok, err := LoadVoxtralRealtimeModelFromSafetensors(dir, useMetal, logw)
	defer releaseVoxtralRealtimeWeights(&w)
	if err != nil {
		return "", err
	}
	// See the matching comment in TranscribeVoxtralRealtime: without this,
	// the encoder's batched matvecs never get Accelerate's GEMM kernel.
	if err := prepareVoxtralStreamWeights(ctx, &w); err != nil {
		return "", err
	}
	return decodeVoxtralRealtimeOffline(ctx, cfg, w, tok, nil, int(tok.EOSID), int(tok.BOSID), samples, maxExtraSteps, !useMetal, logw)
}

// decodeVoxtralRealtimeOffline runs the offline/batch encode-then-decode
// algorithm shared by TranscribeVoxtralRealtime (which loads its own weights)
// and VoxtralModel.TranscribeOffline (which reuses an already-loaded model).
// Both use the live-session Metal decoder when disableFast is false and the
// build/checkpoint support it; otherwise they use the CPU decoder. Encoding,
// prefill and text assembly are identical.
func decodeVoxtralRealtimeOffline(ctx context.Context, cfg VoxtralRealtimeConfig, w VoxtralRealtimeWeights, tok *Tokenizer, tokenTypes []uint32, eosID, bosID int, samples []float32, maxExtraSteps int, disableFast bool, logw io.Writer, mapping ...[]byte) (string, error) {
	if err := validateVoxtralOfflineInput(ctx, samples, maxExtraSteps); err != nil {
		return "", err
	}
	if logw == nil {
		logw = io.Discard
	}
	if cfg.Mel.SampleRate != 16000 {
		return "", fmt.Errorf("Voxtral requires a 16 kHz frontend, got %d", cfg.Mel.SampleRate)
	}

	// rawAudioLengthPerTok: samples of raw audio one adapter/decoder-aligned
	// embedding covers -- Mel.HopLength samples per mel frame times how many
	// mel frames feed one adapter output (the conv stem's stride-2 layer
	// times the adapter's own downsample factor). Verified equal to the
	// reference's hardcoded RAW_AUDIO_LENGTH_PER_TOK=1280 for this checkpoint
	// (160 * 2 * 4), but derived from metadata here instead of hardcoded so
	// a differently-configured Voxtral Realtime checkpoint still lines up.
	rawAudioLengthPerTok := cfg.Mel.HopLength * 2 * cfg.Projector.DownsampleFactor
	padded := padVoxtralAudioOffline(samples, rawAudioLengthPerTok)
	padded = append(padded, make([]float32, maxExtraSteps*rawAudioLengthPerTok)...)
	fmt.Fprintf(logw, "padded to %d samples (left=%d tokens, right=%d+align tokens worth of silence)\n", len(padded), voxtralLeftPadTokens, voxtralRightPadTokens)

	start := time.Now()
	audioEmbeds, err := EncodeAudioVoxtralRealtimeContext(ctx, cfg, w, padded)
	if err != nil {
		return "", fmt.Errorf("encoding audio: %w", err)
	}
	fmt.Fprintf(logw, "encoded %d audio embedding groups in %s\n", len(audioEmbeds), time.Since(start))

	state, err := NewVoxtralRealtimeDecoderState(cfg, w, cfg.Time.DefaultNumDelayTokens)
	if err != nil {
		return "", fmt.Errorf("creating decoder state: %w", err)
	}
	var fast voxtralFastDecoder
	if !disableFast {
		fast = newVoxtralFastDecoder(cfg, w, state, mapping...)
	}
	if fast != nil {
		defer fast.Close()
	}
	step := func(fused []float32, pos int, generate bool) (int, error) {
		if fast != nil {
			return fast.Step(fused, pos, generate)
		}
		logits, err := forwardVoxtralRealtimeDecoderStep(cfg, w, state, fused, pos, generate)
		if err != nil {
			return 0, err
		}
		if !generate {
			return 0, nil
		}
		return voxtralArgmax(logits), nil
	}

	padID := cfg.StreamingPadTokenID

	// Prefill: BOS followed by (voxtralLeftPadTokens + DefaultNumDelayTokens) pad
	// tokens, each teacher-forced against the correspondingly early
	// (silence-derived, thanks to the left padding above) audio embedding --
	// see this file's doc comment. Only the LAST prefill position's logits
	// matter; every one before it just needs to run for its K/V side effect.
	promptIDs := make([]int, 1+voxtralLeftPadTokens+cfg.Time.DefaultNumDelayTokens)
	promptIDs[0] = bosID
	for i := 1; i < len(promptIDs); i++ {
		promptIDs[i] = padID
	}
	L := len(promptIDs)
	if L > len(audioEmbeds) {
		return "", fmt.Errorf("audio too short: need at least %d adapter frames for the prefill alone, got %d (try a longer clip)", L, len(audioEmbeds))
	}

	decodeStart := time.Now()
	var prevToken int
	first := 0
	// The initial tokens are known. Batch their KV updates on eligible Metal
	// decoders and leave the final prompt position to select the first token.
	if prefix, ok := fast.(interface {
		prefillPrefix(context.Context, []float32, int) (bool, error)
	}); ok && L >= 3 && L <= 64 {
		dim := cfg.Decoder.HiddenSize
		input := make([]float32, (L-1)*dim)
		for pos, token := range promptIDs[:L-1] {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			row := input[pos*dim : (pos+1)*dim : (pos+1)*dim]
			if err := embedVoxtralRealtimeTokenInto(cfg, w, token, &row); err != nil {
				return "", fmt.Errorf("prefill pos %d: embedding token %d: %w", pos, token, err)
			}
			addInPlace(row, audioEmbeds[pos])
		}
		batched, err := prefix.prefillPrefix(ctx, input, L-1)
		if err != nil {
			return "", err
		}
		if batched {
			first = L - 1
		}
	}
	// RowInto replaces the entire token row on each call. Fuse audio into this
	// owned request scratch; CPU and Metal steps consume the input before return.
	var fused []float32
	for pos := first; pos < L; pos++ {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if err := embedVoxtralRealtimeTokenInto(cfg, w, promptIDs[pos], &fused); err != nil {
			return "", fmt.Errorf("prefill pos %d: embedding token %d: %w", pos, promptIDs[pos], err)
		}
		for i := range fused {
			fused[i] += audioEmbeds[pos][i]
		}
		next, err := step(fused, pos, pos == L-1)
		if err != nil {
			return "", fmt.Errorf("prefill pos %d: decoder step: %w", pos, err)
		}
		if pos == L-1 {
			prevToken = next
		}
	}
	if logw != io.Discard {
		fmt.Fprintf(logw, "prefill done (%d positions), first generated token=%d %q\n", L, prevToken, tok.DecodeToken(uint32(prevToken)))
	}

	var out strings.Builder
	if prevToken != padID && prevToken != eosID {
		out.WriteString(voxtralTranscriptPiece(tok, tokenTypes, prevToken))
	}

	totalSteps := len(audioEmbeds)
	for pos := L; pos < totalSteps && prevToken != eosID; pos++ {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		ae := audioEmbeds[pos]
		if err := embedVoxtralRealtimeTokenInto(cfg, w, prevToken, &fused); err != nil {
			return "", fmt.Errorf("pos %d: embedding token %d: %w", pos, prevToken, err)
		}
		for i := range fused {
			fused[i] += ae[i]
		}

		next, err := step(fused, pos, true)
		if err != nil {
			return "", fmt.Errorf("pos %d: decoder step: %w", pos, err)
		}
		if logw != io.Discard {
			fmt.Fprintf(logw, "pos=%d token=%d %q\n", pos, next, tok.DecodeToken(uint32(next)))
		}
		if next == eosID {
			break
		}
		if next != padID {
			out.WriteString(voxtralTranscriptPiece(tok, tokenTypes, next))
		}
		prevToken = next
	}
	fmt.Fprintf(logw, "decoded in %s\n", time.Since(decodeStart))

	return strings.TrimSpace(out.String()), nil
}

// padVoxtralAudioOffline mirrors mistral_common's AudioEncoder.pad for
// offline (whole-clip, non-live) transcription: zero-pad
// voxtralLeftPadTokens*rawAudioLengthPerTok samples on the left, and
// (alignment remainder + voxtralRightPadTokens*rawAudioLengthPerTok) samples on
// the right so every adapter output frame is a complete, fully-covered
// group (see voxtral_realtime_audio.go's projectAudioVoxtralRealtime, which
// silently drops a ragged trailing group otherwise).
func padVoxtralAudioOffline(samples []float32, rawAudioLengthPerTok int) []float32 {
	leftPad := voxtralLeftPadTokens * rawAudioLengthPerTok
	alignPad := (rawAudioLengthPerTok - len(samples)%rawAudioLengthPerTok) % rawAudioLengthPerTok
	rightPad := alignPad + voxtralRightPadTokens*rawAudioLengthPerTok

	out := make([]float32, leftPad+len(samples)+rightPad)
	copy(out[leftPad:], samples)
	return out
}

func voxtralArgmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// Control markers (notably STREAMING_WORD) drive alignment but are not text.
// Decode byte pieces before concatenation so UTF-8 characters split across
// multiple tokens remain intact in the final string.
func voxtralTranscriptPiece(tok *Tokenizer, tokenTypes []uint32, id int) string {
	if id < 0 || id >= len(tok.Vocab) {
		return ""
	}
	if id < len(tokenTypes) && (tokenTypes[id] == 3 || tokenTypes[id] == 5) {
		return ""
	}
	switch tok.Vocab[id] {
	case "[STREAMING_PAD]", "[STREAMING_WORD]", "<s>", "</s>":
		return ""
	}
	return tok.DecodeToken(uint32(id))
}
