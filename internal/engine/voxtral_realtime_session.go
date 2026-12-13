package engine

import (
	"context"
	"fmt"
	"io"
	"strings"
	"sync"
	"unicode/utf8"
)

// VoxtralRealtimeSession keeps one Voxtral GGUF mapped while a microphone is
// active. Audio may be appended in small chunks; model weights are never
// reloaded between chunks. Frontend, encoder and decoder state persist so
// only new frames and tokens are evaluated on each Push.
type VoxtralRealtimeSession struct {
	mu           sync.Mutex
	owner        *VoxtralModel
	disableFast  bool
	mmap         *MmapFile
	metalMapping []byte
	cfg          VoxtralRealtimeConfig
	weights      VoxtralRealtimeWeights
	tokenizer    *Tokenizer
	tokenTypes   []uint32
	eosID, bosID int
	audio        *voxtralStreamAudio
	decoder      *VoxtralRealtimeDecoderState
	fast         voxtralFastDecoder
	embedding    []float32 // token + audio input; both decoder paths consume it synchronously
	prev, pos    int
	text         strings.Builder
	pendingUTF8  string
	finished     bool
	closed       bool
}

type voxtralFastDecoder interface {
	Step(input []float32, pos int, generate bool) (int, error)
	prefillPrefix(context.Context, []float32, int) (bool, error)
	Close()
}

// NewVoxtralRealtimeSession loads a local Voxtral Realtime GGUF once for a
// live transcription session. Call Close when microphone capture ends.
func NewVoxtralRealtimeSession(modelPath string, logw io.Writer) (*VoxtralRealtimeSession, error) {
	return NewVoxtralRealtimeSessionContext(context.Background(), modelPath, logw)
}

// NewVoxtralRealtimeSessionContext prepares the fixed silence prefix before
// microphone capture begins. Loading, warmup and subsequent pushes can cancel.
func NewVoxtralRealtimeSessionContext(ctx context.Context, modelPath string, logw io.Writer) (*VoxtralRealtimeSession, error) {
	model, err := OpenVoxtral(ctx, modelPath, WithVoxtralLogWriter(logw))
	if err != nil {
		return nil, err
	}
	session, err := model.newSession(ctx, nil) // No subsequent recording can reuse the prefix.
	// The convenience constructor transfers ownership to the session. Model
	// Close defers unmapping until that session is closed.
	_ = model.Close()
	return session, err
}

func (s *VoxtralRealtimeSession) encodeChunk(ctx context.Context, pcm []float32, final bool, prefix *voxtralSilencePrefix) ([][]float32, error) {
	if s.audio != nil {
		return s.audio.push(ctx, s.weights, pcm, final)
	}
	var err error
	s.decoder, err = NewVoxtralRealtimeDecoderState(s.cfg, s.weights, s.cfg.Time.DefaultNumDelayTokens)
	if err != nil {
		return nil, err
	}
	if !s.disableFast {
		s.fast = newVoxtralFastDecoder(s.cfg, s.weights, s.decoder, s.metalMapping)
	}

	// Only NewSession supplies a cache, under its exclusive reservation.
	if prefix != nil && prefix.audio != nil {
		s.audio = prefix.audio.cloneHistory()
		return prefix.embeds, nil
	}
	s.audio, err = newVoxtralStreamAudio(s.cfg)
	if err != nil {
		return nil, err
	}
	embeds, err := s.audio.push(ctx, s.weights, pcm, final)
	if err == nil && prefix != nil && s.audio.encoder.cacheFitsPrefixBudget() {
		*prefix = voxtralSilencePrefix{audio: s.audio.cloneHistory(), embeds: embeds}
	}
	return embeds, err
}

// Push adds 16 kHz mono PCM and returns the accumulated transcript. final
// flushes the delayed final words and may be called with no new samples.
// Calls are serial. After an inference error the session must be closed.
func (s *VoxtralRealtimeSession) Push(ctx context.Context, pcm []float32, final bool) (string, error) {
	return s.push(ctx, pcm, final, nil)
}

func (s *VoxtralRealtimeSession) push(ctx context.Context, pcm []float32, final bool, prefix *voxtralSilencePrefix) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.finished {
		return "", ErrVoxtralSessionClosed
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if err := validateAudioSamples(pcm); err != nil {
		return "", err
	}
	embeds, err := s.encodeChunk(ctx, pcm, final, prefix)
	if err != nil {
		s.finished = true
		return "", err
	}
	promptLen := 1 + voxtralLeftPadTokens + s.cfg.Time.DefaultNumDelayTokens
	// Warming a new session produces most of the fixed prompt from silence.
	// The position that predicts the first transcript token still runs as a step.
	if s.pos == 0 && promptLen > 2 {
		prefilled, err := s.prefillSilence(ctx, prefix, embeds[:min(len(embeds), promptLen-1)])
		if err != nil {
			s.finished = true
			return "", err
		}
		if err := ctx.Err(); err != nil {
			s.finished = true
			return "", err
		}
		s.pos = prefilled
		embeds = embeds[prefilled:]
	}
	for _, audio := range embeds {
		token := s.prev
		if s.pos == 0 {
			token = s.bosID
		} else if s.pos < promptLen {
			token = s.cfg.StreamingPadTokenID
		}
		next, err := s.step(ctx, audio, token, s.pos, s.pos >= promptLen-1)
		if err != nil {
			s.finished = true
			return "", err
		}
		s.pos++
		if s.pos < promptLen {
			continue
		}
		s.prev = next
		if s.prev == s.eosID {
			// A live stream has no file boundary. Keep advancing alignment with
			// silence/pad rather than freezing forever at the first EOS.
			s.prev = s.cfg.StreamingPadTokenID
			continue
		}
		s.pendingUTF8 += voxtralTranscriptPiece(s.tokenizer, s.tokenTypes, s.prev)
		for len(s.pendingUTF8) > 0 && utf8.FullRuneInString(s.pendingUTF8) {
			r, n := utf8.DecodeRuneInString(s.pendingUTF8)
			s.text.WriteRune(r)
			s.pendingUTF8 = s.pendingUTF8[n:]
		}
	}
	s.finished = final
	return strings.TrimSpace(s.text.String()), nil
}

type voxtralPrefixCache interface {
	snapshotPrefix() *voxtralDecoderPrefix
	restorePrefix(*voxtralDecoderPrefix) bool
}

func (s *VoxtralRealtimeSession) prefillSilence(ctx context.Context, prefix *voxtralSilencePrefix, audio [][]float32) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	cache, ok := s.fast.(voxtralPrefixCache)
	reusable := ok && prefix != nil && prefix.audio != nil
	if reusable && prefix.decoder != nil && prefix.decoder.steps == len(audio) && cache.restorePrefix(prefix.decoder) {
		return len(audio), nil
	}
	count, err := prefillVoxtralKnownPrefix(ctx, s.fast, s.cfg, s.weights, s.bosID, audio)
	if reusable && err == nil && count > 0 {
		prefix.decoder = cache.snapshotPrefix()
	}
	return count, err
}

// Prefill a fresh fast decoder with the known BOS/pad positions. Returning
// zero means the caller should run its usual serial steps from position zero.
func prefillVoxtralKnownPrefix(ctx context.Context, fast voxtralFastDecoder, cfg VoxtralRealtimeConfig, w VoxtralRealtimeWeights, bosID int, audio [][]float32) (int, error) {
	count := len(audio)
	if fast == nil || count < 2 || count >= 64 {
		return 0, nil
	}
	dim := cfg.Decoder.HiddenSize
	input := make([]float32, count*dim)
	for pos, embed := range audio {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		token := cfg.StreamingPadTokenID
		if pos == 0 {
			token = bosID
		}
		row := input[pos*dim : (pos+1)*dim : (pos+1)*dim]
		if err := embedVoxtralRealtimeTokenInto(cfg, w, token, &row); err != nil {
			return 0, fmt.Errorf("prefill pos %d: embedding token %d: %w", pos, token, err)
		}
		addInPlace(row, embed)
	}
	ok, err := fast.prefillPrefix(ctx, input, count)
	if err != nil || !ok {
		return 0, err
	}
	return count, nil
}

func (s *VoxtralRealtimeSession) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	if s.fast != nil {
		s.fast.Close()
		s.fast = nil
	}
	if s.owner == nil {
		releaseVoxtralRealtimeWeights(&s.weights)
	}
	s.weights = VoxtralRealtimeWeights{}
	s.audio = nil
	s.decoder = nil
	s.embedding = nil
	s.metalMapping = nil
	s.tokenizer = nil
	s.tokenTypes = nil
	s.text.Reset()
	s.pendingUTF8 = ""
	if s.owner != nil {
		owner := s.owner
		s.owner = nil
		return owner.releaseSession()
	}
	if s.mmap != nil {
		mmap := s.mmap
		s.mmap = nil
		return mmap.Close()
	}
	return nil
}

func (s *VoxtralRealtimeSession) step(ctx context.Context, audio []float32, token, pos int, generate bool) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if err := embedVoxtralRealtimeTokenInto(s.cfg, s.weights, token, &s.embedding); err != nil {
		return 0, err
	}
	for i := range s.embedding {
		s.embedding[i] += audio[i]
	}
	if s.fast != nil {
		return s.fast.Step(s.embedding, pos, generate)
	}
	logits, err := forwardVoxtralRealtimeDecoderStep(s.cfg, s.weights, s.decoder, s.embedding, pos, generate)
	if err != nil {
		return 0, err
	}
	if !generate {
		return 0, nil
	}
	return voxtralArgmax(logits), nil
}
