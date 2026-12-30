package engine

import (
	"context"
	"fmt"
	"math"
	"slices"
)

// voxtralStreamAudio retains STFT overlap, causal convolution tails and the
// encoder's sliding attention window. Every sample/frame is evaluated once.
type voxtralStreamAudio struct {
	cfg           VoxtralRealtimeConfig
	dft           voxtralDFTTables
	samples       []float32
	total, frames int
	conv          [2]voxtralStreamConv
	encoder       voxtralEncoderState
	residual      [][]float32
	melTask       speechMelTask
	melRows       voxtralAudioMatrix
	projector     voxtralProjectorScratch
}

// The only input to NewSession's first push is the fixed left padding.
// Keep just its causal history and adapter output, never recording data or
// the encoder workspace. The active session has exclusive use of the model.
type voxtralSilencePrefix struct {
	audio   *voxtralStreamAudio
	embeds  [][]float32
	decoder *voxtralDecoderPrefix
}

// A snapshot contains only the K/V rows for BOS and known padding tokens.
// It never holds Metal buffers or a reference to the session that produced it.
type voxtralDecoderPrefix struct {
	steps, width int
	k, v         [][]float32
}

// Cap the extra model-owned K/V copy independently of session scratch.
func (s *voxtralEncoderState) cacheFitsPrefixBudget() bool {
	const maxFloats = (64 << 20) / 4
	total := 0
	for i := range s.kHead {
		total += len(s.kHead[i]) + len(s.vHead[i])
		if total > maxFloats {
			return false
		}
	}
	return true
}

func (s *voxtralStreamAudio) cloneHistory() *voxtralStreamAudio {
	a := &voxtralStreamAudio{
		cfg: s.cfg, dft: s.dft, total: s.total, frames: s.frames,
		samples: slices.Clone(s.samples), residual: cloneVoxtralAudioTail(s.residual),
	}
	for i, c := range s.conv {
		a.conv[i] = voxtralStreamConv{initialized: c.initialized, rows: cloneVoxtralAudioTail(c.rows)}
	}
	e := &s.encoder
	a.encoder = voxtralEncoderState{
		pos: e.pos, stride: e.stride, cacheStart: e.cacheStart,
		kHead: cloneVoxtralAudioTail(e.kHead), vHead: cloneVoxtralAudioTail(e.vHead),
	}
	return a
}

// Reuse normal streaming batches without pinning a full recording after a
// large push. Returned embeddings and compact tails own independent storage.
const voxtralStreamSlabFloats = (1 << 20) / 4

func voxtralStreamRows(scratch *voxtralAudioMatrix, rows, cols int) [][]float32 {
	if cols > 0 && rows <= voxtralStreamSlabFloats/cols {
		return scratch.resize(rows, cols)
	}
	return audioMatrixRows(rows, cols)
}

func newVoxtralStreamAudio(cfg VoxtralRealtimeConfig) (*voxtralStreamAudio, error) {
	m := cfg.Mel
	if m.NFFT <= 0 || m.NFFT != m.WinLength || m.HopLength <= 0 || m.HopLength > m.NFFT || !m.Center || cfg.Projector.DownsampleFactor <= 0 || cfg.Encoder.SlidingWindow <= 0 {
		return nil, fmt.Errorf("unsupported Voxtral streaming frontend or attention window")
	}
	raw := m.HopLength * 2 * cfg.Projector.DownsampleFactor
	left := voxtralLeftPadTokens * raw
	return &voxtralStreamAudio{cfg: cfg, dft: cachedSpeechDFT(m.NFFT), samples: make([]float32, left+m.NFFT/2), total: left}, nil
}

func (s *voxtralStreamAudio) push(ctx context.Context, w VoxtralRealtimeWeights, pcm []float32, final bool) ([][]float32, error) {
	m := s.cfg.Mel
	s.samples = append(s.samples, pcm...)
	s.total += len(pcm)
	if final {
		raw := m.HopLength * 2 * s.cfg.Projector.DownsampleFactor
		padding := (raw-s.total%raw)%raw + voxtralRightPadTokens*raw
		s.samples = append(s.samples, make([]float32, padding+m.NFFT/2)...)
		s.total += padding
	}
	count := 0
	if len(s.samples) >= m.NFFT {
		count = (len(s.samples)-m.NFFT)/m.HopLength + 1
	}
	if final {
		count = min(count, s.total/m.HopLength-s.frames)
	} // drop final STFT frame
	if count <= 0 {
		return nil, nil
	}
	rows := voxtralStreamRows(&s.melRows, count, m.NumMels)
	s.melTask = speechMelTask{ctx: ctx, dft: s.dft, samples: s.samples, window: w.MelWindow,
		filterbank: w.MelFilterbank, frames: count, hop: m.HopLength, preEmphasis: m.PreEmphasis,
		mel: rows[0][:count*m.NumMels], rowMajor: true, scratch: s.melTask.scratch}
	if err := s.melTask.run(); err != nil {
		return nil, err
	}
	for _, row := range rows {
		for c, v := range row {
			log := float32(math.Log10(float64(max(v, 1e-10))))
			row[c] = (max(log, m.GlobalLogMelMax-8) + 4) / 4
		}
	}
	used := count * m.HopLength
	remaining := s.samples[used:]
	if cap(s.samples) > voxtralStreamSlabFloats {
		s.samples = append([]float32(nil), remaining...)
	} else {
		copy(s.samples, remaining)
		s.samples = s.samples[:len(remaining)]
	}
	s.frames += count
	var err error
	for i := range s.conv {
		rows, err = s.conv[i].push(ctx, w.Encoder.Conv[i], rows)
		if err != nil {
			return nil, err
		}
	}
	if len(rows) == 0 {
		return nil, nil
	}
	// This push borrows the convolution output for the encoder's residual
	// stream. The projector and compact tail must finish using it here.
	encoded, err := forwardVoxtralEncoderRowsChunk(ctx, s.cfg, w, rows, &s.encoder)
	if err != nil {
		return nil, err
	}
	var local [64][]float32
	all := append(append(local[:0], s.residual...), encoded...)
	ds := s.cfg.Projector.DownsampleFactor
	usable := len(all) / ds * ds
	// Complete groups can still reference the old residual. Project them
	// before overwriting that storage with the next incomplete group.
	var projected [][]float32
	if usable > 0 {
		projected, err = s.projector.project(s.cfg, w, all[:usable])
		if err != nil {
			return nil, err
		}
	}
	s.residual = copyVoxtralAudioTail(s.residual, all[usable:])
	return projected, nil
}

type voxtralStreamConv struct {
	initialized bool
	rows        [][]float32
	patches     voxtralAudioMatrix
	output      voxtralAudioMatrix
}

func cloneVoxtralAudioTail(rows [][]float32) [][]float32 {
	return copyVoxtralAudioTail(nil, rows)
}

// Keep exactly the surviving rows in session-owned storage. For steady
// chunk sizes the shape is usually unchanged. The source may start with
// a suffix of the previous tail, so copy rows from front to back.
func copyVoxtralAudioTail(dst, rows [][]float32) [][]float32 {
	if len(rows) == 0 {
		return nil
	}
	if len(dst) != len(rows) || len(dst[0]) != len(rows[0]) {
		dst = audioMatrixRows(len(rows), len(rows[0]))
	}
	for i := range rows {
		copy(dst[i], rows[i])
	}
	return dst
}

// Stride alignment is carried across calls: no right padding is inserted at
// chunk boundaries, including when a chunk ends with an odd mel-frame count.
// The returned rows are valid until the next call on the same convolution.
func (s *voxtralStreamConv) push(ctx context.Context, w VoxtralRealtimeEncoderConv, rows [][]float32) ([][]float32, error) {
	if w.Kernel < w.Stride || w.Stride <= 0 {
		return nil, fmt.Errorf("unsupported streaming convolution")
	}
	if !s.initialized {
		s.rows = audioMatrixRows(w.Kernel-w.Stride, w.In)
		s.initialized = true
	}
	var local [64][]float32
	all := append(append(local[:0], s.rows...), rows...)
	n := 0
	if len(all) >= w.Kernel {
		n = (len(all)-w.Kernel)/w.Stride + 1
	}
	out := voxtralStreamRows(&s.output, n, w.Out)
	width := w.In * w.Kernel
	patches := voxtralStreamRows(&s.patches, n, width)
	for t, patch := range patches {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		window := all[t*w.Stride : t*w.Stride+w.Kernel]
		if len(window) == 3 {
			first, middle, last := window[0][:w.In], window[1][:w.In], window[2][:w.In]
			for c := range w.In {
				patch[c*3], patch[c*3+1], patch[c*3+2] = first[c], middle[c], last[c]
			}
			continue
		}
		for c := range w.In {
			for k, row := range window {
				patch[c*w.Kernel+k] = row[c]
			}
		}
	}
	blasMatvecBatch(Weight{F32: w.Weight, Rows: w.Out, Cols: width}, patches, out)
	for t := range n {
		for o := range w.Out {
			v := out[t][o]
			if o < len(w.Bias) {
				v += w.Bias[o]
			}
			out[t][o] = geluTanh(v)
		}
	}
	s.rows = copyVoxtralAudioTail(s.rows, all[n*w.Stride:])
	return out, nil
}
