package engine

import (
	"context"
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

func TestWhisperRejectsUnsupportedCheckpoints(t *testing.T) {
	header := []uint32{0x67676d6c, 51865, 1500, 512, 8, 6, 448, 512, 8, 6, 80, 1}
	for _, tc := range []struct {
		name string
		edit func([]byte) []byte
		want string
	}{
		{"wrong magic", func(b []byte) []byte { b[0] = 0; return b }, "legacy GGML"},
		{"short header", func(b []byte) []byte { return b[:16] }, "truncated"},
		{"quantized", func(b []byte) []byte { b[44] = 2; return b }, "precision"},
		{"wrong heads", func(b []byte) []byte { b[16] = 0; return b }, "dimensions"},
		{"missing filters", func(b []byte) []byte { return b }, "filterbank"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := binary.LittleEndian.AppendUint32(nil, header[0])
			for _, v := range header[1:] {
				data = binary.LittleEndian.AppendUint32(data, v)
			}
			if m, err := parseWhisper(context.Background(), tc.edit(data)); m != nil || err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("model=%v, error=%v, want %q", m, err, tc.want)
			}
		})
	}
}

func TestWhisperAttentionUsesAllSuppliedKeys(t *testing.T) {
	q := audioMatrixRows(1, 4)
	copy(q[0], []float32{1, 1, 0, 1})
	key := []float32{1, 0, 1, 0, 0, 2, 0, 1}
	value := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	out := audioMatrixRows(1, 4)
	var scores []float32
	// Repeat with the same workspace to catch stale accumulators.
	for range 2 {
		whisperAttendInto(t.Context(), q, key, value, 2, out, &scores)
	}
	got := out[0]
	p := float32(1 / (1 + math.Exp(-1/math.Sqrt2)))
	want := []float32{1 + 4*p, 2 + 4*p, 3 + 4*p, 4 + 4*p}
	for i, v := range got {
		if math.Abs(float64(v-want[i])) > 1e-6 {
			t.Fatalf("attention[%d]=%g, want %g", i, v, want[i])
		}
	}
}

func TestWhisperMelMatchesFullPaddedClip(t *testing.T) {
	setPerformanceThreads(t, 4)
	const nfft, hop, frames, mels = 400, 160, whisperMaxSamples / 160, 80
	filterbank := Weight{Cols: nfft/2 + 1, F32: make([]float32, mels*(nfft/2+1))}
	for i := range filterbank.F32 {
		filterbank.F32[i] = float32((i*19)%31) / 64
	}
	m := WhisperModel{mels: mels, filterbank: filterbank}
	for _, tc := range []struct {
		name    string
		samples int
	}{
		{"short as one sample", 1},
		{"last sample at hop boundary", 120},
		{"last sample after hop boundary", 121},
		{"right reflection", whisperMaxSamples},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pcm := make([]float32, tc.samples)
			for i := range pcm {
				pcm[i] = float32((i*137)%311-155) / 512
			}
			got, err := m.whisperMel(t.Context(), pcm)
			if err != nil {
				t.Fatal(err)
			}
			// Use the full featurization, including the zero-padded tail, as
			// a reference for the shorter time-major computation.
			padded := make([]float32, whisperMaxSamples+nfft)
			copy(padded[nfft/2:], pcm)
			for i := range nfft / 2 {
				padded[i] = padded[nfft-i]
				padded[len(padded)-1-i] = padded[len(padded)-nfft+i-1]
			}
			want := make([]float32, frames*mels)
			task := speechMelTask{ctx: t.Context(), dft: cachedSpeechDFT(nfft), samples: padded,
				window: voxtralPeriodicHannWindow(nfft), filterbank: filterbank, mel: want, frames: frames, hop: hop}
			if err := task.run(); err != nil {
				t.Fatal(err)
			}
			peak := float32(-10)
			for i, v := range want {
				want[i] = float32(math.Log10(float64(max(v, 1e-10))))
				peak = max(peak, want[i])
			}
			for frame, row := range got.rows {
				for mel, value := range row {
					expected := (max(want[mel*frames+frame], peak-8) + 4) / 4
					if math.Float32bits(value) != math.Float32bits(expected) {
						t.Fatalf("frame %d mel %d: %g, want %g", frame, mel, value, expected)
					}
				}
			}
		})
	}
}

func TestWhisperStemMatchesFullConvolution(t *testing.T) {
	setPerformanceThreads(t, 4)
	const frames, mels, width = 145, 80, 64
	linear := func(in, out int) whisperLinear {
		w := Weight{Rows: out, Cols: in, F32: make([]float32, out*in)}
		for i := range w.F32 {
			w.F32[i] = float32((i*97)%41-20) / 64
		}
		return whisperLinear{weight: w, bias: make([]float32, out)}
	}
	conv1, conv2 := linear(3*mels, width), linear(3*width, width)
	for _, active := range []int{1, 38, 39, frames - 2, frames} {
		x := audioMatrixRows(frames, mels)
		for row, values := range x {
			for col := range values {
				values[col] = float32((min(row, active)*23+col*13)%127-63) / 128
			}
		}
		full := whisperFrames{rows: x}.convolve(conv1, 1)
		want := (whisperFrames{rows: full.rows}).convolve(conv2, 2).rows
		got := (whisperFrames{rows: x, repeatedFrom: active, repeatedTo: frames}).
			convolve(conv1, 1).convolve(conv2, 2).rows
		for frame, values := range want {
			for col, v := range values {
				if math.Float32bits(got[frame][col]) != math.Float32bits(v) {
					t.Fatalf("%d active frames, row %d column %d: %g, want %g", active, frame, col, got[frame][col], v)
				}
			}
		}
	}
}

func TestWhisperLanguageTokens(t *testing.T) {
	m := WhisperModel{vocab: 51865, start: 50258, languages: 99}
	for lang, want := range map[string]int{"auto": -1, "de": 50261, "en": 50259, "su": 50357} {
		id, err := m.whisperLanguage(lang)
		if id != want || err != nil {
			t.Fatalf("%s maps to %d (%v), want %d", lang, id, err, want)
		}
	}
	if _, err := m.whisperLanguage("yue"); err == nil {
		t.Fatal("accepted v3-only language in a v2 vocabulary")
	}
}
