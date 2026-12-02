// Package audioinput decodes audio for the transcription commands.
package audioinput

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"

	"github.com/SimonWaldherr/GopherLLM/internal/wav"
)

// Load16kMono reads a PCM16 or IEEE float32 WAV file, averages its channels,
// and resamples to 16 kHz using linear interpolation.
func Load16kMono(path string) ([]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("opening audio file: %w", err)
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("reading WAV size: %w", err)
	}
	info, err := wav.Inspect(f, st.Size())
	if err != nil {
		return nil, fmt.Errorf("provide a PCM16 or IEEE float32 WAV file (%w)", err)
	}
	if info.SampleRate == 0 || info.Channels == 0 || info.BitsPerSample == 0 {
		return nil, fmt.Errorf("WAV file missing fmt/data chunks")
	}
	if !info.PCM() {
		return nil, fmt.Errorf("unsupported WAV format (audioFormat=%d bitsPerSample=%d). Convert the input to PCM16 or IEEE float32 WAV", info.Encoding, info.BitsPerSample)
	}
	mono, err := info.ReadMono(f)
	if err != nil {
		return nil, err
	}

	return linearResample(mono, int(info.SampleRate), 16000), nil
}

func linearResample(in []float32, fromRate, toRate int) []float32 {
	if fromRate == toRate || len(in) == 0 {
		return in
	}
	ratio := float64(fromRate) / float64(toRate)
	outLen := int(float64(len(in)) / ratio)
	out := make([]float32, outLen)
	for i := range out {
		srcPos := float64(i) * ratio
		i0 := int(srcPos)
		frac := float32(srcPos - float64(i0))
		if i0+1 < len(in) {
			out[i] = in[i0]*(1-frac) + in[i0+1]*frac
		} else if i0 < len(in) {
			out[i] = in[i0]
		}
	}
	return out
}

// Decode16kMonoWAV validates and decodes one bounded 16 kHz mono PCM WAV.
func Decode16kMonoWAV(raw []byte, maxSeconds int) ([]float32, error) {
	info, err := inspect16kMonoWAV(raw, maxSeconds)
	if err != nil {
		return nil, err
	}
	return wav.DecodeMono(raw[info.DataOffset:info.DataOffset+info.DataSize], info.Format)
}

// CheckPCM16WAV validates an already converted Whisper input without decoding samples.
func CheckPCM16WAV(raw []byte, maxSeconds int) error {
	info, err := inspect16kMonoWAV(raw, maxSeconds)
	if err == nil && info.BitsPerSample != 16 {
		return fmt.Errorf("audio must be PCM16 WAV")
	}
	return err
}

func inspect16kMonoWAV(raw []byte, maxSeconds int) (wav.File, error) {
	if len(raw) < 12 || string(raw[:4]) != "RIFF" || string(raw[8:12]) != "WAVE" {
		return wav.File{}, fmt.Errorf("send a mono 16 kHz PCM16 or float32 WAV file")
	}
	if uint64(binary.LittleEndian.Uint32(raw[4:8]))+8 != uint64(len(raw)) {
		return wav.File{}, fmt.Errorf("invalid WAV container length")
	}
	info, err := wav.Inspect(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		return wav.File{}, err
	}
	if info.Channels != 1 || info.SampleRate != 16000 || !info.PCM() || info.BlockAlign != info.BitsPerSample/8 {
		return wav.File{}, fmt.Errorf("audio must be mono 16 kHz PCM16 or float32 WAV")
	}
	width := int64(info.BitsPerSample / 8)
	if info.DataSize == 0 || info.DataSize%width != 0 {
		return wav.File{}, fmt.Errorf("empty or incomplete WAV samples")
	}
	if info.DataSize/width > 16000*int64(maxSeconds) {
		return wav.File{}, fmt.Errorf("audio exceeds the %d-second limit", maxSeconds)
	}
	return info, nil
}
