// Package hfconfig translates Hugging Face model configuration into GGUF.
package hfconfig

import (
	"encoding/binary"
	"fmt"
	"math"
)

// RoPE describes the supported Hugging Face rotary frequency scaling modes.
type RoPE struct {
	Type          string  `json:"rope_type"`
	OldType       string  `json:"type"`
	Theta         float64 `json:"rope_theta"`
	Factor        float64 `json:"factor"`
	LowFreq       float64 `json:"low_freq_factor"`
	HighFreq      float64 `json:"high_freq_factor"`
	OldLength     int     `json:"original_max_position_embeddings"`
	PartialFactor float64 `json:"partial_rotary_factor"`
}

// FrequencyFactors encodes F32 divisors for the GGUF rope_freqs.weight tensor.
// A nil result indicates that the decoder can use the default frequencies.
func (rope *RoPE) FrequencyFactors(headDim int, theta float64) ([]byte, error) {
	if rope == nil {
		return nil, nil
	}
	kind := rope.Type
	if kind == "" {
		kind = rope.OldType
	}
	switch kind {
	case "default":
		return nil, nil
	case "llama3":
		if rope.Factor < 1 || rope.OldLength <= 0 || rope.LowFreq <= 0 || rope.HighFreq <= rope.LowFreq {
			return nil, fmt.Errorf("invalid llama3 RoPE scaling")
		}
	case "linear":
		if rope.Factor < 1 {
			return nil, fmt.Errorf("invalid linear RoPE scaling")
		}
	default:
		return nil, fmt.Errorf("unsupported RoPE scaling %q", kind)
	}
	if headDim < 2 || headDim%2 != 0 || headDim > math.MaxInt/2 {
		return nil, fmt.Errorf("invalid RoPE dimension %d", headDim)
	}
	factors := make([]byte, headDim*2)
	for i := range headDim / 2 {
		factor := rope.Factor
		if kind == "llama3" {
			wavelength := 2 * math.Pi * math.Pow(theta, float64(2*i)/float64(headDim))
			smooth := (float64(rope.OldLength)/wavelength - rope.LowFreq) / (rope.HighFreq - rope.LowFreq)
			smooth = min(max(smooth, 0), 1)
			factor = 1 / (smooth + (1-smooth)/factor)
		}
		if factor > math.MaxFloat32 {
			return nil, fmt.Errorf("RoPE frequency factor overflows")
		}
		binary.LittleEndian.PutUint32(factors[i*4:], math.Float32bits(float32(factor)))
	}
	return factors, nil
}
