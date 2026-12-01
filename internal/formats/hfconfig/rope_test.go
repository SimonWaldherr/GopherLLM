package hfconfig

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestLlama3FrequencyFactors(t *testing.T) {
	// The Llama 3.2 1B Instruct checkpoint mixes unchanged, interpolated,
	// and fully scaled frequencies in its 64-dimensional attention heads.
	rope := RoPE{Type: "llama3", Factor: 32, LowFreq: 1, HighFreq: 4, OldLength: 8192}
	got, err := rope.FrequencyFactors(64, 500000)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 32*4 {
		t.Fatalf("got %d frequency factor bytes, want %d", len(got), 32*4)
	}
	for i, want := range map[int]float32{0: 1, 14: 1, 15: 1.65132925, 16: 3.29226210, 17: 9.66672898, 18: 32, 31: 32} {
		value := math.Float32frombits(binary.LittleEndian.Uint32(got[i*4:]))
		if value != want {
			t.Errorf("frequency factor %d = %g, want %g", i, value, want)
		}
	}
}

func TestUnsupportedFrequencyScaling(t *testing.T) {
	rope := RoPE{Type: "yarn", Factor: 4}
	if _, err := rope.FrequencyFactors(64, 500000); err == nil {
		t.Fatal("accepted unsupported rotary frequency scaling")
	}
}
