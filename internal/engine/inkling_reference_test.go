package engine

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestInklingFixtureLogitsAgainstReference(t *testing.T) {
	data, _ := inklingGGUFFixture(t)
	path := filepath.Join(t.TempDir(), "inkling-2-mini.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{OutOfCore: true})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	// Independent float64 NumPy evaluation of this fixture's six tokens.
	// The first and last full vectors cover both empty history and distances
	// beyond the global relative extent and the local attention window.
	expected := map[int][]float32{
		0: {
			0.106099872, -0.671610953, 0.711046284, -0.010048944,
			-0.427428101, -0.421221163, -0.179196338, -0.283314528,
			0.773590404, -0.460920381, 0.888401765, -0.114664075,
			-0.008085060, 0.253651498, 0.486179600, -0.388204939,
		},
		5: {
			0.661066651, -0.137172584, 0.463595686, -0.683424874,
			-0.748637055, -0.808928519, -0.856363250, -0.582506385,
			0.334625144, -1.059584250, 0.429592942, -0.125708458,
			0.461084875, 0.833746468, -0.126205648, -0.599635041,
		},
	}
	winners := [...]uint32{10, 9, 8, 14, 1, 13}
	cache, buf := r.generationWorkspace(len(winners))
	for pos, winner := range winners {
		r.forwardTokenInto(cache, buf, uint32(pos), pos, &buf.Logits)
		if got := argmaxFiniteToken(buf.Logits); got != winner {
			t.Errorf("position %d top token = %d, want %d", pos, got, winner)
		}
		want, compare := expected[pos]
		if !compare {
			continue
		}
		if len(buf.Logits) != len(want) {
			t.Fatalf("position %d logit count = %d, want %d", pos, len(buf.Logits), len(want))
		}
		for i, got := range buf.Logits {
			if !finite32(got) || math.Abs(float64(got-want[i])) > 2e-5 {
				t.Errorf("position %d logit %d = %.9f, want %.9f", pos, i, got, want[i])
			}
		}
	}
}
