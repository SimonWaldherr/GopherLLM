package engine

import "testing"

func TestChooseGenerationKVFormat(t *testing.T) {
	for _, tt := range []struct {
		name      string
		preferred kvFormat
		setting   string
		eligible  bool
		capacity  int
		want      kvFormat
		wantAuto  bool
	}{
		{"sub-threshold uses FP32", kvF16, "auto", true, 8191, kvF32, false},
		{"long uses FP16", kvF32, "auto", true, 8192, kvF16, true},
		{"highest resident capacity uses FP16", kvF32, "", true, 16384, kvF16, true},
		{"above resident capacity uses FP32", kvF16, "", true, 16385, kvF32, false},
		{"ineligible keeps baseline", kvF16, "auto", false, 8192, kvF16, false},
		{"ineligible stays FP32", kvF32, "auto", false, 8192, kvF32, false},
		{"explicit FP32 overrides", kvF16, "0", true, 8192, kvF32, false},
		{"Q8 precedes explicit FP16", kvI8, "1", true, 8192, kvI8, false},
		{"Q8 precedes explicit FP32", kvI8, "0", true, 8192, kvI8, false},
		{"Q8 precedes automatic selection", kvI8, "auto", true, 8192, kvI8, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, auto := chooseGenerationKVFormat(tt.preferred, tt.setting, tt.eligible, tt.capacity)
			if got != tt.want || auto != tt.wantAuto {
				t.Fatalf("format=%v automatic=%v, want %v/%v", got, auto, tt.want, tt.wantAuto)
			}
		})
	}
	if got, auto := chooseGenerationKVFormat(kvF32, "1", false, 32); auto || (got == kvF16) != kvF16Available() {
		t.Fatalf("explicit FP16 format=%v automatic=%v with FP16 support %v", got, auto, kvF16Available())
	}
}
