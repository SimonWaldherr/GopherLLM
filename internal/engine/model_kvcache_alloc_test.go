package engine

import "testing"

func TestOutOfCoreKVUsesUnpaddedPlanes(t *testing.T) {
	const layers, kDim, vDim, positions = 3, 32, 64, 37
	r := &Runner{outOfCore: true}
	for _, tc := range []struct {
		name   string
		format kvFormat
	}{
		{"f32", kvF32}, {"f16", kvF16}, {"q8_0", kvI8},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cache := r.allocateGenerationKV(layers, kDim, vDim, positions, tc.format)
			for layer := range layers {
				var k, v, wantK, wantV int
				switch tc.format {
				case kvI8:
					k, v = cap(cache.K8[layer]), cap(cache.V8[layer])
					wantK, wantV = positions*q8RowBytes(kDim), positions*q8RowBytes(vDim)
				case kvF16:
					k, v = cap(cache.K16[layer]), cap(cache.V16[layer])
					wantK, wantV = positions*kDim, positions*vDim
				default:
					k, v = cap(cache.K[layer]), cap(cache.V[layer])
					wantK, wantV = positions*kDim, positions*vDim
				}
				if k != wantK || v != wantV {
					t.Fatalf("layer %d plane capacities = %d, %d; want %d, %d", layer, k, v, wantK, wantV)
				}
			}
		})
	}
}
