//go:build darwin && cgo && metal

package engine

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestInklingMetalExperts(t *testing.T) {
	if !MetalAvailable() {
		t.Skipf("Metal unavailable: %s", MetalError())
	}
	types := [][2]GGMLType{
		{GGMLTypeIQ4_NL, GGMLTypeIQ4_NL},
		{GGMLTypeQ8_0, GGMLTypeQ8_0},
		{GGMLTypeNVFP4, GGMLTypeNVFP4},
		{GGMLTypeQ3_K, GGMLTypeNVFP4},
		{GGMLTypeIQ2_XS, GGMLTypeNVFP4},
		{GGMLTypeIQ2_S, GGMLTypeNVFP4},
		{GGMLTypeIQ3_XXS, GGMLTypeIQ4_NL},
		{GGMLTypeIQ3_S, GGMLTypeIQ4_NL},
		{GGMLTypeQ2_K, GGMLTypeQ6_K},
		{GGMLTypeQ4_K, GGMLTypeQ5_K},
	}
	for _, formats := range types {
		t.Run(formats[0].String()+"/"+formats[1].String(), func(t *testing.T) {
			const dim, hidden, experts, used = 512, 256, 4, 3
			rng := rand.New(rand.NewSource(42217))
			bank := func(format GGMLType, rows, cols int) []byte {
				rowBytes, _ := format.DataSize(cols)
				data := make([]byte, 0, rows*rowBytes)
				for range rows {
					values := randomVec(rng, cols)
					var row []byte
					switch format {
					case GGMLTypeQ8_0:
						row = QuantizeRowQ8_0(values, cols)
					case GGMLTypeQ2_K:
						row = QuantizeRowQ2K(values, cols)
					case GGMLTypeQ3_K:
						row = QuantizeRowQ3K(values, cols)
					case GGMLTypeQ4_K:
						row = QuantizeRowQ4K(values, cols)
					case GGMLTypeQ5_K:
						row = QuantizeRowQ5K(values, cols)
					case GGMLTypeQ6_K:
						row = QuantizeRowQ6K(values, cols)
					default:
						row = make([]byte, rowBytes)
						rng.Read(row)
						if format == GGMLTypeNVFP4 {
							for i := 0; i < len(row); i += 36 {
								row[i], row[i+1], row[i+2], row[i+3] = 3, 15, 20, 24
							}
						} else {
							blockBytes, _ := format.DataSize(format.BlockSize())
							for i := 0; i < len(row); i += blockBytes {
								row[i], row[i+1] = 0, 0x16
							}
						}
					}
					data = append(data, row...)
				}
				return data
			}
			gateWeight := Weight{Type: formats[0], Raw: bank(formats[0], hidden*2*experts, dim)}
			downWeight := Weight{Type: formats[1], Raw: bank(formats[1], dim*experts, hidden)}
			gate := ExpertWeight{Weight: gateWeight, Input: dim, Output: hidden, Experts: experts, StorageOutput: 2 * hidden}
			up := gate
			up.RowOffset = hidden
			router := make([]float32, dim*experts)
			for i := range experts {
				router[i*dim+i] = 2
			}
			w := &SparseMoEWeights{
				Gate: gate, Up: up, Down: ExpertWeight{Weight: downWeight, Input: hidden, Output: dim, Experts: experts},
				Router: Weight{F32: router}, RouterCorrectionBias: []float32{0.1, 0.2, -0.1, -0.2},
				ExpertUsed: used, RoutingSigmoid: true, NormalizeTopK: true, Scale: 2.4, SituGateCap: 0.7, SituUpCap: 1.1,
				GateUpScale: []float32{0.1, 1.2, 2.5, 0.7}, DownScale: []float32{1.8, 0.3, 0.8, 1.3},
			}
			metal := makeInklingMetalExperts(w, false)
			if metal == nil {
				t.Fatalf("prepare expert bank: %s", MetalError())
			}
			t.Cleanup(func() { releaseInklingMetalExperts(metal) })
			var cpuBuf, metalBuf DecodeBuffer
			withQ8Activations(false, func() {
				const positions = 4
				var inputFlat, outputFlat []float32
				var inputs [][]float32
				reuseBatchViews(&inputFlat, &inputs, positions, dim)
				for i := range inputs {
					copy(inputs[i], randomVec(rng, dim))
					for j := range experts {
						inputs[i][j] = -1
					}
					inputs[i][i] = 1
				}
				firstRoute, _ := sparseMoERoute(w, inputs[0], &cpuBuf)
				firstRoute = slices.Clone(firstRoute)
				differentRoute := false
				for _, x := range inputs[1:] {
					route, _ := sparseMoERoute(w, x, &cpuBuf)
					differentRoute = differentRoute || !slices.EqualFunc(route, firstRoute, func(a, b ExpertScore) bool { return a.Index == b.Index })
				}
				if !differentRoute {
					t.Fatal("prompt positions must exercise distinct expert routing")
				}
				ensureLenNoClear(&outputFlat, len(inputFlat))
				ok, err := inklingMetalExpertsPrefill(t.Context(), metal, w, inputs, inputFlat, outputFlat, &metalBuf)
				if !ok || err != nil {
					t.Fatalf("batch dispatch: %v, %s", err, MetalError())
				}
				for pos, x := range inputs {
					sparseMoEForward(w, x, &cpuBuf)
					if !inklingMetalExperts(metal, w, x, &metalBuf) {
						t.Fatalf("dispatch: %s", MetalError())
					}
					for i, want := range cpuBuf.Proj {
						got := metalBuf.Proj[i]
						if !(math.Abs(float64(got-want)) <= 0.0002*(1+math.Abs(float64(want)))) {
							t.Fatalf("row %d: Metal %g, CPU %g", i, got, want)
						}
						if batched := outputFlat[pos*dim+i]; batched != got {
							t.Fatalf("position %d row %d: batched Metal %g, decode %g", pos, i, batched, got)
						}
					}
				}
				ctx, cancel := context.WithCancel(t.Context())
				cancel()
				outputFlat[0] = 123
				if ok, err := inklingMetalExpertsPrefill(ctx, metal, w, inputs, inputFlat, outputFlat, &metalBuf); ok || !errors.Is(err, context.Canceled) || outputFlat[0] != 123 {
					t.Fatalf("canceled Metal prefill dispatched or wrote output: ok %t, err %v, output %g", ok, err, outputFlat[0])
				}
			})
		})
	}
}
