//go:build darwin && cgo && metal

package engine

import (
	"os"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

// Bound the process-wide Metal prefill workspace. Larger externally supplied
// ForwardBatchInto calls retain the exact CPU batch implementation.
const metalBatchFFNMaxTokens = 256

var metalFusedFFNEnabled = os.Getenv("GOPHERLLM_METAL_FUSED_FFN") != "0"

type MetalWeight struct {
	bf16   *metalbackend.Weight
	packed *metalbackend.Weight
	iq4xs  *metalbackend.Weight
	q4     *metalbackend.Weight
	q5     *metalbackend.Weight
	q6     *metalbackend.Weight
	q8     *metalbackend.Weight
	typ    GGMLType
	rows   int
	cols   int
}

func MetalAvailable() bool {
	return metalbackend.Available()
}

func MetalError() string {
	return metalbackend.LastError()
}

// Qwen's Q6 QKV projection is independent of its smaller CPU projections.
// Submit it first and keep the caller busy until readback, without allocating
// another weight buffer or dispatching a goroutine into the CPU worker pool.
func qwen35OverlapDeltaInputs(w Qwen35DeltaNetWeights, x []float32, buf *DecodeBuffer) bool {
	q := w.QKVConv
	if q.F32 != nil || q.GPU != nil || q.Type != GGMLTypeQ6_K || q.Cols != len(x) ||
		q.Metal == nil || q.Metal.q6 == nil || q.Metal.rows != q.Rows || q.Metal.cols != q.Cols || !metalWeightUsesDirect(q.Metal) ||
		!qwen35MetalBatchCPUInput(w.Gate) || !qwen35MetalBatchCPUInput(w.AlphaProj) || !qwen35MetalBatchCPUInput(w.BetaProj) ||
		os.Getenv("GOPHERLLM_QWEN_OVERLAP_INPUTS") == "0" {
		return false
	}
	ensureLenNoClear(&buf.MambaIn, q.Rows)
	return metalbackend.MatvecQ6KWhile(q.Metal.q6, x, buf.MambaIn, func() {
		w.Gate.MatvecInto(x, &buf.MambaZ)
		if !tryMatvec2Into(w.AlphaProj, w.BetaProj, x, &buf.Q4KXSums, &buf.MambaDT, &buf.MambaBeta) {
			w.AlphaProj.MatvecInto(x, &buf.MambaDT)
			w.BetaProj.MatvecInto(x, &buf.MambaBeta)
		}
	})
}

func applyMetalDenseRows(rows int) { metalbackend.SetDenseRowsPerGroup(rows) }

func metalDenseDefaultRows(c Config, w ModelWeights, k *KVCache, b *DecodeBuffer) int {
	if state := metalDenseFor(c, w, k, b); state != nil {
		// The output is normally bound lazily on the first logits request.
		// Its quantization selects the default for the whole graph. A
		// decoder with a CPU output still has a tunable Metal body.
		state.bindOutput(c, w)
		return state.decoder.DefaultRowsPerGroup()
	}
	return 0
}

func prepareMetalWeight(data []byte, typ GGMLType, rows, cols int, borrow bool) *MetalWeight {
	if typ == mlxAffine8 || typ == GGMLTypeQ4_1 || typ == GGMLTypeQ2_0 {
		// Small projections do not amortize a separate GPU submission.
		minWidth := 1024
		if typ == mlxAffine8 {
			minWidth = 768
		} // Larger blocks and a scalar CPU fallback.
		if rows < minWidth || cols < minWidth || cols%32 != 0 {
			return nil
		}
		var packed *metalbackend.Weight
		if typ == GGMLTypeQ2_0 {
			packed = metalbackend.PrepareQ2_0(data, rows, cols, borrow)
		} else if typ == mlxAffine8 {
			packed = metalbackend.PrepareMLX8(data, rows, cols, borrow)
		} else {
			packed = metalbackend.PrepareQ4_1(data, rows, cols, borrow)
		}
		if packed == nil {
			return nil
		}
		return &MetalWeight{typ: typ, rows: rows, cols: cols, packed: packed}
	}
	// Contracting Q4_K/Q6_K FFN weights are prepared for fusion only;
	// standalone matvecs retain their established CPU crossover.
	fusedDown := (typ == GGMLTypeQ4_K || typ == GGMLTypeQ6_K) && rows >= 2048 && cols/2 >= rows
	if cols <= 0 || cols%256 != 0 || (!metalWeightMayUseDirect(typ, rows) && !fusedDown) {
		return nil
	}
	// Keep narrow Qwen attention projections on the CPU. Retain large FFN
	// gate/up, contracting FFN down, and vocabulary projections for offload.
	if typ == GGMLTypeQ8_0 && rows < 8192 && cols/2 < rows {
		return nil
	}
	w := &MetalWeight{typ: typ, rows: rows, cols: cols}
	switch typ {
	case GGMLTypeQ4_K:
		w.q4 = metalbackend.PrepareQ4K(data, rows, cols, borrow)
	case GGMLTypeQ5_K:
		w.q5 = metalbackend.PrepareQ5K(data, rows, cols, borrow)
	case GGMLTypeQ6_K:
		w.q6 = metalbackend.PrepareQ6K(data, rows, cols, borrow)
	case GGMLTypeQ8_0:
		w.q8 = metalbackend.PrepareQ8_0(data, rows, cols, borrow)
	default:
		return nil
	}
	if w.q4 == nil && w.q5 == nil && w.q6 == nil && w.q8 == nil {
		return nil
	}
	return w
}

func metalWeightUsesDirect(w *MetalWeight) bool {
	return w != nil && (w.packed != nil || metalWeightMayUseDirect(w.typ, w.rows))
}

func matvecMetalPackedInto(w *MetalWeight, x []float32, rows, cols int, out *[]float32) bool {
	if w == nil || w.packed == nil || w.rows != rows || w.cols != cols || len(x) < cols {
		return false
	}
	ensureLenNoClear(out, rows)
	return metalbackend.MatvecPacked(w.packed, x, *out, 1)
}

func matvecMetalPackedBatch(w *MetalWeight, x, out []float32, batch int) bool {
	return w != nil && w.packed != nil && metalbackend.MatvecPacked(w.packed, x, out, batch)
}

func matvecMetalPackedGroup(a, b, c *MetalWeight, x []float32, aOut, bOut, cOut *[]float32) bool {
	if a == nil || b == nil || a.packed == nil || b.packed == nil || a.cols != b.cols || len(x) < a.cols ||
		aOut == nil || bOut == nil || (c == nil) != (cOut == nil) {
		return false
	}
	var thirdOut []float32
	if cOut != nil {
		if c == nil || c.packed == nil || c.cols != a.cols {
			return false
		}
		ensureLenNoClear(cOut, c.rows)
		thirdOut = *cOut
	}
	ensureLenNoClear(aOut, a.rows)
	ensureLenNoClear(bOut, b.rows)
	return matvecMetalPackedGroupBatch(a, b, c, x[:a.cols], *aOut, *bOut, thirdOut, 1)
}

func matvecMetalPackedGroupBatch(a, b, c *MetalWeight, x, aOut, bOut, cOut []float32, batch int) bool {
	if batch <= 0 || a == nil || b == nil || a.packed == nil || b.packed == nil ||
		a.cols != len(x)/batch || a.rows != len(aOut)/batch || b.rows != len(bOut)/batch {
		return false
	}
	var third *metalbackend.Weight
	if c != nil {
		if c.packed == nil || c.rows != len(cOut)/batch {
			return false
		}
		third = c.packed
	}
	return metalbackend.MatvecPackedGroup(a.packed, b.packed, third, x, aOut, bOut, cOut, batch)
}

func argmaxMetalPackedPenalized(w *MetalWeight, x []float32, recent []uint32, penalty float32) (uint32, bool) {
	if w == nil || w.packed == nil {
		return 0, false
	}
	return metalbackend.ArgmaxPackedPenalized(w.packed, x, recent, penalty)
}

func matvecMetalQ4KInto(w *MetalWeight, x []float32, rows, cols int, out *[]float32) bool {
	if !metalWeightUsesDirect(w) || w.q4 == nil || w.typ != GGMLTypeQ4_K || w.rows != rows || w.cols != cols || len(x) < cols {
		return false
	}
	ensureLenNoClear(out, rows)
	return metalbackend.MatvecQ4K(w.q4, x, *out)
}

func matvecMetalQ5KInto(w *MetalWeight, x []float32, rows, cols int, out *[]float32) bool {
	if !metalWeightUsesDirect(w) || w.q5 == nil || w.typ != GGMLTypeQ5_K || w.rows != rows || w.cols != cols || len(x) < cols {
		return false
	}
	ensureLenNoClear(out, rows)
	return metalbackend.MatvecQ5K(w.q5, x, *out)
}

func matvecMetalQ6KInto(w *MetalWeight, x []float32, rows, cols int, out *[]float32) bool {
	if !metalWeightUsesDirect(w) || w.q6 == nil || w.typ != GGMLTypeQ6_K || w.rows != rows || w.cols != cols || len(x) < cols {
		return false
	}
	ensureLenNoClear(out, rows)
	return metalbackend.MatvecQ6K(w.q6, x, *out)
}

// Batch only scheduling: direct Q6_K projections retain scalar Metal
// arithmetic before subsequent CPU activation quantization.
func matvecMetalQ6KDecodeBatchInto(w *MetalWeight, x []float32, batch int, out *[]float32) bool {
	if !metalWeightUsesDirect(w) || w.typ != GGMLTypeQ6_K || w.q6 == nil || out == nil ||
		batch <= 0 || batch > 32 || w.rows <= 0 || w.cols <= 0 || w.cols%256 != 0 ||
		w.rows > 1<<31-1 || w.cols > 1<<31-1 || batch > len(x)/w.cols ||
		batch > int(^uint(0)>>1)/w.rows ||
		uint64(batch) > uint64(^uint32(0))/uint64(w.cols) || uint64(batch) > uint64(^uint32(0))/uint64(w.rows) {
		return false
	}
	ensureLenNoClear(out, batch*w.rows)
	return metalbackend.MatvecQ6KDecodeBatch(w.q6, x, *out, batch)
}

func argmaxMetalQ6K(w *MetalWeight, x []float32) (uint32, bool) {
	return argmaxMetalQ6KPenalized(w, x, nil, 1)
}

func argmaxMetalQ6KPenalized(w *MetalWeight, x []float32, recent []uint32, repeatPenalty float32) (uint32, bool) {
	if !metalWeightUsesDirect(w) || w.q6 == nil || w.typ != GGMLTypeQ6_K || len(x) < w.cols {
		return 0, false
	}
	return metalbackend.ArgmaxQ6KPenalized(w.q6, x, recent, repeatPenalty)
}

// argmaxMetalQ6KBatch keeps a short Q6_K vocabulary verification window on
// the GPU. xs is contiguous [batch][hidden] data and tokens receives one
// greedy winner per position. The backend preserves the sampler's finite-value
// filtering and lowest-token tie rule.
func argmaxMetalQ6KBatch(w *MetalWeight, xs []float32, tokens []uint32, batch int) bool {
	if !metalWeightUsesDirect(w) || w.q6 == nil || w.typ != GGMLTypeQ6_K || batch <= 0 || batch > metalBatchArgmaxMaxTokens ||
		w.cols <= 0 || batch > len(xs)/w.cols || len(tokens) < batch {
		return false
	}
	return metalbackend.ArgmaxQ6KBatch(w.q6, xs, tokens, batch)
}

// argmaxMetalQ6KBatchPenalized keeps each position's independent repetition
// history in the same GPU submission as the vocabulary projections.
func argmaxMetalQ6KBatchPenalized(w *MetalWeight, xs []float32, tokens []uint32, recent [][]uint32, penalty float32) bool {
	batch := len(recent)
	if !metalWeightUsesDirect(w) || w.q6 == nil || w.typ != GGMLTypeQ6_K || batch <= 0 || batch > metalBatchArgmaxMaxTokens ||
		w.cols <= 0 || batch > len(xs)/w.cols || len(tokens) < batch {
		return false
	}
	return metalbackend.ArgmaxQ6KBatchPenalized(w.q6, xs, tokens, recent, penalty)
}

func matvecMetalQ4K2Into(a, b *MetalWeight, x []float32, aRows, bRows, cols int, aOut, bOut *[]float32) bool {
	if !metalWeightUsesDirect(a) || !metalWeightUsesDirect(b) || a.q4 == nil || b.q4 == nil ||
		a.typ != GGMLTypeQ4_K || b.typ != GGMLTypeQ4_K ||
		a.rows != aRows || b.rows != bRows || a.cols != cols || b.cols != cols || len(x) < cols {
		return false
	}
	ensureLenNoClear(aOut, aRows)
	ensureLenNoClear(bOut, bRows)
	return metalbackend.MatvecQ4K2(a.q4, b.q4, x, *aOut, *bOut)
}

func matvecMetalQ4K2Q6KInto(qWeight, kWeight, vWeight *MetalWeight, x []float32, qRows, kRows, vRows, cols int, q, k, v *[]float32) bool {
	// GQA models such as Ministral/Devstral have only 1K K/V rows. Although
	// fusing Q/K/V removes two command buffers, those narrow projections still
	// do not amortize one GPU round-trip: real Ministral 3B/14B measurements
	// put this path 45-65% behind the fused CPU kernel. MHA-sized projections
	// remain eligible because each individual weight clears the direct gate.
	if !metalWeightUsesDirect(qWeight) || !metalWeightUsesDirect(kWeight) || !metalWeightUsesDirect(vWeight) ||
		qWeight.q4 == nil || kWeight.q4 == nil || vWeight.q6 == nil ||
		qWeight.typ != GGMLTypeQ4_K || kWeight.typ != GGMLTypeQ4_K || vWeight.typ != GGMLTypeQ6_K ||
		qWeight.rows != qRows || kWeight.rows != kRows || vWeight.rows != vRows ||
		qWeight.cols != cols || kWeight.cols != cols || vWeight.cols != cols || len(x) < cols {
		return false
	}
	ensureLenNoClear(q, qRows)
	ensureLenNoClear(k, kRows)
	ensureLenNoClear(v, vRows)
	return metalbackend.MatvecQ4K2Q6K(qWeight.q4, kWeight.q4, vWeight.q6, x, *q, *k, *v)
}

func matvecMetalSwiGLUInto(gate, up, down *MetalWeight, x []float32, out *[]float32) bool {
	if metalFusedFFNEnabled && metalAffineSwiGLUWeightsReady(gate, up, down) {
		return matvecMetalAffineSwiGLUInto(gate, up, down, x, 1, out)
	}
	if metalFusedFFNEnabled && metalQ4DownSwiGLUWeightsReady(gate, up, down) {
		if len(x) < gate.cols {
			return false
		}
		ensureLenNoClear(out, down.rows)
		return metalbackend.MatvecQ4K2SwiGLUQ4KBatch(gate.q4, up.q4, down.q4, x, *out, 1)
	}
	if metalFusedFFNEnabled && metalQ8SwiGLUWeightsReady(gate, up, down) {
		if len(x) < gate.cols {
			return false
		}
		ensureLenNoClear(out, down.rows)
		return metalbackend.MatvecQ8_0SwiGLUBatch(gate.q8, up.q8, down.q8, x, *out, 1)
	}
	if !metalFusedFFNEnabled || !metalQ6DownSwiGLUWeightsReady(gate, up, down) || len(x) < gate.cols {
		return false
	}
	ensureLenNoClear(out, down.rows)
	return metalbackend.MatvecQ4K2SwiGLUQ6K(gate.q4, up.q4, down.q6, x, *out)
}

// matvecMetalSwiGLUBatchInto keeps the complete SwiGLU FFN on Metal across a
// contiguous prefill chunk. The generic batched graph owns X and Proj as
// [batch][width] slabs, so this can avoid materializing the much larger
// [batch][hidden] Gate, Up, and Hidden arrays on the CPU.
func matvecMetalSwiGLUBatchInto(gate, up, down *MetalWeight, x []float32, batch int, out *[]float32) bool {
	return matvecMetalSwiGLUBatchModeInto(gate, up, down, x, batch, out, false)
}

func matvecMetalSwiGLUDecodeBatchInto(gate, up, down *MetalWeight, x []float32, batch int, out *[]float32) bool {
	return matvecMetalSwiGLUBatchModeInto(gate, up, down, x, batch, out, true)
}

func matvecMetalQwen35SwiGLUInto(gate, up, down *MetalWeight, x []float32, out *[]float32) bool {
	if os.Getenv("GOPHERLLM_METAL_QWEN_FFN_VECTOR") != "0" {
		return matvecMetalSwiGLUDecodeBatchInto(gate, up, down, x, 1, out)
	}
	return matvecMetalSwiGLUInto(gate, up, down, x, out)
}

func matvecMetalSwiGLUBatchModeInto(gate, up, down *MetalWeight, x []float32, batch int, out *[]float32, decodeOrder bool) bool {
	minBatch := 2
	if decodeOrder {
		minBatch = 1
	}
	if metalFusedFFNEnabled && batch >= minBatch && metalAffineSwiGLUWeightsReady(gate, up, down) {
		return matvecMetalAffineSwiGLUInto(gate, up, down, x, batch, out)
	}
	if metalFusedFFNEnabled && metalQ4DownSwiGLUWeightsReady(gate, up, down) {
		if batch < minBatch || batch > metalBatchFFNMaxTokens || batch > len(x)/gate.cols || batch > int(^uint(0)>>1)/down.rows {
			return false
		}
		ensureLenNoClear(out, batch*down.rows)
		if decodeOrder {
			return metalbackend.MatvecQ4K2SwiGLUDecodeBatch(gate.q4, up.q4, down.q4, x, *out, batch, true)
		}
		return metalbackend.MatvecQ4K2SwiGLUQ4KBatch(gate.q4, up.q4, down.q4, x, *out, batch)
	}
	if metalFusedFFNEnabled && metalQ8SwiGLUWeightsReady(gate, up, down) {
		if batch < minBatch || batch > metalBatchFFNMaxTokens || batch > len(x)/gate.cols || batch > int(^uint(0)>>1)/down.rows {
			return false
		}
		ensureLenNoClear(out, batch*down.rows)
		if decodeOrder {
			return metalbackend.MatvecQ8_0SwiGLUDecodeBatch(gate.q8, up.q8, down.q8, x, *out, batch)
		}
		return metalbackend.MatvecQ8_0SwiGLUBatch(gate.q8, up.q8, down.q8, x, *out, batch)
	}
	if !metalFusedFFNEnabled || batch < minBatch || batch > metalBatchFFNMaxTokens || !metalQ6DownSwiGLUWeightsReady(gate, up, down) ||
		batch > len(x)/gate.cols || batch > int(^uint(0)>>1)/down.rows {
		return false
	}
	ensureLenNoClear(out, batch*down.rows)
	if decodeOrder {
		return metalbackend.MatvecQ4K2SwiGLUDecodeBatch(gate.q4, up.q4, down.q6, x, *out, batch, false)
	}
	return metalbackend.MatvecQ4K2SwiGLUQ6KBatch(gate.q4, up.q4, down.q6, x, *out, batch)
}

// metalBatchFFNPrefillChunk returns the larger runner-local default only when
// every layer of a standard dense decoder can take the GPU-resident SwiGLU
// batch path. Checking the actual prepared handles matters: LoadOptions may
// request Metal while a particular tensor is unsupported or preparation
// failed, and such a mixed graph must retain the CPU-oriented chunk size.
func (r *Runner) metalBatchFFNPrefillChunk() int {
	if r == nil || r.kind != loadedStandard || r.outOfCore || r.config.UsesMLA ||
		r.config.usesPlainMLP() || r.config.UseGELU || !metalFusedFFNEnabled || len(r.standard.Layers) == 0 {
		return 0
	}
	chunk := metalBatchFFNMaxTokens
	littleBit := metalDenseLittleBitModel(r.standard)
	if littleBit {
		// Larger slabs amortize the packed projection dispatches. On the
		// Qwen3-8B checkpoint 128 beat 32 and 256 for a 512-token prompt.
		chunk = 128
	}
	for i := range r.standard.Layers {
		layer := &r.standard.Layers[i]
		if layer.MoE != nil || layer.HasGateUp || len(layer.FFNUpBias) != 0 || len(layer.FFNDownBias) != 0 {
			return 0
		}
		if littleBit {
			if _, ok := metalDenseLittleBitLayer(layer); !ok || layer.HasQKV {
				return 0
			}
			continue
		}
		if layer.W1.Type == GGMLTypeQ8_0 {
			// Keep Qwen attention on its CPU-oriented slab size.
			chunk = 128
		}
		if !metalSwiGLUBatchWeightsReady(layer.W1.Metal, layer.W3.Metal, layer.W2.Metal) {
			return 0
		}
	}
	return chunk
}

// metalSwiGLUBatchWeightsReady mirrors the shape and handle portion of
// matvecMetalSwiGLUBatchInto. It intentionally does not inspect activations:
// this is a load-time/default decision, while the dispatcher keeps validating
// every call before submitting work to Metal.
func metalSwiGLUBatchWeightsReady(gate, up, down *MetalWeight) bool {
	return metalAffineSwiGLUWeightsReady(gate, up, down) ||
		metalQ8SwiGLUWeightsReady(gate, up, down) || metalQ4DownSwiGLUWeightsReady(gate, up, down) ||
		metalQ6DownSwiGLUWeightsReady(gate, up, down)
}

func metalAffineSwiGLUWeightsReady(gate, up, down *MetalWeight) bool {
	return gate != nil && up != nil && down != nil &&
		(gate.typ == GGMLTypeQ4_1 || gate.typ == mlxAffine8) && up.typ == gate.typ && down.typ == gate.typ &&
		gate.packed != nil && up.packed != nil && down.packed != nil &&
		gate.cols > 0 && gate.rows > 0 && down.rows > 0 &&
		gate.cols == up.cols && gate.rows == up.rows && down.cols == gate.rows
}

func matvecMetalAffineSwiGLUInto(gate, up, down *MetalWeight, x []float32, batch int, out *[]float32) bool {
	if batch <= 0 || batch > metalBatchFFNMaxTokens || batch > len(x)/gate.cols || batch > int(^uint(0)>>1)/down.rows {
		return false
	}
	ensureLenNoClear(out, batch*down.rows)
	return metalbackend.MatvecAffineSwiGLU(gate.packed, up.packed, down.packed, x, *out, batch)
}

// Contracting Q6_K weights below the standalone crossover are usable only
// within a complete FFN, keeping its intermediate activations on the GPU.
func metalQ6DownSwiGLUWeightsReady(gate, up, down *MetalWeight) bool {
	return metalWeightUsesDirect(gate) && metalWeightUsesDirect(up) && down != nil &&
		gate.typ == GGMLTypeQ4_K && up.typ == GGMLTypeQ4_K && down.typ == GGMLTypeQ6_K &&
		gate.q4 != nil && up.q4 != nil && down.q6 != nil &&
		(metalWeightUsesDirect(down) || down.rows >= 2048 && down.cols/2 >= down.rows) &&
		gate.cols > 0 && gate.rows > 0 && down.rows > 0 &&
		gate.cols == up.cols && gate.rows == up.rows && down.cols == gate.rows
}

func metalQwen35FFNBatchReady(gate, up, down *MetalWeight) bool {
	return metalFusedFFNEnabled && metalSwiGLUBatchWeightsReady(gate, up, down)
}

func releaseMetalWeight(w *MetalWeight) {
	if w == nil {
		return
	}
	if w.bf16 != nil {
		metalbackend.Release(w.bf16)
		w.bf16 = nil
	}
	if w.iq4xs != nil {
		metalbackend.Release(w.iq4xs)
		w.iq4xs = nil
	}
	if w.packed != nil {
		metalbackend.Release(w.packed)
		w.packed = nil
	}
	if w.q4 != nil {
		metalbackend.Release(w.q4)
		w.q4 = nil
	}
	if w.q5 != nil {
		metalbackend.Release(w.q5)
		w.q5 = nil
	}
	if w.q6 != nil {
		metalbackend.Release(w.q6)
		w.q6 = nil
	}
	if w.q8 != nil {
		metalbackend.Release(w.q8)
		w.q8 = nil
	}
}

func metalQ8SwiGLUWeightsReady(gate, up, down *MetalWeight) bool {
	return metalWeightUsesDirect(gate) && metalWeightUsesDirect(up) && metalWeightUsesDirect(down) &&
		gate.typ == GGMLTypeQ8_0 && up.typ == GGMLTypeQ8_0 && down.typ == GGMLTypeQ8_0 &&
		gate.q8 != nil && up.q8 != nil && down.q8 != nil &&
		gate.cols > 0 && gate.rows > 0 && down.rows > 0 &&
		gate.cols == up.cols && gate.rows == up.rows && down.cols == gate.rows
}

func matvecMetalQ8_0Into(w *MetalWeight, x []float32, rows, cols int, out *[]float32) bool {
	if !metalWeightUsesDirect(w) || w.typ != GGMLTypeQ8_0 || w.q8 == nil || w.rows != rows || w.cols != cols || len(x) < cols {
		return false
	}
	ensureLenNoClear(out, rows)
	return metalbackend.MatvecQ8_0(w.q8, x, *out)
}

func argmaxMetalQ8_0Penalized(w *MetalWeight, x []float32, recent []uint32, penalty float32) (uint32, bool) {
	if !metalWeightUsesDirect(w) || w.typ != GGMLTypeQ8_0 || w.q8 == nil || len(x) < w.cols {
		return 0, false
	}
	return metalbackend.ArgmaxQ8_0Penalized(w.q8, x, recent, penalty)
}

// Q4_K contractions are eligible only as part of a complete FFN.
func metalQ4DownSwiGLUWeightsReady(gate, up, down *MetalWeight) bool {
	return metalWeightUsesDirect(gate) && metalWeightUsesDirect(up) && down != nil &&
		gate.typ == GGMLTypeQ4_K && up.typ == GGMLTypeQ4_K && down.typ == GGMLTypeQ4_K &&
		gate.q4 != nil && up.q4 != nil && down.q4 != nil &&
		gate.cols > 0 && gate.rows > 0 && down.rows >= 2048 && down.cols/2 >= down.rows &&
		gate.cols == up.cols && gate.rows == up.rows && down.cols == gate.rows
}
