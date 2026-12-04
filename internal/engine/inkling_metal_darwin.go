//go:build darwin && cgo && metal

package engine

import (
	"context"
	"encoding/binary"
	"sync"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

type inklingMetalExpertWeight struct {
	bank *metalbackend.InklingExperts
}

func prepareInklingMetalExperts(w *SparseMoEWeights) *inklingMetalExpertWeight {
	return makeInklingMetalExperts(w, true)
}

// Use the same GGUF codebooks as the portable decoder. The GPU reads one
// magnitude per lane, so transfer their little-endian byte representation.
func inklingMetalCodebook(typ GGMLType) []byte {
	encode32 := func(grid []uint32) []byte {
		dst := make([]byte, 0, len(grid)*4)
		for _, entry := range grid {
			dst = binary.LittleEndian.AppendUint32(dst, entry)
		}
		return dst
	}
	encode64 := func(grid []uint64) []byte {
		dst := make([]byte, 0, len(grid)*8)
		for _, entry := range grid {
			dst = binary.LittleEndian.AppendUint64(dst, entry)
		}
		return dst
	}
	switch typ {
	case GGMLTypeIQ2_XS:
		return encode64(iq2XSGrid[:])
	case GGMLTypeIQ2_S:
		return encode64(iq2SGrid[:])
	case GGMLTypeIQ3_XXS:
		return encode32(iq3XXSGrid[:])
	case GGMLTypeIQ3_S:
		return encode32(iq3SGrid[:])
	}
	return nil
}

func makeInklingMetalExperts(w *SparseMoEWeights, borrow bool) *inklingMetalExpertWeight {
	g, u, d := w.Gate, w.Up, w.Down
	if g.Output <= 0 || w.ExpertUsed <= 0 || w.ExpertUsed > 32 || w.ExpertUsed > g.Experts ||
		g.StorageOutput != 2*g.Output || g.RowOffset != 0 || u.RowOffset != g.Output || u.StorageOutput != g.StorageOutput ||
		u.Input != g.Input || u.Output != g.Output || u.Experts != g.Experts || u.Weight.Type != g.Weight.Type ||
		len(u.Weight.Raw) == 0 || len(g.Weight.Raw) != len(u.Weight.Raw) || &u.Weight.Raw[0] != &g.Weight.Raw[0] ||
		d.storageRows() != d.Output || d.RowOffset != 0 || d.Experts != g.Experts || d.Input != g.Output || d.Output != g.Input ||
		(len(w.GateUpScale) != 0 && len(w.GateUpScale) != g.Experts) || (len(w.DownScale) != 0 && len(w.DownScale) != g.Experts) ||
		len(w.GateBias.Values) != 0 || len(w.UpBias.Values) != 0 || len(w.DownBias.Values) != 0 {
		return nil
	}
	bank := metalbackend.PrepareInklingExperts(metalbackend.InklingExpertBanks{
		GateUp: g.Weight.Raw, Down: d.Weight.Raw, GateUpType: uint32(g.Weight.Type), DownType: uint32(d.Weight.Type),
		GateUpTable: inklingMetalCodebook(g.Weight.Type), DownTable: inklingMetalCodebook(d.Weight.Type),
		Dim: g.Input, Hidden: g.Output, Experts: g.Experts, GateCap: w.SituGateCap, UpCap: w.SituUpCap,
	}, borrow)
	if bank == nil {
		return nil
	}
	return &inklingMetalExpertWeight{bank: bank}
}

func releaseInklingMetalExperts(w *inklingMetalExpertWeight) {
	if w != nil {
		metalbackend.ReleaseInklingExperts(w.bank)
	}
}

func prepareQwen4MetalExperts(w *SparseMoEWeights, borrow bool) *inklingMetalExpertWeight {
	if w == nil || w.ergo != nil || w.OAIActivation || w.SituGateCap != 0 || w.SituUpCap != 0 ||
		len(w.GateBias.Values) != 0 || len(w.UpBias.Values) != 0 || len(w.DownBias.Values) != 0 {
		return nil
	}
	g, u, d := w.Gate, w.Up, w.Down
	if w.ExpertUsed <= 0 || w.ExpertUsed > 32 || w.ExpertUsed > g.Experts ||
		g.Weight.Type != GGMLTypeIQ4_XS || u.Weight.Type != GGMLTypeIQ4_XS ||
		g.storageRows() != g.Output || u.storageRows() != u.Output || d.storageRows() != d.Output ||
		g.RowOffset != 0 || u.RowOffset != 0 || d.RowOffset != 0 ||
		u.Input != g.Input || u.Output != g.Output || u.Experts != g.Experts ||
		d.Experts != g.Experts || d.Input != g.Output || d.Output != g.Input ||
		(len(w.GateUpScale) != 0 && len(w.GateUpScale) != g.Experts) || (len(w.DownScale) != 0 && len(w.DownScale) != g.Experts) {
		return nil
	}
	bank := metalbackend.PrepareQwen4Experts(g.Weight.Raw, u.Weight.Raw, d.Weight.Raw, uint32(d.Weight.Type), g.Input, g.Output, g.Experts, borrow)
	if bank == nil {
		return nil
	}
	return &inklingMetalExpertWeight{bank: bank}
}

func inklingMetalRoute(moe *SparseMoEWeights, x []float32, buf *DecodeBuffer, choices []metalbackend.InklingExpertChoice) {
	selected, routing := sparseMoERoute(moe, x, buf)
	for i, expert := range selected {
		choice := &choices[i]
		*choice = metalbackend.InklingExpertChoice{Expert: expert.Index, Weight: routing[i] * moe.Scale, GateUpScale: 1, DownScale: 1}
		if len(moe.GateUpScale) != 0 {
			choice.GateUpScale = moe.GateUpScale[expert.Index]
		}
		if len(moe.DownScale) != 0 {
			choice.DownScale = moe.DownScale[expert.Index]
		}
	}
}

func inklingMetalExperts(w *inklingMetalExpertWeight, moe *SparseMoEWeights, x []float32, buf *DecodeBuffer) bool {
	if w == nil {
		return false
	}
	var storage [32]metalbackend.InklingExpertChoice
	choices := storage[:moe.ExpertUsed]
	inklingMetalRoute(moe, x, buf, choices)
	ensureLenNoClear(&buf.Proj, moe.Down.Output)
	if !metalbackend.MatvecInklingExperts(w.bank, x, 1, moe.ExpertUsed, choices, buf.Proj) {
		return false
	}
	sparseMoESharedForward(moe, x, buf)
	return true
}

var inklingPrefillRoutePool = sync.Pool{New: func() any {
	return new([32 * 32]metalbackend.InklingExpertChoice)
}}

func inklingMetalExpertsPrefillReady(w *inklingMetalExpertWeight, moe *SparseMoEWeights, batch int) bool {
	return w != nil && batch > 1 && w.bank.CanBatch(batch, moe.ExpertUsed)
}

func inklingMetalExpertsPrefill(ctx context.Context, w *inklingMetalExpertWeight, moe *SparseMoEWeights,
	inputs [][]float32, inputFlat, outputFlat []float32, buf *DecodeBuffer) (bool, error) {
	batch, k, dim := len(inputs), moe.ExpertUsed, moe.Down.Output
	if !inklingMetalExpertsPrefillReady(w, moe, batch) || len(inputFlat) != batch*dim || len(outputFlat) != batch*dim {
		return false, nil
	}
	storage := inklingPrefillRoutePool.Get().(*[32 * 32]metalbackend.InklingExpertChoice)
	defer inklingPrefillRoutePool.Put(storage)
	choices := storage[:batch*k]
	for i, x := range inputs {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		inklingMetalRoute(moe, x, buf, choices[i*k:(i+1)*k])
	}
	ok := metalbackend.MatvecInklingExperts(w.bank, inputFlat, batch, k, choices, outputFlat)
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if ok && moe.SharedGate != nil {
		original := buf.Proj
		for i, x := range inputs {
			buf.Proj = outputFlat[i*dim : (i+1)*dim]
			sparseMoESharedForward(moe, x, buf)
		}
		buf.Proj = original
	}
	return ok, nil
}
