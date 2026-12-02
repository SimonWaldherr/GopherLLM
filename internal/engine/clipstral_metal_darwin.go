//go:build darwin && cgo && metal

package engine

import (
	"context"
	"fmt"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

type clipstralMetalGraph struct{ graph *metalbackend.EncoderGraph }

func newClipstralMetal(c clipstralTowerConfig, affine bool, layer func(int) ([7]Weight, []float32)) (clipstralMetalGraph, error) {
	if c.headDim != 128 {
		return clipstralMetalGraph{}, fmt.Errorf("clipstral: Metal requires 128-channel attention heads")
	}
	graph := metalbackend.NewEncoderGraph(c.dim, c.hidden, c.layers, c.eps, affine)
	if graph == nil {
		return clipstralMetalGraph{}, fmt.Errorf("clipstral: Metal encoder unavailable: %s", MetalError())
	}
	for i := range c.layers {
		matrices, parameters := layer(i)
		var packed [7]metalbackend.EncoderMatrix
		for j, w := range matrices {
			if len(w.Raw) != 0 && w.Type != GGMLTypeBF16 && w.Type != GGMLTypeQ8_0 {
				graph.Close()
				return clipstralMetalGraph{}, fmt.Errorf("clipstral: Metal layer %d requires BF16 or Q8_0 matrices, got %s", i, w.Type)
			}
			packed[j] = metalbackend.EncoderMatrix{Data: w.Raw, Type: uint32(w.Type)}
		}
		if !graph.SetLayer(i, packed, parameters) {
			graph.Close()
			return clipstralMetalGraph{}, fmt.Errorf("clipstral: could not prepare Metal layer %d: %s", i, MetalError())
		}
	}
	return clipstralMetalGraph{graph}, nil
}

func (m *ClipstralModel) prepareMetal() error {
	for _, tower := range []*clipstralTower{&m.text, &m.vision.tower} {
		var err error
		tower.metal, err = newClipstralMetal(tower.config, false, func(i int) ([7]Weight, []float32) {
			b := &tower.blocks[i]
			return [7]Weight{b.q, b.k, b.v, b.o, b.gate, b.up, b.down}, flattenClipstralVectors(b.norm, b.ffnNorm)
		})
		if err != nil {
			return err
		}
	}
	if len(m.temporal.blocks) > 0 {
		var err error
		m.temporal.metal, err = newClipstralMetal(m.temporal.config, true, func(i int) ([7]Weight, []float32) {
			b := &m.temporal.blocks[i]
			return [7]Weight{b.q.w, b.k.w, b.v.w, b.o.w, {}, b.up.w, b.down.w},
				flattenClipstralVectors(b.norm1, b.bias1, b.norm2, b.bias2, b.q.bias, b.k.bias, b.v.bias, b.o.bias, b.down.bias, b.up.bias)
		})
		return err
	}
	return nil
}

func flattenClipstralVectors(rows ...[]float32) []float32 {
	n := 0
	for _, r := range rows {
		n += len(r)
	}
	out := make([]float32, 0, n)
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

func (g clipstralMetalGraph) maxRows(c clipstralTowerConfig, affine bool) int {
	if g.graph == nil {
		return 0
	}
	if affine {
		return min(clipstralMaxVideoTokens, g.graph.MaxBidirectionalRows())
	}
	const budget = 256 << 20
	return min(clipstralMaxTokens, budget/4/(6*c.dim+2*c.hidden+c.headDim+2))
}

func (g clipstralMetalGraph) maxVisionRows() int {
	if g.graph == nil {
		return 0
	}
	return min(clipstralMaxTokens, g.graph.MaxBidirectionalRows())
}

func (g clipstralMetalGraph) forward(ctx context.Context, c clipstralTowerConfig, x *clipstralBatch, rope clipstralRoPE, causal bool) (bool, error) {
	return g.forwardSegmented(ctx, c, x, rope, len(x.rows), causal)
}

func (g clipstralMetalGraph) forwardSegmented(ctx context.Context, c clipstralTowerConfig, x *clipstralBatch, rope clipstralRoPE, sequence int, causal bool) (bool, error) {
	limit := g.maxRows(c, rope.splitHalf)
	if !causal && !rope.splitHalf {
		limit = g.maxVisionRows()
	}
	if len(x.rows) > limit {
		return false, nil
	}
	ok, err := g.graph.Forward(ctx, x.flat, rope.cosSin, sequence, causal)
	if !ok && err == nil {
		err = fmt.Errorf("clipstral: Metal forward: %s", MetalError())
	}
	return ok, err
}

func (g clipstralMetalGraph) forwardPacked(ctx context.Context, c clipstralTowerConfig, x *clipstralBatch, rope clipstralRoPE, ends []uint32) (bool, error) {
	if len(x.rows) > g.maxRows(c, false) {
		return false, nil
	}
	ok, err := g.graph.ForwardPacked(ctx, x.flat, rope.cosSin, ends)
	if !ok && err == nil {
		err = fmt.Errorf("clipstral: Metal packed forward: %s", MetalError())
	}
	return ok, err
}

func (g clipstralMetalGraph) close() { g.graph.Close() }
