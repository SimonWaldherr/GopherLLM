//go:build !darwin || !cgo || !metal

package engine

import (
	"context"
	"fmt"
)

type clipstralMetalGraph struct{}

func (m *ClipstralModel) prepareMetal() error {
	return fmt.Errorf("clipstral: Metal requires a macOS build with cgo and -tags metal")
}

func (clipstralMetalGraph) forward(context.Context, clipstralTowerConfig, *clipstralBatch, clipstralRoPE, bool) (bool, error) {
	return false, nil
}

func (clipstralMetalGraph) maxRows(clipstralTowerConfig, bool) int { return 0 }

func (clipstralMetalGraph) maxVisionRows() int { return 0 }

func (clipstralMetalGraph) forwardSegmented(context.Context, clipstralTowerConfig, *clipstralBatch, clipstralRoPE, int, bool) (bool, error) {
	return false, nil
}

func (clipstralMetalGraph) forwardPacked(context.Context, clipstralTowerConfig, *clipstralBatch, clipstralRoPE, []uint32) (bool, error) {
	return false, nil
}

func (clipstralMetalGraph) close() {}
