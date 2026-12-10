//go:build !darwin || !arm64 || !cgo

package engine

import "context"

func flux3PackedProject(context.Context, Weight, []float32, []float32) (bool, error) {
	return false, nil
}
