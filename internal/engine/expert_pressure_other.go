//go:build !linux && !darwin

package engine

func expertPressureProbe() func() (bool, bool) { return nil }
