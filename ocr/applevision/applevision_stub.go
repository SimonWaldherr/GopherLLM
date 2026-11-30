//go:build !darwin || ios || !cgo

package applevision

import "context"

// Available reports whether the build can use macOS Vision.
func Available() bool { return false }

func recognize(context.Context, []byte, string) ([]Page, error) {
	return nil, ErrUnavailable
}
