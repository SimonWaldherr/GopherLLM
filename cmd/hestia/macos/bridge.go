//go:build hestiacapi

package main

/*
#define GOPHERLLM_CGO_EXPORTS
#include "hestia.h"
*/
import "C"

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"path/filepath"
	"runtime/cgo"
	"strings"
	"unsafe"

	"github.com/SimonWaldherr/GopherLLM/cmd/hestia/internal/hestia"
	"github.com/SimonWaldherr/GopherLLM/cmd/hestia/internal/hestia/adapters"
	"github.com/SimonWaldherr/GopherLLM/speech"
)

type desktopRuntime struct {
	gate chan struct{}
	core *hestia.Runtime
}

//export hestia_open
func hestia_open(config, dataDir, token *C.char, op uintptr, errorOut **C.char) uintptr {
	return hestia_host_open(config, dataDir, token, nil, op, errorOut)
}

//export hestia_host_open
func hestia_host_open(config, dataDir, token, openToken *C.char, op uintptr, errorOut **C.char) uintptr {
	ctx, err := operationContext(op)
	if err == nil {
		var cfg hestia.Config
		cfg, err = hestia.DecodeConfig(strings.NewReader(C.GoString(config)))
		if err == nil {
			cfg.DataDir = C.GoString(dataDir)
			if !filepath.IsAbs(cfg.DataDir) {
				setError(errors.New("Hestia data directory must be absolute"), errorOut)
				return 0
			}
			cfg.OpenToken = C.GoString(openToken)
			var core *hestia.Runtime
			core, err = hestia.OpenRuntime(ctx, cfg, C.GoString(token), io.Discard)
			if err == nil && cfg.LoopbackWeb {
				err = core.ServeLoopback(cfg)
				if err != nil {
					_ = core.Close()
				}
			}
			if err == nil {
				setError(nil, errorOut)
				return uintptr(cgo.NewHandle(&desktopRuntime{gate: make(chan struct{}, 1), core: core}))
			}
		}
	}
	setError(err, errorOut)
	return 0
}

//export hestia_close
func hestia_close(handle uintptr) {
	if host, ok := handleValue[*desktopRuntime](handle); ok {
		host.gate <- struct{}{}
		if host.core != nil {
			_ = host.core.Close()
			host.core = nil
		}
		<-host.gate
		deleteHandle(handle)
	}
}

func hestiaCall(handle, op uintptr, errorOut **C.char, run func(context.Context, *hestia.App) (any, error)) *C.char {
	ctx, err := operationContext(op)
	if err != nil {
		return cResult("", err, errorOut)
	}
	host, ok := handleValue[*desktopRuntime](handle)
	if !ok {
		return cResult("", errors.New("invalid Hestia handle"), errorOut)
	}
	select {
	case host.gate <- struct{}{}:
		defer func() { <-host.gate }()
	case <-ctx.Done():
		return cResult("", ctx.Err(), errorOut)
	}
	if err := ctx.Err(); err != nil {
		return cResult("", err, errorOut)
	}
	if host.core == nil {
		return cResult("", errors.New("Hestia is closed"), errorOut)
	}
	result, err := run(ctx, host.core.App)
	if err != nil {
		return cResult("", err, errorOut)
	}
	data, err := json.Marshal(result)
	return cResult(string(data), err, errorOut)
}

//export hestia_command
func hestia_command(handle uintptr, conversation, text *C.char, op uintptr, errorOut **C.char) *C.char {
	return hestiaCall(handle, op, errorOut, func(ctx context.Context, app *hestia.App) (any, error) {
		command := strings.TrimSpace(C.GoString(text))
		if command == "" || len(command) > 4096 {
			return nil, errors.New("Hestia command needs 1 to 4096 bytes")
		}
		return app.ProcessText(ctx, C.GoString(conversation), command)
	})
}

//export hestia_control
func hestia_control(handle uintptr, conversation, id, action *C.char, value C.int, op uintptr, errorOut **C.char) *C.char {
	return hestiaCall(handle, op, errorOut, func(ctx context.Context, app *hestia.App) (any, error) {
		return app.ControlDevice(ctx, C.GoString(conversation), C.GoString(id), C.GoString(action), int(value))
	})
}

//export hestia_confirm
func hestia_confirm(handle uintptr, turn, device *C.char, op uintptr, errorOut **C.char) *C.char {
	return hestiaCall(handle, op, errorOut, func(ctx context.Context, app *hestia.App) (any, error) {
		return app.Confirm(ctx, C.GoString(turn), C.GoString(device))
	})
}

//export hestia_add_document
func hestia_add_document(handle uintptr, title, text *C.char, op uintptr, errorOut **C.char) *C.char {
	return hestiaCall(handle, op, errorOut, func(_ context.Context, app *hestia.App) (any, error) {
		if app.Knowledge == nil {
			return nil, errors.New("configure an embedding model first")
		}
		content := C.GoString(text)
		if strings.TrimSpace(content) == "" || len(content) > 1<<20 {
			return nil, errors.New("document must be nonempty and at most 1 MiB")
		}
		result, err := app.Knowledge.AddDocument(C.GoString(title), content)
		if err != nil {
			return nil, err
		}
		return result, nil
	})
}

//export hestia_admin
func hestia_admin(handle uintptr, request *C.char, op uintptr, errorOut **C.char) *C.char {
	var r hestia.AdminRequest
	if e := json.Unmarshal([]byte(C.GoString(request)), &r); e != nil {
		return cResult("", e, errorOut)
	}
	// Discovery also works while a previously configured backend is offline.
	if r.Action == "discover" {
		ctx, e := operationContext(op)
		if e != nil {
			return cResult("", e, errorOut)
		}
		items, e := adapters.Discover(ctx, r.Endpoint, r.Token)
		if e != nil {
			return cResult("", e, errorOut)
		}
		b, e := json.Marshal(hestia.HostStatus{Items: items})
		return cResult(string(b), e, errorOut)
	}
	return hestiaCall(handle, op, errorOut, func(ctx context.Context, a *hestia.App) (any, error) { return a.Admin(ctx, r) })
}

//export hestia_transcribe
func hestia_transcribe(handle uintptr, samples *C.int16_t, count C.int, phrase *C.char, op uintptr, errorOut **C.char) *C.char {
	return hestiaCall(handle, op, errorOut, func(ctx context.Context, a *hestia.App) (any, error) {
		if count <= 0 || count > hestia.MaxVoicePCMBytes/2 || samples == nil {
			return nil, errors.New("invalid PCM")
		}
		text, e := a.Speech.TranscribePCM16(ctx, C.GoBytes(unsafe.Pointer(samples), count*2))
		if e != nil {
			return nil, e
		}
		if word := C.GoString(phrase); word != "" {
			p, e := speech.ParseWakePhrase(word)
			if e != nil {
				return nil, e
			}
			text, _ = p.Match(text)
		}
		return text, nil
	})
}
