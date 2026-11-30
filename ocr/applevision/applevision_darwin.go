//go:build darwin && !ios && cgo

package applevision

/*
#cgo LDFLAGS: -framework Foundation -framework CoreGraphics -framework ImageIO -framework Vision
#include <stdlib.h>
#include "applevision.h"
*/
import "C"

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unsafe"
)

// Available reports whether the build can use macOS Vision.
func Available() bool { return bool(C.gllm_ocr_available()) }

func recognize(ctx context.Context, data []byte, languages string) ([]Page, error) {
	var failure *C.char
	// Identify PDFs by their header and leave image format detection to ImageIO.
	prefix := bytes.TrimLeft(data[:min(len(data), 1024)], " \t\r\n")
	pdf := bytes.HasPrefix(prefix, []byte("%PDF-"))
	input := C.gllm_ocr_open((*C.uchar)(unsafe.Pointer(&data[0])), C.size_t(len(data)), C.bool(pdf), &failure)
	if input == nil {
		return nil, nativeError(failure)
	}
	defer C.gllm_ocr_close(input)

	languageList := C.CString(languages)
	defer C.free(unsafe.Pointer(languageList))
	count := int(C.gllm_ocr_page_count(input))
	pages := make([]Page, 0, count)
	for index := 0; index < count; index++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		result := C.gllm_ocr_recognize_page(input, C.size_t(index), languageList, &failure)
		if result == nil {
			return nil, fmt.Errorf("applevision: page %d: %w", index+1, nativeError(failure))
		}
		page := Page{Index: index}
		err := json.Unmarshal([]byte(C.GoString(result)), &page.Lines)
		C.free(unsafe.Pointer(result))
		if err != nil {
			return nil, fmt.Errorf("applevision: decoding page %d: %w", index+1, err)
		}
		var joined strings.Builder
		for i, line := range page.Lines {
			if i > 0 {
				joined.WriteByte('\n')
			}
			joined.WriteString(line.Text)
		}
		page.Text = joined.String()
		pages = append(pages, page)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return pages, nil
}

func nativeError(message *C.char) error {
	if message == nil {
		return errors.New("applevision: native OCR failed")
	}
	defer C.free(unsafe.Pointer(message))
	return errors.New(C.GoString(message))
}
