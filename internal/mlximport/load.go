// Package mlximport maps MLX-LM tensors to GopherLLM's decoder layouts.
package mlximport

import (
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

// IsCheckpoint distinguishes a local model from a directory of GGUFs.
func IsCheckpoint(dir string) bool {
	if st, err := os.Stat(dir); err != nil || !st.IsDir() {
		return false
	}
	regular := func(name string) bool {
		st, err := os.Stat(filepath.Join(dir, name))
		return err == nil && st.Mode().IsRegular()
	}
	return regular("config.json") && (regular("model.safetensors.index.json") || regular("model.safetensors"))
}

// Load builds the runtime tensor table directly, without serializing GGUF.
// The source shards can be unmapped as soon as the last row is packed.
func Load(dir string, admit func(*gguf.GGUFFile, int) error) (*mmapfile.File, *gguf.GGUFFile, error) {
	var storage *mmapfile.File
	var header *gguf.GGUFFile
	err := withPlan(dir, func(plan []exportTensor, meta map[string]gguf.MetaValue) error {
		header = &gguf.GGUFFile{Metadata: meta}
		total := 0
		for _, t := range plan {
			n := 1
			for _, dim := range t.Dims {
				if dim == 0 || dim > uint64(math.MaxInt/4/n) {
					return fmt.Errorf("%s: invalid shape", t.Name)
				}
				n *= int(dim)
			}
			size, ok := t.DType.DataSize(n)
			if !ok || size <= 0 || size > math.MaxInt-total-31 {
				return fmt.Errorf("%s: invalid storage size", t.Name)
			}
			header.Tensors = append(header.Tensors, gguf.TensorInfo{Name: t.Name, Dims: t.Dims, DType: t.DType, Offset: uint64(total)})
			total += (size + 31) &^ 31
		}
		if admit != nil {
			if err := admit(header, total); err != nil {
				return err
			}
		}
		var err error
		storage, err = mmapfile.Anonymous(total)
		if err != nil {
			return err
		}
		for i, t := range plan {
			info := header.Tensors[i]
			size, _ := info.DType.DataSize(info.Numel())
			dst := tensorWriter(storage.Bytes()[int(info.Offset) : int(info.Offset)+size])
			if err := t.write(&dst); err != nil {
				return fmt.Errorf("%s: %w", t.Name, err)
			}
			if len(dst) != 0 {
				return fmt.Errorf("%s: short tensor", t.Name)
			}
		}
		return nil
	})
	if err != nil {
		if storage != nil {
			storage.Close()
		}
		return nil, nil, err
	}
	return storage, header, nil
}

type tensorWriter []byte

func (w *tensorWriter) Write(p []byte) (int, error) {
	n := copy(*w, p)
	*w = (*w)[n:]
	if n != len(p) {
		return n, io.ErrShortWrite
	}
	return n, nil
}
