package safetensors

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

// Tensor is a named safetensors entry with bytes borrowed from its mapping.
type Tensor struct {
	DType DType
	Shape []int
	Raw   []byte
}

// OpenCheckpoint opens a Hugging Face model.safetensors or its indexed shards.
// The returned close function releases the mappings backing all tensors.
func OpenCheckpoint(dir string) (map[string]Tensor, func(), error) {
	const indexName = "model.safetensors.index.json"
	var index struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	shards := map[string]bool{}
	raw, err := os.ReadFile(filepath.Join(dir, indexName))
	switch {
	case errors.Is(err, os.ErrNotExist):
		shards["model.safetensors"] = true
	case err != nil:
		return nil, nil, err
	default:
		if err := json.Unmarshal(raw, &index); err != nil {
			return nil, nil, fmt.Errorf("%s: %w", indexName, err)
		}
		if len(index.WeightMap) == 0 {
			return nil, nil, fmt.Errorf("empty safetensors weight_map")
		}
		for _, shard := range index.WeightMap {
			if !filepath.IsLocal(shard) || filepath.Base(shard) != shard || !strings.HasSuffix(shard, ".safetensors") {
				return nil, nil, fmt.Errorf("invalid safetensors shard name %q", shard)
			}
			shards[shard] = true
		}
	}

	var files []*mmapfile.File
	closeAll := func() {
		for _, f := range files {
			_ = f.Close()
		}
	}
	tensors := make(map[string]Tensor)
	for shard := range shards {
		f, err := mmapfile.Open(filepath.Join(dir, shard))
		if err != nil {
			closeAll()
			return nil, nil, err
		}
		files = append(files, f)
		st, err := Parse(f.Bytes())
		if err == nil {
			err = indexShard(tensors, st, shard, index.WeightMap)
		}
		if err != nil {
			closeAll()
			return nil, nil, fmt.Errorf("%s: %w", shard, err)
		}
	}
	if index.WeightMap != nil && len(tensors) != len(index.WeightMap) {
		closeAll()
		return nil, nil, fmt.Errorf("safetensors weight_map lists missing tensors")
	}
	return tensors, closeAll, nil
}

func indexShard(dst map[string]Tensor, st *SafetensorsFile, shard string, weightMap map[string]string) error {
	spans := make([]SafetensorsTensorInfo, 0, len(st.Tensors))
	for name, info := range st.Tensors {
		if weightMap != nil && weightMap[name] != shard {
			return fmt.Errorf("tensor %s disagrees with safetensors weight_map", name)
		}
		if _, ok := dst[name]; ok {
			return fmt.Errorf("duplicate tensor %s", name)
		}
		width := 0
		switch info.DType {
		case F32, U32, "I32":
			width = 4
		case F16, BF16:
			width = 2
		case "I64":
			width = 8
		case I8:
			width = 1
		default:
			return fmt.Errorf("tensor %s: unsupported dtype %s", name, info.DType)
		}
		raw, err := st.Bytes(name)
		if err != nil {
			return err
		}
		if info.Numel == 0 || len(raw)%width != 0 || len(raw)/width != info.Numel {
			return fmt.Errorf("tensor %s: invalid shape or byte range", name)
		}
		dst[name] = Tensor{DType: info.DType, Shape: info.Shape, Raw: raw}
		spans = append(spans, info)
	}
	slices.SortFunc(spans, func(a, b SafetensorsTensorInfo) int { return a.Begin - b.Begin })
	end := 0
	for _, span := range spans {
		if span.Begin != end {
			return fmt.Errorf("safetensors data ranges overlap or contain gaps")
		}
		end = span.End
	}
	if end != len(st.Data)-st.DataOffset {
		return fmt.Errorf("unexpected data after last safetensors tensor")
	}
	return nil
}
