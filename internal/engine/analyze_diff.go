package engine

import (
	"fmt"
	"io"
	"maps"
	"math"
	"reflect"
	"slices"
	"strings"
)

const ggufChangeLimit = 12

// GGUFComparison describes changes from the base header to the other header.
// Byte totals exclude padding and are nil when the payload size is unknown.
// TensorsChanged counts common names with a different shape, type or both.
// Each example list contains the first 12 changes by name, while counts
// cover all entries.
type GGUFComparison struct {
	BaseVersion      uint32               `json:"base_version"`
	OtherVersion     uint32               `json:"other_version"`
	BaseTensorBytes  *int64               `json:"base_tensor_bytes"`
	OtherTensorBytes *int64               `json:"other_tensor_bytes"`
	TensorBytesDelta *int64               `json:"tensor_bytes_delta"`
	TensorsAdded     int                  `json:"tensors_added"`
	TensorsRemoved   int                  `json:"tensors_removed"`
	TensorsChanged   int                  `json:"tensors_changed"`
	TensorsReshaped  int                  `json:"tensors_reshaped"`
	TensorsRetyped   int                  `json:"tensors_retyped"`
	MetadataAdded    int                  `json:"metadata_added"`
	MetadataRemoved  int                  `json:"metadata_removed"`
	MetadataChanged  int                  `json:"metadata_changed"`
	TensorChanges    []GGUFTensorChange   `json:"tensor_changes,omitempty"`
	MetadataChanges  []GGUFMetadataChange `json:"metadata_changes,omitempty"`
}

// GGUFTensorChange omits the missing side for an added or removed tensor.
type GGUFTensorChange struct {
	Name      string   `json:"name"`
	BaseType  string   `json:"base_type,omitempty"`
	OtherType string   `json:"other_type,omitempty"`
	BaseDims  []uint64 `json:"base_dims,omitempty"`
	OtherDims []uint64 `json:"other_dims,omitempty"`
}

// GGUFMetadataChange reports a key as added, removed or changed. Values
// such as tokenizer vocabularies and chat templates are never included.
type GGUFMetadataChange struct {
	Key    string `json:"key"`
	Change string `json:"change"`
}

// CompareGGUF compares two parsed headers by tensor name and metadata key.
// It ignores offsets and descriptor order and never reads tensor contents.
func CompareGGUF(base, other *GGUFFile) GGUFComparison {
	d := GGUFComparison{BaseVersion: base.Version, OtherVersion: other.Version}
	a, baseBytes := comparisonTensors(base)
	b, otherBytes := comparisonTensors(other)
	d.BaseTensorBytes, d.OtherTensorBytes = baseBytes, otherBytes
	if baseBytes != nil && otherBytes != nil {
		delta := *otherBytes - *baseBytes
		d.TensorBytesDelta = &delta
	}
	for len(a) > 0 || len(b) > 0 {
		var before, after *TensorInfo
		switch {
		case len(b) == 0 || len(a) > 0 && a[0].Name < b[0].Name:
			before, a = a[0], a[1:]
			d.TensorsRemoved++
		case len(a) == 0 || b[0].Name < a[0].Name:
			after, b = b[0], b[1:]
			d.TensorsAdded++
		default:
			before, a = a[0], a[1:]
			after, b = b[0], b[1:]
			sameShape := slices.Equal(before.Dims, after.Dims)
			if sameShape && before.DType == after.DType {
				continue
			}
			d.TensorsChanged++
			if !sameShape {
				d.TensorsReshaped++
			}
			if before.DType != after.DType {
				d.TensorsRetyped++
			}
		}
		if len(d.TensorChanges) < ggufChangeLimit {
			var c GGUFTensorChange
			if before != nil {
				c.Name, c.BaseType, c.BaseDims = before.Name, before.DType.String(), slices.Clone(before.Dims)
			}
			if after != nil {
				c.Name, c.OtherType, c.OtherDims = after.Name, after.DType.String(), slices.Clone(after.Dims)
			}
			d.TensorChanges = append(d.TensorChanges, c)
		}
	}

	keys := slices.Collect(maps.Keys(base.Metadata))
	for key := range other.Metadata {
		if _, ok := base.Metadata[key]; !ok {
			keys = append(keys, key)
		}
	}
	slices.Sort(keys)
	for _, key := range keys {
		before, was := base.Metadata[key]
		after, now := other.Metadata[key]
		var change string
		switch {
		case !was:
			change = "added"
			d.MetadataAdded++
		case !now:
			change = "removed"
			d.MetadataRemoved++
		case !equalGGUFMetadata(before, after):
			change = "changed"
			d.MetadataChanged++
		default:
			continue
		}
		if len(d.MetadataChanges) < ggufChangeLimit {
			d.MetadataChanges = append(d.MetadataChanges, GGUFMetadataChange{key, change})
		}
	}
	return d
}

// Sort pointers so a comparison neither copies tensor data nor reorders the
// original descriptors. Repeated names keep their relative order.
func comparisonTensors(g *GGUFFile) ([]*TensorInfo, *int64) {
	tensors := make([]*TensorInfo, len(g.Tensors))
	total := new(int64)
	for i := range g.Tensors {
		tensors[i] = &g.Tensors[i]
		if total != nil {
			_, size, ok := ggufTensorSize(g.Tensors[i])
			if !ok || size > math.MaxInt64-*total {
				total = nil
			} else {
				*total += size
			}
		}
	}
	slices.SortStableFunc(tensors, func(a, b *TensorInfo) int { return strings.Compare(a.Name, b.Name) })
	return tensors, total
}

// Compare floating-point bit patterns so a stored NaN matches itself, even
// in tokenizer score arrays. The parser specializes a few common array types.
func equalGGUFMetadata(a, b MetaValue) bool {
	if a.Kind != b.Kind {
		return false
	}
	switch x := a.Value.(type) {
	case []string:
		y, ok := b.Value.([]string)
		return ok && slices.Equal(x, y)
	case []MetaValue:
		y, ok := b.Value.([]MetaValue)
		return ok && slices.EqualFunc(x, y, equalGGUFMetadata)
	case []float32:
		y, ok := b.Value.([]float32)
		return ok && slices.EqualFunc(x, y, func(v, w float32) bool { return math.Float32bits(v) == math.Float32bits(w) })
	case float32:
		y, ok := b.Value.(float32)
		return ok && math.Float32bits(x) == math.Float32bits(y)
	case float64:
		y, ok := b.Value.(float64)
		return ok && math.Float64bits(x) == math.Float64bits(y)
	default:
		return reflect.DeepEqual(a.Value, b.Value)
	}
}

// WriteText prints change counts and a bounded sample of changed headers.
func (d GGUFComparison) WriteText(w io.Writer) {
	fmt.Fprintf(w, "GGUF header comparison (v%d -> v%d, weights excluded)\n", d.BaseVersion, d.OtherVersion)
	if d.TensorBytesDelta != nil && d.BaseTensorBytes != nil && d.OtherTensorBytes != nil {
		fmt.Fprintf(w, "tensor payload: %d -> %d bytes (%+d)\n", *d.BaseTensorBytes, *d.OtherTensorBytes, *d.TensorBytesDelta)
	} else {
		fmt.Fprintln(w, "tensor payload: unknown")
	}
	fmt.Fprintf(w, "tensors: %d added, %d removed, %d changed (%d reshaped, %d retyped)\n", d.TensorsAdded, d.TensorsRemoved, d.TensorsChanged, d.TensorsReshaped, d.TensorsRetyped)
	describe := func(dtype string, dims []uint64) string {
		if dtype == "" {
			return "-"
		}
		return fmt.Sprintf("%s %v", dtype, dims)
	}
	for _, t := range d.TensorChanges {
		fmt.Fprintf(w, "  %q  %s -> %s\n", t.Name, describe(t.BaseType, t.BaseDims), describe(t.OtherType, t.OtherDims))
	}
	if n := d.TensorsAdded + d.TensorsRemoved + d.TensorsChanged - len(d.TensorChanges); n > 0 {
		fmt.Fprintf(w, "  ... %d more\n", n)
	}
	fmt.Fprintf(w, "metadata: %d added, %d removed, %d changed\n", d.MetadataAdded, d.MetadataRemoved, d.MetadataChanged)
	for _, m := range d.MetadataChanges {
		fmt.Fprintf(w, "  %q  %s\n", m.Key, m.Change)
	}
	if n := d.MetadataAdded + d.MetadataRemoved + d.MetadataChanged - len(d.MetadataChanges); n > 0 {
		fmt.Fprintf(w, "  ... %d more\n", n)
	}
}
