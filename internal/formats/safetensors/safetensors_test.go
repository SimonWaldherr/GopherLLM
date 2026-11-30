package safetensors

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"
)

func testContainer(header string, raw ...byte) []byte {
	p := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	return append(append(p, header...), raw...)
}

func TestBorrowTensorBytes(t *testing.T) {
	s, err := Parse(testContainer(`{"codes":{"dtype":"I8","shape":[2],"data_offsets":[0,2]},"value":{"dtype":"BF16","shape":[],"data_offsets":[2,4]}}`, 128, 127, 0x80, 0x3f))
	if err != nil {
		t.Fatal(err)
	}
	p, err := s.Bytes("codes")
	if err != nil || len(p) != 2 || cap(p) != 2 || p[0] != 128 || p[1] != 127 || &p[0] != &s.Data[s.DataOffset] {
		t.Fatalf("borrowed codes = %v, %v", p, err)
	}
	if v, err := s.F32("value"); err != nil || len(v) != 1 || v[0] != 1 {
		t.Fatalf("BF16 scalar = %v, %v", v, err)
	}
	if _, err := s.F32("codes"); err == nil {
		t.Fatal("accepted I8 without quantization parameters")
	}
}

func TestRejectMalformedTensor(t *testing.T) {
	for name, tensor := range map[string]string{
		"negative dimension": `"shape":[-1],"data_offsets":[0,0]`,
		"overflowing shape":  fmt.Sprintf(`"shape":[%d,2],"data_offsets":[0,1]`, math.MaxInt),
		"short offsets":      `"shape":[1],"data_offsets":[0]`,
		"negative offset":    `"shape":[1],"data_offsets":[-1,0]`,
		"reversed range":     `"shape":[1],"data_offsets":[1,0]`,
		"oversized offset":   `"shape":[1],"data_offsets":[0,2]`,
		"wrong size":         `"shape":[2],"data_offsets":[0,1]`,
	} {
		t.Run(name, func(t *testing.T) {
			s, err := Parse(testContainer(`{"x":{"dtype":"I8",`+tensor+`}}`, 1))
			if err == nil {
				_, err = s.Bytes("x")
			}
			if err == nil {
				t.Fatal("accepted malformed tensor")
			}
		})
	}
}
