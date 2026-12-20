package engine

import (
	"io"
	"os"
	"slices"
	"testing"
)

// Optional regression against released tokenizer data. A GGUF header suffices.
// Expected suffixes from llama-tokenize --no-bos --ids on the user text
// followed by each checkpoint's end-of-turn and generation prefix.
func TestReleasedChatSuffix(t *testing.T) {
	for _, tc := range []struct {
		env    string
		arch   string
		suffix []uint32
	}{
		{"GOPHERLLM_NEMOCHONK_GGUF", nemoChonkArch, []uint32{4359, 9730, 1032, 17838, 1032, 1049, 6076, 1046, 3339, 2083, 11101, 1046, 4}},
		{"GOPHERLLM_MUSE_GGUF", museArch, []uint32{100063, 220, 11180, 220, 1990, 37, 26, 11680, 11518, 26, 200008, 200022, 140680}},
		{"GOPHERLLM_QUOKKA_GGUF", quokkaArch, []uint32{1596, 2224, 220, 7262, 220, 16, 24, 24, 24, 13, 1049, 579, 6699, 13, 248046, 198, 248045, 74455, 198, 248068, 198}},
		{"GOPHERLLM_RELIC_GGUF", "relic", []uint32{4498, 6213, 1220, 8814, 4540, 1013, 2095, 1715, 6757, 1013, 11, 1198, 10, 1576, 13508, 1198}},
		{"GOPHERLLM_MINICPM5_GGUF", miniCPM5Arch, []uint32{1741, 2093, 242, 7961, 242, 1062, 46, 35, 861, 468, 5741, 35, 130073, 220, 130072, 130071, 220}},
	} {
		t.Run(tc.arch, func(t *testing.T) {
			path := os.Getenv(tc.env)
			if path == "" {
				t.Skipf("set %s to a released GGUF or its header", tc.env)
			}
			file, err := os.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			data, err := io.ReadAll(io.LimitReader(file, 32<<20))
			if err != nil {
				t.Fatal(err)
			}
			model, err := ParseGGUF(data)
			if err != nil {
				t.Fatal(err)
			}
			arch, _ := ResolveArchitecture(model)
			if arch != tc.arch && !(relicFamily(arch) && relicFamily(tc.arch)) {
				t.Fatalf("unexpected architecture %s", arch)
			}
			tok, err := TokenizerFromMetadata(model.Metadata)
			if err != nil {
				t.Fatal(err)
			}
			r := Runner{arch: arch, tok: tok, gguf: model}
			got := r.renderMessages([]ChatMessage{UserMessage("We're  testing 1999. It's fine.")}, "", nil)
			tail := got[max(0, len(got)-len(tc.suffix)):]
			if tc.arch == nemoChonkArch {
				// BOS, default high reasoning settings and [INST].
				prefix := []uint32{1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3}
				if !slices.Equal(got, append(prefix, tc.suffix...)) {
					t.Fatalf("unexpected Nano prompt: %v", got)
				}
			}
			if !slices.Equal(tail, tc.suffix) {
				t.Fatalf("got %v, want %v", tail, tc.suffix)
			}
		})
	}
}
