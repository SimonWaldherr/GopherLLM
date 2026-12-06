package engine

// Split (sharded) GGUF support: llama.cpp's gguf-split tool publishes large
// models (commonly 70B+ downloads) as multiple files named
// "<prefix>-00001-of-00005.gguf", "<prefix>-00002-of-00005.gguf", etc. (1-based
// index in the filename). Every shard carries "split.no" (its own 0-based
// index) and "split.count" (total shard count) metadata; by convention the
// shard with split.no == 0 also carries the model's full metadata (arch,
// tokenizer, rope, ...), while the others carry only their own tensor data
// plus the split keys.
//
// CPU loads use separate mmap views whenever all shards can be mapped. A
// tensor never spans shards, so each TensorInfo can point at its shard's
// data region. Metal backends without per-shard support, and in-memory
// fallbacks for smaller files, use one contiguous copy with rebased offsets.

import (
	"fmt"
	"math"
	"os"
	"reflect"
	"strings"
)

// splitPathPrefix is the inverse of splitShardPath: it recognises
// "<prefix>-NNNNN-of-MMMMM.gguf" (5-digit, zero-padded, as produced by
// llama.cpp's gguf-split and llama_split_path) and returns the shared prefix
// that names the whole shard set. ok is false for anything else.
//
// Only the prefix is consumed by callers — the authoritative shard count comes
// from each shard's split.count metadata, never from the filename — but the two
// numeric fields are still validated, because that validation is the whole
// point of the call: it establishes that the file really was named by
// gguf-split, and therefore that its siblings can be found by feeding the
// prefix back through splitShardPath.
//
// The suffix is anchored to the end of the string and has a fixed length, so
// there is exactly one offset it can occupy and the prefix is unambiguously
// everything before it. (This used to be a regexp with a greedy (.*) prefix
// group, which for the same reason could only ever match at that one offset;
// hand-parsing it keeps regexp — ~458 KB of binary — out of the library's
// dependency closure for this, its single use.)
//
// One deliberate behaviour change from that regexp: '.' does not match '\n'
// without (?s), so a path containing a newline anywhere before the suffix used
// to be rejected. Newlines are legal in POSIX filenames and nothing downstream
// cares (the prefix is only ever concatenated back into sibling paths), so such
// a path is now accepted — the old rejection was an artefact of the regexp
// engine's defaults rather than a rule about how shards may be named.
func splitPathPrefix(path string) (prefix string, ok bool) {
	const suffixLen = len("-NNNNN-of-MMMMM.gguf")
	if len(path) < suffixLen {
		return "", false
	}
	s := path[len(path)-suffixLen:]
	// The extension test is case-sensitive, as the regexp was: gguf-split emits
	// lowercase, and a ".GGUF" sibling would not be found under the name we
	// reconstruct for it anyway.
	if s[0] != '-' || s[6:10] != "-of-" || s[15:] != ".gguf" {
		return "", false
	}
	if !splitFieldIsDigits(s[1:6]) || !splitFieldIsDigits(s[10:15]) {
		return "", false
	}
	return path[:len(path)-suffixLen], true
}

// splitFieldIsDigits stands in for the regexp's \d, which is ASCII-only, and is
// called with the two fixed-width numeric fields of a shard filename. It checks
// the bytes itself rather than round-tripping through strconv.Atoi, which
// accepts a leading '+' or '-' and would let "-0001" pass as a shard number.
func splitFieldIsDigits(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// splitShardPath builds the filename for shard number (1-based) of count,
// given the shared prefix extracted by splitPathPrefix.
func splitShardPath(prefix string, index, count int) string {
	return fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, index, count)
}

// splitInfo reports a parsed GGUF's split.no/split.count metadata. ok is
// false when the file is not part of a split (split.count absent or <= 1).
func splitInfo(gguf *GGUFFile) (no, count int, ok bool) {
	c := gguf.GetU32("split.count", 1)
	if c <= 1 {
		return 0, 0, false
	}
	n := gguf.GetU32("split.no", 0)
	return int(n), int(c), true
}

// splitKeys are stripped from the merged metadata: they describe the shard
// layout, which no longer exists once the shards are merged into one buffer.
var splitKeys = []string{"split.no", "split.count", "split.tensors.count"}

func metalStandardShardViews(arch string) bool {
	switch arch {
	case "llama", "llama2", "llama3", "mistral", "mistral3", "ministral":
		return true
	default:
		return false
	}
}

// splitModelBytes uses the already-open shard size and stats the siblings
// before any fallback could read them into memory.
func splitModelBytes(path string, firstBytes int64, count int) (int64, error) {
	// The on-disk split naming convention has exactly five decimal digits.
	if count < 2 || count > 99999 {
		return 0, fmt.Errorf("split model: split.count=%d is outside the split filename range", count)
	}
	prefix, isSplitFilename := splitPathPrefix(path)
	if !isSplitFilename {
		return 0, fmt.Errorf("model declares split.count=%d but its filename %q does not match the "+
			"<prefix>-NNNNN-of-MMMMM.gguf split convention; rename it to match its sibling shards", count, path)
	}
	var total int64
	for i := 1; i <= count; i++ {
		shardPath := splitShardPath(prefix, i, count)
		size := firstBytes
		if shardPath != path {
			info, err := os.Stat(shardPath)
			if err != nil {
				return 0, fmt.Errorf("split model: failed to stat shard %d/%d (%s): %w", i, count, shardPath, err)
			}
			size = info.Size()
		}
		if size < 0 || size > math.MaxInt64-total {
			return 0, fmt.Errorf("split model: combined file size exceeds int64")
		}
		total += size
	}
	return total, nil
}

// loadSplitRunner assembles the metadata and tensor descriptors for the
// shard set. It owns every mapping on entry and transfers the live mappings
// to the Runner when weights borrow them.
func loadSplitRunner(path string, firstGGUF *GGUFFile, firstMmap *MmapFile, options LoadOptions, capacity uint64) (*Runner, int64, error) {
	type shard struct {
		gguf *GGUFFile
		mmap *MmapFile
		no   int
		path string
	}
	var shards []shard
	keepMappings := false
	defer func() {
		if keepMappings {
			return
		}
		for _, s := range shards {
			if s.mmap != nil && s.mmap != firstMmap {
				_ = s.mmap.Close()
			}
		}
		_ = firstMmap.Close()
	}()

	_, count, _ := splitInfo(firstGGUF)
	estimatedBytes, err := splitModelBytes(path, int64(firstMmap.Len()), count)
	if err != nil {
		return nil, 0, err
	}
	options = admitMappedModel(options, modelLoadBytes(estimatedBytes, options), capacity)
	if estimatedBytes > math.MaxInt {
		return nil, 0, fmt.Errorf("split model: combined file size exceeds host integer size")
	}

	prefix, _ := splitPathPrefix(path)
	shards = make([]shard, count)
	littleBit, allMapped := false, true
	firstUsed := false
	var modelBytes int64
	initialArch, _ := ResolveArchitecture(firstGGUF)
	requireMapping := options.OutOfCore || initialArch == qwen4Arch
	for i := 1; i <= count; i++ {
		shardPath := splitShardPath(prefix, i, count)
		mm, g := firstMmap, firstGGUF
		if shardPath == path {
			firstUsed = true
		} else {
			var err error
			mm, err = openModelMapping(shardPath, requireMapping)
			if err != nil {
				return nil, 0, fmt.Errorf("split model: failed to open shard %d/%d (%s): %w", i, count, shardPath, err)
			}
			shards[i-1].mmap = mm
			g, err = ParseGGUFQuiet(mm.Bytes())
			if err != nil {
				return nil, 0, fmt.Errorf("split model: failed to parse shard %d/%d (%s): %w", i, count, shardPath, err)
			}
		}
		if g.DataOffset > mm.Len() {
			return nil, 0, fmt.Errorf("split model: shard %d has a data offset past EOF", i)
		}
		if int64(mm.Len()) > math.MaxInt-modelBytes {
			return nil, 0, fmt.Errorf("split model: combined file size exceeds host integer size")
		}
		modelBytes += int64(mm.Len())
		if i == 1 && !requireMapping {
			// A continuation shard may omit the architecture metadata.
			firstArch, _ := ResolveArchitecture(g)
			requireMapping = firstArch == qwen4Arch
		}
		littleBit = littleBit || hasLittleBitGGUF(g)
		allMapped = allMapped && mm.IsMapped()
		no, shardCount, ok := splitInfo(g)
		if !ok || shardCount != count {
			no = i - 1 // tolerate a shard missing/mismatching its own split metadata; filename order still wins
		}
		shards[i-1] = shard{gguf: g, mmap: mm, no: no, path: shardPath}
	}
	if modelBytes != estimatedBytes {
		options = admitMappedModel(options, modelLoadBytes(modelBytes, options), capacity)
	}
	if options.OutOfCore && !allMapped {
		return nil, 0, fmt.Errorf("out-of-core loading requires an OS memory map for every shard")
	}

	// Order shards by their declared split.no (0-based) rather than trusting
	// filename order alone, in case a producer numbered them unconventionally.
	byNo := make([]shard, count)
	for _, s := range shards {
		if s.no < 0 || s.no >= count {
			return nil, 0, fmt.Errorf("split model: shard %s declares split.no=%d out of range [0,%d)", path, s.no, count)
		}
		if byNo[s.no].mmap != nil {
			return nil, 0, fmt.Errorf("split model: duplicate split.no=%d", s.no)
		}
		byNo[s.no] = s
	}
	if littleBit {
		first := byNo[0].gguf
		var totalTensors uint64
		for _, shard := range byNo {
			totalTensors += uint64(len(shard.gguf.Tensors))
		}
		for i, shard := range byNo {
			no, shardCount, ok := splitInfo(shard.gguf)
			_, hasNo := shard.gguf.Metadata["split.no"].AsU32()
			if !ok || !hasNo || no != i || shardCount != count {
				return nil, 0, fmt.Errorf("LittleBit GGUF: inconsistent split metadata for shard %d", i+1)
			}
			if declared, exists := shard.gguf.Metadata["split.tensors.count"]; exists {
				if n, valid := declared.AsU32(); !valid || uint64(n) != totalTensors {
					return nil, 0, fmt.Errorf("LittleBit GGUF: incorrect split.tensors.count in shard %d", i+1)
				}
			}
			for k, v := range shard.gguf.Metadata {
				if strings.HasPrefix(k, littleBitNamespace) && !reflect.DeepEqual(v, first.Metadata[k]) {
					return nil, 0, fmt.Errorf("LittleBit GGUF: inconsistent %s in shard %d", k, i+1)
				}
			}
		}
	}

	arch, _ := ResolveArchitecture(byNo[0].gguf)
	inkling := arch == inklingArch
	metalStandardShards := metalStandardShardViews(arch)
	metalShardViews := metalStandardShards || littleBit || inkling || arch == "mistral4" || arch == ergoArch || arch == qwen4Arch
	widensScalars := modelWidensMappedScalars(arch, byNo[0].gguf)
	mergesShards := !allMapped || (options.UseMetal && !metalShardViews)
	if !options.OutOfCore && (widensScalars || mergesShards) {
		workingBytes := modelLoadBytes(modelBytes, options)
		for _, s := range byNo {
			if mergesShards {
				workingBytes = addModelBytes(workingBytes, int64(s.mmap.Len()-s.gguf.DataOffset))
			}
			if widensScalars {
				workingBytes = addModelBytes(workingBytes, mappedScalarExpansion(s.gguf, s.mmap.Len()))
			}
		}
		options = admitMappedModel(options, workingBytes, capacity)
		if options.OutOfCore && !allMapped {
			return nil, 0, fmt.Errorf("out-of-core loading requires an OS memory map for every shard")
		}
	}
	if arch == qwen4Arch && !allMapped {
		return nil, 0, fmt.Errorf("Qwen4 requires mapped weights for every shard")
	}
	if arch == ergoArch && !allMapped {
		return nil, 0, fmt.Errorf("ergo: split GGUF weights require a memory map for every shard")
	}
	if allMapped && (!options.UseMetal || metalShardViews) {
		var shardedTensors []TensorInfo
		var metadata map[string]MetaValue
		var metalShards [][]byte
		var pleShard shard
		var pleFileOffset int64
		readPLEFromSSD := arch == qwen4Arch && qwen4PLESSDEnabled()
		for _, s := range byNo {
			region := s.mmap.Bytes()[s.gguf.DataOffset:]
			if options.UseMetal && metalStandardShards {
				metalShards = append(metalShards, s.mmap.Bytes())
			}
			for _, t := range s.gguf.Tensors {
				if readPLEFromSSD && t.Name == qwen4PLETableName {
					pleShard = s
					pleFileOffset = int64(s.gguf.DataOffset) + int64(t.Offset)
				}
				// Offset stays relative to this shard's tensor region; the
				// Shard view is what tensorContainer resolves against.
				t.Shard = region
				shardedTensors = append(shardedTensors, t)
			}
			if s.no == 0 {
				metadata = make(map[string]MetaValue, len(s.gguf.Metadata))
				for k, v := range s.gguf.Metadata {
					metadata[k] = v
				}
			}
		}
		if metadata == nil {
			return nil, 0, fmt.Errorf("split model %s: no shard declares split.no=0 (no shard carries full model metadata)", path)
		}
		for _, k := range splitKeys {
			delete(metadata, k)
		}
		combined := &GGUFFile{Metadata: metadata, Tensors: shardedTensors, DataOffset: 0, Version: firstGGUF.Version}
		// Every borrowed slice points into a live mapping the Runner owns.
		r, err := runnerFromParsedGGUF(nil, combined, true, options, metalShards...)
		if err != nil {
			return nil, 0, err
		}
		if readPLEFromSSD && r.qwen4.ple.enabled() {
			if err := r.qwen4.ple.openSSD(pleShard.path, pleFileOffset, pleShard.mmap); err != nil {
				_ = r.Close()
				return nil, 0, err
			}
		}
		for i, s := range byNo {
			if i == 0 && arch == qwen4Arch {
				r.mappedFile = s.mmap
				continue
			}
			r.extraMappedFiles = append(r.extraMappedFiles, s.mmap)
		}
		r.prepareInklingMetal(options)
		if !firstUsed {
			_ = firstMmap.Close()
		}
		keepMappings = true
		return r, modelBytes, nil
	}

	totalBytes := 0
	for _, s := range byNo {
		regionBytes := len(s.mmap.Bytes()) - s.gguf.DataOffset
		if regionBytes > math.MaxInt-totalBytes {
			return nil, 0, fmt.Errorf("split model: combined tensor regions exceed host integer size")
		}
		totalBytes += regionBytes
	}
	merged := make([]byte, 0, totalBytes)
	mergedTensors := make([]TensorInfo, 0)
	var metadata map[string]MetaValue
	for _, s := range byNo {
		base := uint64(len(merged))
		tensorRegion := s.gguf.DataOffset
		merged = append(merged, s.mmap.Bytes()[tensorRegion:]...)
		for _, t := range s.gguf.Tensors {
			t.Offset += base
			mergedTensors = append(mergedTensors, t)
		}
		if s.no == 0 {
			metadata = make(map[string]MetaValue, len(s.gguf.Metadata))
			for k, v := range s.gguf.Metadata {
				metadata[k] = v
			}
		}
	}
	if metadata == nil {
		return nil, 0, fmt.Errorf("split model %s: no shard declares split.no=0 (no shard carries full model metadata)", path)
	}
	for _, k := range splitKeys {
		delete(metadata, k)
	}

	combined := &GGUFFile{Metadata: metadata, Tensors: mergedTensors, DataOffset: 0, Version: firstGGUF.Version}
	// The merged buffer is a fresh Go allocation the returned Runner's
	// weights keep alive by reference, so borrowing from it is safe — except
	// under Metal, which must never retain a C pointer into Go heap memory
	// (only real OS mappings qualify for bytesNoCopy).
	r, err := runnerFromParsedGGUF(merged, combined, !options.UseMetal || inkling, options)
	if err != nil {
		return nil, 0, err
	}
	r.prepareInklingMetal(options)
	return r, modelBytes, nil
}
