package engine

import (
	"os"
	"runtime"

	"github.com/SimonWaldherr/GopherLLM/internal/cpuinfo"
)

var bulkAttentionScoreMode = os.Getenv("GOPHERLLM_ARM64_BULK_ATTENTION_SCORES")
var bulkAttentionScoresAuto = cpuinfo.HostCPUBrand() == "Apple M2 Max"

func useBulkAttentionScores(minRows, rows int) bool {
	return runtime.GOARCH == "arm64" && (bulkAttentionScoreMode == "1" ||
		(bulkAttentionScoreMode != "0" && bulkAttentionScoresAuto && rows >= minRows))
}
