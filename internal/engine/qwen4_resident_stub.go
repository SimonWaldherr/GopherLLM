//go:build !darwin || !cgo || !metal

package engine

type qwen4ResidentGraph struct{}

func prepareQwen4Resident(Config, *qwen4Weights, bool, bool) *qwen4ResidentGraph { return nil }
func (*qwen4ResidentGraph) close()                                               {}
func (*qwen4ResidentGraph) admitsRequest() bool                                  { return false }
func qwen4ResidentAutoAvailable() bool                                           { return false }

type qwen4ResidentDecode struct{}

func (*qwen4ResidentDecode) reset()                        {}
func (*qwen4ResidentDecode) rewind()                       {}
func (*qwen4ResidentDecode) count() int                    { return 0 }
func (*qwen4ResidentDecode) benchmarkStats(map[string]any) {}

func (*Runner) restoreQwen4CPU(*KVCache, *DecodeBuffer) {}
func (*Runner) prepareQwen4GPUDecode(*KVCache)          {}

func (*Runner) tryQwen4Resident(*KVCache, *DecodeBuffer, uint32, int, []uint32, float32, *[]float32) (uint32, bool) {
	return 0, false
}
