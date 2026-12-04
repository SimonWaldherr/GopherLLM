package engine

import "os"

const (
	metalF16AutoMinKVLen = 4096
	metalDenseMaxKVLen   = 16384
)

func kvF16Setting() string {
	switch value := os.Getenv("GOPHERLLM_KV_F16"); value {
	case "0", "1", "auto":
		return value
	default:
		return ""
	}
}

func (r *Runner) enableAutoMetalKV() {
	setting := kvF16Setting()
	r.autoMetalKV = (setting == "" || setting == "auto") && r.metalKVAutoEligible()
}

func (r *Runner) generationKVFormat(cacheLen int, allowI8 bool) (kvFormat, bool) {
	preferred := desiredKVFormat(allowI8)
	setting := kvF16Setting()
	auto := r.autoMetalKV || setting == "auto"
	eligible := auto && preferred != kvI8 && (setting == "" || setting == "auto") && r.metalKVAutoEligible()
	return chooseGenerationKVFormat(preferred, setting, eligible, cacheLen)
}

func chooseGenerationKVFormat(preferred kvFormat, setting string, eligible bool, cacheLen int) (kvFormat, bool) {
	if preferred == kvI8 {
		return kvI8, false
	}
	switch setting {
	case "0":
		return kvF32, false
	case "1":
		if kvF16Available() {
			return kvF16, false
		}
		return kvF32, false
	}
	if eligible {
		if cacheLen >= metalF16AutoMinKVLen && cacheLen <= metalDenseMaxKVLen {
			return kvF16, true
		}
		return kvF32, false
	}
	return preferred, false
}
