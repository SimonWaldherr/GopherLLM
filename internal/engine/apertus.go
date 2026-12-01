package engine

import (
	"fmt"
	"math"
)

// xieluActivation holds the constrained coefficients for one Apertus layer.
type xieluActivation struct {
	alphaNegative, alphaPositive, beta, epsilon float32
}

func (a *xieluActivation) apply(out, in []float32) {
	for i, x := range in {
		if x > 0 {
			out[i] = a.alphaPositive*x*x + a.beta*x
		} else {
			out[i] = a.alphaNegative*(float32(math.Expm1(float64(min(x, a.epsilon))))-x) + a.beta*x
		}
	}
}

func loadApertusActivations(gguf *GGUFFile, layers int) ([]xieluActivation, error) {
	var params [4][]float32
	for i, key := range [...]string{"xielu.alpha_n", "xielu.alpha_p", "xielu.beta", "xielu.eps"} {
		value := gguf.Metadata[key]
		if scalar, ok := value.AsF32(); ok && finite32(scalar) {
			params[i] = []float32{scalar}
			continue
		}
		values, ok := value.AsF32Array()
		if entries, isArray := value.Value.([]MetaValue); isArray && len(entries) != len(values) {
			ok = false
		}
		if !ok || len(values) != layers {
			return nil, fmt.Errorf("apertus: %s must be a scalar or %d layer coefficients", key, layers)
		}
		for _, coefficient := range values {
			if !finite32(coefficient) {
				return nil, fmt.Errorf("apertus: %s must be finite", key)
			}
		}
		params[i] = values
	}
	at := func(values []float32, layer int) float32 {
		if len(values) == 1 {
			return values[0]
		}
		return values[layer]
	}
	result := make([]xieluActivation, layers)
	for i := range result {
		beta := at(params[2], i)
		alphaNegative := beta + nemotronSoftplus(at(params[0], i))
		if !finite32(alphaNegative) {
			return nil, fmt.Errorf("apertus: layer %d xIELU negative coefficient overflows", i)
		}
		result[i] = xieluActivation{alphaNegative, nemotronSoftplus(at(params[1], i)), beta, at(params[3], i)}
	}
	return result, nil
}
