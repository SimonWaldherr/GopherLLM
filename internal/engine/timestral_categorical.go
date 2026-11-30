package engine

import "math"

func (m *TimestralModel) encodeCategorical(req TimestralRequest) TimestralRequest {
	if len(req.CategoricalPastCovariates) == 0 && len(req.CategoricalKnownCovariates) == 0 {
		return req
	}

	var target []float64
	if len(req.Context) == 1 {
		history := req.Context[0]
		target = make([]float64, len(history))
		start := max(0, len(history)-m.config.ContextLength)
		last := math.NaN()
		for i, value := range history {
			if finite32(value) && (req.ObservationMask == nil || req.ObservationMask[0][i]) {
				last = float64(value)
			}
			// Leading gaps and values outside the context window do not
			// contribute to category means. Other gaps are forward filled.
			target[i] = last
			if i < start {
				target[i] = math.NaN()
			}
		}
	}

	req.PastCovariates = appendTimestralCategoryRows(req.PastCovariates, req.CategoricalPastCovariates, target)
	req.KnownCovariates = appendTimestralCategoryRows(req.KnownCovariates, req.CategoricalKnownCovariates, target)
	return req
}

func appendTimestralCategoryRows(numeric [][]float32, categorical [][]float64, target []float64) [][]float32 {
	if len(categorical) == 0 {
		return numeric
	}
	out := make([][]float32, len(numeric)+len(categorical))
	copy(out, numeric)
	for i, row := range categorical {
		out[len(numeric)+i] = encodeTimestralCategoryRow(row, target)
	}
	return out
}

type timestralCategoryStats struct {
	sum   float64
	count int
}

func encodeTimestralCategoryRow(codes, target []float64) []float32 {
	output := make([]float32, len(codes))
	// With several target variates the official forecaster uses raw codes.
	if target == nil {
		for i, value := range codes {
			output[i] = float32(value)
		}
		return output
	}

	var all, missing timestralCategoryStats
	categories := make(map[float64]timestralCategoryStats)
	for i, value := range target {
		if math.IsNaN(value) {
			continue
		}
		all.sum += value
		all.count++
		code := codes[i]
		if math.IsNaN(code) {
			missing.sum += value
			missing.count++
		} else {
			stats := categories[code]
			stats.sum += value
			stats.count++
			categories[code] = stats
		}
	}

	// Add one observation at the series mean to every category. A code
	// absent in the history therefore receives the series mean.
	mean := all.sum / float64(max(all.count, 1))
	for i, code := range codes {
		stats := categories[code]
		if math.IsNaN(code) {
			if i < len(target) && math.IsNaN(target[i]) {
				output[i] = float32(math.NaN())
				continue
			}
			stats = missing
		}
		output[i] = float32((stats.sum + mean) / float64(stats.count+1))
	}
	return output
}
