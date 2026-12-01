package engine

import (
	"context"
	"fmt"
	"math"
	"slices"
)

type timestralHistory struct {
	values, future  []float32
	observed, known []bool
	role            timestralRole
}

// Forecast blocks are consumed before the next block writes scratch. Only the
// final quantile arrays belong to the result, so both signed passes can share
// this request-local storage without retaining it on the loaded model.
type timestralForecastScratch struct {
	patchInput, patchOutput, hidden, headInput, raw timestralMatrix
	projection                                      timestralProjectionScratch
	transformer                                     timestralTransformerScratch
}

// Forecast applies the standard Timestral symmetric forecast and nonnegative
// clipping. Requests contain one group of jointly modeled target rows.
func (m *TimestralModel) Forecast(ctx context.Context, req TimestralRequest) (TimestralForecast, error) {
	if err := ctx.Err(); err != nil {
		return TimestralForecast{}, err
	}
	if err := m.validateRequest(req); err != nil {
		return TimestralForecast{}, err
	}
	if len(req.CategoricalPastCovariates)+len(req.CategoricalKnownCovariates) > 0 {
		req = m.encodeCategorical(req)
	}
	var scratch timestralForecastScratch
	base, err := m.forecastPass(ctx, req, 1, &scratch)
	if err != nil {
		return TimestralForecast{}, err
	}
	mirrored, err := m.forecastPass(ctx, req, -1, &scratch)
	if err != nil {
		return TimestralForecast{}, err
	}
	out := TimestralForecast{
		QuantileLevels: slices.Clone(m.config.Quantiles),
		Quantiles:      base,
		Median:         audioMatrixRows(len(req.Context), req.PredictionLength),
	}
	for i, steps := range out.Quantiles {
		clip := false
		for j, v := range req.Context[i] {
			if !finite32(v) || (req.ObservationMask != nil && !req.ObservationMask[i][j]) {
				continue
			}
			clip = v >= 0
			if !clip {
				break
			}
		}
		for t, quantiles := range steps {
			for j, q := range quantiles {
				v := float32((float64(q) - float64(mirrored[i][t][len(quantiles)-1-j])) * .5)
				if clip {
					v = max(0, v)
				}
				quantiles[j] = v
			}
			out.Median[i][t] = quantiles[m.median]
		}
	}
	return out, nil
}

func (m *TimestralModel) validateRequest(r TimestralRequest) error {
	c := m.config
	if len(r.Context) == 0 || len(r.Context[0]) == 0 {
		return fmt.Errorf("timestral: at least one observation slot is required")
	}
	if r.PredictionLength < 1 || r.PredictionLength > 65536 {
		return fmt.Errorf("timestral: prediction_length must be in [1, 65536]")
	}
	t := len(r.Context[0])
	if t > math.MaxInt-r.PredictionLength {
		return fmt.Errorf("timestral: context plus prediction_length exceeds the maximum length")
	}
	rows := len(r.Context) + len(r.PastCovariates) + len(r.KnownCovariates) +
		len(r.CategoricalPastCovariates) + len(r.CategoricalKnownCovariates)
	if rows > 128 || len(r.Context)*r.PredictionLength > (4<<20)/len(c.Quantiles) {
		return fmt.Errorf("timestral: too many rows or forecast values")
	}
	if r.ObservationMask != nil && len(r.ObservationMask) != len(r.Context) {
		return fmt.Errorf("timestral: observation_mask must match context")
	}
	for i, row := range r.Context {
		if len(row) != t || (r.ObservationMask != nil && len(r.ObservationMask[i]) != t) {
			return fmt.Errorf("timestral: context and observation_mask rows must have length %d", t)
		}
	}
	if rows > len(r.Context) && !c.Covariates {
		return fmt.Errorf("timestral: checkpoint does not support covariates")
	}
	if len(r.KnownCovariates)+len(r.CategoricalKnownCovariates) > 0 && !c.supportsKnownCovariates() {
		return fmt.Errorf("timestral: checkpoint does not support known-future covariates")
	}
	for _, spec := range []struct {
		name string
		rows [][]float32
		want int
	}{
		{"past_covariates", r.PastCovariates, t},
		{"known_covariates", r.KnownCovariates, t + r.PredictionLength},
	} {
		for _, row := range spec.rows {
			if len(row) != spec.want {
				return fmt.Errorf("timestral: %s rows must have length %d", spec.name, spec.want)
			}
			for _, value := range row {
				if math.IsInf(float64(value), 0) {
					return fmt.Errorf("timestral: %s contains infinity", spec.name)
				}
			}
		}
	}
	for _, spec := range []struct {
		name string
		rows [][]float64
		want int
	}{
		{"categorical_past_covariates", r.CategoricalPastCovariates, t},
		{"categorical_known_covariates", r.CategoricalKnownCovariates, t + r.PredictionLength},
	} {
		for _, row := range spec.rows {
			if len(row) != spec.want {
				return fmt.Errorf("timestral: %s rows must have length %d", spec.name, spec.want)
			}
			for _, value := range row {
				if math.IsInf(value, 0) || (len(r.Context) > 1 && math.Abs(value) > math.MaxFloat32) {
					return fmt.Errorf("timestral: %s contains an out-of-range category code", spec.name)
				}
			}
		}
	}
	return nil
}

func timestralHistoryOf(values []float32, mask []bool, contextLength, patchSize, end int, role timestralRole, sign float32) timestralHistory {
	start := max(0, end-contextLength)
	remaining := end - start
	padding := (patchSize - remaining%patchSize) % patchSize
	h := timestralHistory{
		values:   make([]float32, padding+remaining),
		observed: make([]bool, padding+remaining), role: role,
	}
	for j, v := range values[start:end] {
		if finite32(v) && (mask == nil || mask[start+j]) {
			h.values[padding+j] = v * sign
			h.observed[padding+j] = true
		}
	}
	if role == timestralKnown {
		h.future = make([]float32, len(values)-end)
		h.known = make([]bool, len(h.future))
		for j, v := range values[end:] {
			if finite32(v) {
				h.future[j], h.known[j] = v*sign, true
			}
		}
	}
	return h
}

func (m *TimestralModel) forecastPass(ctx context.Context, req TimestralRequest, sign float32, scratch *timestralForecastScratch) ([][][]float32, error) {
	c := m.config
	length, horizon := len(req.Context[0]), req.PredictionLength
	rows := make([]timestralHistory, 0, len(req.Context)+len(req.PastCovariates)+len(req.KnownCovariates))
	out := make([][][]float32, len(req.Context))
	caps := make([][2]float32, len(out))
	for i, series := range req.Context {
		var mask []bool
		if req.ObservationMask != nil {
			mask = req.ObservationMask[i]
		}
		row := timestralHistoryOf(series, mask, c.ContextLength, c.PatchSize, length, timestralTarget, sign)
		caps[i] = timestralForecastCap(row.values, row.observed, c.MinimumScale)
		rows = append(rows, row)
		out[i] = audioMatrixRows(horizon, len(c.Quantiles))
	}
	for _, series := range req.PastCovariates {
		rows = append(rows, timestralHistoryOf(series, nil, c.ContextLength, c.PatchSize, length, timestralPast, sign))
	}
	for _, series := range req.KnownCovariates {
		rows = append(rows, timestralHistoryOf(series, nil, c.ContextLength, c.PatchSize, length, timestralKnown, sign))
	}

	perBlock := min(32, c.BlockSize) * c.PatchSize
	for start := 0; start < horizon; start += perBlock {
		steps := min(perBlock, horizon-start)
		patches := (steps + c.PatchSize - 1) / c.PatchSize
		block, err := m.forecastBlock(ctx, rows, len(out), start, patches, scratch)
		if err != nil {
			return nil, err
		}
		for i, result := range block {
			for j, values := range result[:steps] {
				for k, value := range values {
					if !finite32(value) {
						return nil, fmt.Errorf("timestral: non-finite forecast at target %d, step %d", i, start+j)
					}
					out[i][start+j][k] = min(caps[i][1], max(caps[i][0], value))
				}
			}
		}
		if start+steps < horizon {
			for i := range rows {
				rows[i].feed(start, steps, c.ContextLength, block, i, m.median)
			}
		}
	}
	return out, nil
}

func (row *timestralHistory) feed(start, step, cap int, block [][][]float32, i, median int) {
	if drop := len(row.values) + step - cap; drop > 0 {
		if drop >= len(row.values) {
			row.values, row.observed = row.values[:0], row.observed[:0]
		} else {
			copy(row.values, row.values[drop:])
			copy(row.observed, row.observed[drop:])
			row.values, row.observed = row.values[:len(row.values)-drop], row.observed[:len(row.observed)-drop]
		}
	}
	// A block can be wider than a checkpoint's context window.
	offset := max(0, step-cap)
	for j := offset; j < step; j++ {
		var value float32
		var observed bool
		switch row.role {
		case timestralTarget:
			value, observed = block[i][j][median], true
			if !finite32(value) || math.Abs(float64(value)) >= 1e30 {
				value = 0
			}
		case timestralKnown:
			value, observed = row.future[start+j], row.known[start+j]
		}
		row.values = append(row.values, value)
		row.observed = append(row.observed, observed)
	}
}

type timestralMoments struct {
	n, mean, m2 float64
}

func (m *timestralMoments) add(value float64) {
	m.n++
	delta := value - m.mean
	m.mean += delta / m.n
	m.m2 += delta * (value - m.mean)
}

func (m timestralMoments) scale(minimum float32) float64 {
	return max(float64(minimum), math.Sqrt(max(0, m.m2)/max(1, m.n-1)))
}

func timestralForecastCap(values []float32, observed []bool, minimum float32) [2]float32 {
	lo, hi := float32(math.MaxFloat32), float32(-math.MaxFloat32)
	var moments timestralMoments
	for i, v := range values {
		if observed[i] {
			lo, hi = min(lo, v), max(hi, v)
			moments.add(float64(v))
		}
	}
	if moments.n == 0 {
		lo, hi = 0, 0
	}
	margin := 1e4 * moments.scale(minimum)
	return [2]float32{
		float32(max(-math.MaxFloat32, float64(lo)-margin)),
		float32(min(math.MaxFloat32, float64(hi)+margin)),
	}
}

func (m *TimestralModel) forecastBlock(ctx context.Context, rows []timestralHistory, targets, offset, patches int, scratch *timestralForecastScratch) ([][][]float32, error) {
	c := m.config
	ps := c.PatchSize
	layout := timestralLayout{
		context: len(rows[0].values) / ps,
		roles:   make([]timestralRole, len(rows)), valid: make([][]bool, len(rows)),
	}
	layout.encoder = layout.context
	if len(rows) > targets {
		layout.encoder += patches
	}
	layout.slots = layout.encoder + patches
	if len(rows)*layout.slots > (8<<20)/max(c.Hidden, c.Dim) {
		return nil, fmt.Errorf("timestral: too many rows for this context and checkpoint size")
	}
	patchRows := len(rows) * layout.encoder
	patchIn := scratch.patchInput.resize(patchRows, 2*ps, true)
	contextStats := make([]timestralMoments, targets)
	layout.first = layout.encoder
	for i, row := range rows {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		layout.roles[i] = row.role
		layout.valid[i] = make([]bool, layout.encoder)
		m.encodePatches(row, offset, layout, patchIn[i*layout.encoder:(i+1)*layout.encoder], layout.valid[i], &layout.first)
		if i < targets {
			for j, value := range row.values {
				if row.observed[j] {
					contextStats[i].add(float64(value))
				}
			}
		}
	}
	if layout.first == layout.encoder {
		layout.first = 0
	}
	patchOut := scratch.patchOutput.resize(patchRows, c.Dim, false)
	m.patch.batch(patchIn, patchOut, &scratch.projection)
	full := scratch.hidden.resize(len(rows)*layout.slots, c.Dim, false)
	for i := range rows {
		series := full[i*layout.slots : (i+1)*layout.slots]
		for j := range layout.encoder {
			copy(series[j], patchOut[i*layout.encoder+j])
		}
		for j := layout.encoder; j < layout.slots; j++ {
			copy(series[j], m.query)
		}
	}
	if err := m.transformer(ctx, layout, full, &scratch.transformer); err != nil {
		return nil, err
	}
	headIn := scratch.headInput.resize(targets*patches, c.Dim, false)
	for i := range targets {
		for j := range patches {
			rmsNormInto(full[i*layout.slots+layout.encoder+j], m.norm, c.Epsilon, &headIn[i*patches+j])
		}
	}
	nq := len(c.Quantiles)
	raw := scratch.raw.resize(targets*patches, ps*nq, false)
	m.head.batch(headIn, raw, &scratch.projection)
	out := make([][][]float32, targets)
	for i := range out {
		out[i] = make([][]float32, patches*ps)
		for j := range patches {
			patch := raw[i*patches+j]
			for k := range ps {
				out[i][j*ps+k] = patch[k*nq : (k+1)*nq]
				m.orderQuantiles(out[i][j*ps+k])
			}
		}
		m.restoreScale(out[i], contextStats[i])
	}
	return out, nil
}

func (m *TimestralModel) encodePatches(row timestralHistory, offset int, l timestralLayout, out [][]float32, valid []bool, first *int) {
	ps := m.config.PatchSize
	var moments timestralMoments
	var binary bool
	// A known covariate is normalized over the entire current window.
	if row.role == timestralKnown {
		binary = true
		for i := range l.encoder * ps {
			if v, ok := row.value(i, offset); ok {
				moments.add(float64(v))
				binary = binary && (v == 0 || v == 1)
			}
		}
		binary = binary && moments.n > 0
	}
	started := false
	for i, patch := range out {
		patchObserved := false
		for j := range ps {
			value, observed := row.value(i*ps+j, offset)
			if observed {
				patchObserved = true
				patch[j] = value
				if row.role != timestralKnown {
					moments.add(float64(value))
				}
			} else {
				patch[ps+j] = 1
			}
		}
		if patchObserved {
			*first = min(*first, i)
			started = true
		}
		valid[i] = patchObserved || (started && m.config.AttendMissing)
		mean, scale := float32(moments.mean), float32(moments.scale(m.config.MinimumScale))
		if row.role == timestralKnown {
			scale = max(m.config.MinimumScale, float32(math.Sqrt(max(0, moments.m2)/max(1, moments.n))))
		}
		if binary {
			mean, scale = 0, 1
		}
		for j := range ps {
			if patch[ps+j] == 0 {
				x := (patch[j] - mean) / max(scale, 0x1p-23)
				if m.config.Asinh && !binary {
					x = float32(math.Asinh(float64(x)))
				}
				patch[j] = x
			}
		}
	}
}

func (row timestralHistory) value(i, offset int) (float32, bool) {
	if i < len(row.values) {
		return row.values[i], row.observed[i]
	}
	j := offset + i - len(row.values)
	if j < len(row.future) {
		return row.future[j], row.known[j]
	}
	return 0, false
}

func timestralSoftplus(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

func (m *TimestralModel) orderQuantiles(q []float32) {
	c := m.config
	mid := q[m.median]
	var width float32
	for i := m.median + 1; i < len(q); i++ {
		width += c.QuantileWidth * float32(c.Quantiles[i]-c.Quantiles[i-1]) * timestralSoftplus(q[i])
		q[i] = min(math.MaxFloat32, mid+width)
	}
	width = 0
	for i := m.median - 1; i >= 0; i-- {
		width += c.QuantileWidth * float32(c.Quantiles[i+1]-c.Quantiles[i]) * timestralSoftplus(q[i])
		q[i] = max(-math.MaxFloat32, mid-width)
	}
}

func (m *TimestralModel) restoreScale(steps [][]float32, moments timestralMoments) {
	ps := m.config.PatchSize
	offset, limit := moments.mean, math.Sqrt(math.MaxFloat32)*1e-3
	baseMean, baseScale := float32(moments.mean), float32(moments.scale(m.config.MinimumScale))
	for i := 0; i < len(steps); i += ps {
		mean, scale := moments.mean, moments.scale(m.config.MinimumScale)
		for _, q := range steps[i : i+ps] {
			for j := range q {
				z := q[j]
				if m.config.Asinh {
					z = float32(math.Sinh(float64(z)))
				}
				q[j] = z*baseScale + baseMean
			}
			timestralClampInfinities(q)
			if len(steps) <= ps {
				continue
			}
			median := (float64(q[m.median]) - float64(baseMean)) / float64(baseScale)
			fold := (median*scale + mean) - offset
			moments.add(min(limit, max(-limit, fold)) + offset)
			for j := range q {
				normalized := (q[j] - baseMean) / baseScale
				q[j] = normalized*float32(scale) + float32(mean)
			}
			timestralClampInfinities(q)
		}
	}
}

func timestralClampInfinities(q []float32) {
	lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range q {
		if finite32(v) {
			lo, hi = min(lo, v), max(hi, v)
		}
	}
	if lo > hi {
		lo, hi = 0, 0
	}
	for i, v := range q {
		if math.IsInf(float64(v), 1) {
			q[i] = hi
		} else if math.IsInf(float64(v), -1) {
			q[i] = lo
		}
	}
}
