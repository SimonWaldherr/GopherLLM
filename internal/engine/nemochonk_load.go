package engine

import "fmt"

const (
	nemoChonkArch  = "nemochonk"
	nemoHeads      = 24
	nemoKey        = 128
	nemoValue      = 64
	nemoSteps      = 3
	nemoChannels   = nemoHeads * (nemoKey + nemoSteps*(nemoKey+nemoValue))
	nemoLatent     = 768
	nemoSelected   = 10
	nemoIndexHeads = 4
	nemoIndexDim   = 128
)

// Nano mixes three residual streams. A routed block reads its shortcut
// before attention and its shared expert input after attention.
type nemoLink struct{ read, write, mix, norm []float32 }
type nemoGDP struct {
	gate, alpha, beta Weight
	conv, a, dt, norm []float32
}
type nemoIndexer struct {
	q, k, proj                 Weight
	qNorm, qBias, kNorm, kBias []float32
}
type nemoExperts struct {
	read, preNorm, routedNorm, bias []float32
	router, compress, expand        Weight
	up, down                        ExpertWeight
}
type nemoLayer struct {
	attn, ffn            nemoLink
	q, k, v, o, up, down Weight
	group                *metalAttentionGroup
	gdp                  *nemoGDP
	index                *nemoIndexer
	moe                  *nemoExperts
	slot                 int
}
type nemoWeights struct {
	layers                []nemoLayer
	head                  []float32
	attentionLayers, topK int
	indexEps, minDecay    float32
	handles               []*Weight
	device                nemoDevice
}

func (w *nemoWeights) release() {
	for i := range w.layers {
		if group := w.layers[i].group; group != nil {
			releaseMetalAttentionGroup(group)
		}
	}
	var free weightResourceReleaser
	for _, p := range w.handles {
		free.release(p)
	}
	if w.device != nil {
		w.device.close()
	}
}

// This loader targets the 40-block Nano trunk. Flash and checkpoints with
// a bundled draft block need different shape checks and execution graphs.
func (r *Runner) loadNemoChonk(data []byte, borrow, metal bool) error {
	g := r.gguf
	c := ConfigFromGGUF(g)
	r.kind, r.config = loadedNemoChonk, c
	const ns = nemoChonkArch + "."
	uintKey := func(key string) int { return int(g.GetU32(ns+key, 0)) }
	bias, _ := g.GetString(ns + "router_bias_space")
	if c.Dim != 3072 || c.NLayers < 1 || c.NLayers > 40 || c.NHeads != 16 || c.HeadDim != 256 || c.ValueDim != 256 ||
		c.VocabSize != 262144 || c.MaxSeqLen <= 0 || c.MaxSeqLen > 1<<20 || c.ExpertCount != 512 || c.ExpertUsedCount != nemoSelected ||
		uintKey("hyper_connection.count") != 3 || uintKey("ssm.group_count") != nemoHeads ||
		uintKey("ssm.state_size") != nemoKey || uintKey("ssm.inner_size") != nemoHeads*nemoValue ||
		uintKey("ssm.conv_kernel") != 4 || uintKey("ssm.time_step_rank") != nemoHeads ||
		uintKey("attention.indexer.key_length") != nemoIndexDim || uintKey("attention.indexer.head_count") != nemoIndexHeads ||
		uintKey("moe_latent_size") != nemoLatent || uintKey("expert_shared_count") != 1 ||
		uintKey("expert_gating_func") != 2 || bias != "score" || !g.GetBool(ns+"expert_weights_norm", false) {
		return fmt.Errorf("nemochonk: expected the Nano 95B-A7B text trunk with sigmoid score routing")
	}
	kv, _ := g.GetU32Array(ns + "attention.head_count_kv")
	dense, _ := g.GetU32Array(ns + "feed_forward_length")
	expert, _ := g.GetU32Array(ns + "expert_feed_forward_length")
	w := &nemoWeights{topK: uintKey("attention.indexer.top_k"), indexEps: g.GetF32(ns+"attention.layer_norm_epsilon", 1e-6), minDecay: g.GetF32(ns+"ssm.decay_min", 0)}
	r.nemo = w
	if len(kv) != c.NLayers || len(dense) != c.NLayers || len(expert) != c.NLayers || w.topK != 2048 {
		return fmt.Errorf("nemochonk: invalid attention or FFN schedule")
	}
	tensors, sizes := indexTensors(g), inferTensorSizes(data, g)
	// DMix pads GGUF shapes to four dimensions. Drop only trailing unit
	// axes and validate each logical shape before constructing any view.
	var err error
	prefix := ""
	check := func(name string, dims ...int) bool {
		if err != nil {
			return false
		}
		t, ok := tensors[name]
		if !ok {
			err = fmt.Errorf("nemochonk: missing tensor %s", name)
			return false
		}
		t.Dims = trimUnitAxes(t.Dims, len(dims))
		n := 1
		for i, d := range dims {
			if len(t.Dims) != len(dims) || t.Dims[i] != uint64(d) {
				err = fmt.Errorf("nemochonk: %s has shape %v, want %v", name, t.Dims, dims)
				return false
			}
			n *= d
		}
		container, offset := tensorContainer(data, g.DataOffset, t)
		size, valid := t.DType.DataSize(n)
		if !valid || offset < 0 || offset > len(container) || size > len(container)-offset || sizes[name] < size {
			err = fmt.Errorf("nemochonk: invalid byte range for %s", name)
			return false
		}
		tensors[name] = t
		return true
	}
	vector := func(key string, dims ...int) []float32 {
		name := prefix + key
		if !check(name, dims...) {
			return nil
		}
		var v []float32
		v, err = loadF32Vec(data, g.DataOffset, name, tensors, sizes)
		return v
	}
	loadMatrix := func(dst *Weight, key string, in, out int, offload bool) {
		name := prefix + key + ".weight"
		if !check(name, in, out) {
			return
		}
		latent := offload && borrow && (key == "ffn_latent_down" || key == "ffn_latent_up")
		*dst, err = loadWeight(data, g.DataOffset, name, tensors, sizes, false, borrow, false, offload && !latent)
		if latent && err == nil {
			dst.Metal = prepareNemoLatent(*dst)
		} else if err == nil && offload && dst.Metal == nil && (key == "ffn_up" || key == "ffn_down") {
			dst.Metal = prepareNemoIQ4XS(*dst, borrow)
		}
		// Keep CPU inputs in FP32, including the small projections that
		// stay on the host in Metal mode. Requantizing them can change the
		// top ten and therefore every subsequent recurrent update.
		dst.fp32Input = true
		if prefix != "" && (dst.Metal != nil || dst.GPU != nil) {
			w.handles = append(w.handles, dst)
		}
	}
	matrix := func(dst *Weight, key string, in, out int) {
		loadMatrix(dst, key, in, out, metal)
	}
	bank := func(key string, in, out int) ExpertWeight {
		name := prefix + key + ".weight"
		if !check(name, in, out, c.ExpertCount) {
			return ExpertWeight{}
		}
		var b ExpertWeight
		b, err = loadExpertWeight(data, g.DataOffset, name, tensors, sizes, borrow, true)
		return b
	}
	link := func(key string) nemoLink {
		return nemoLink{read: vector("hc_"+key+"_read.weight", 3), write: vector("hc_"+key+"_write.weight", 3),
			mix: vector("hc_"+key+"_mix.weight", 3, 3), norm: vector(key+"_norm.weight", c.Dim)}
	}
	w.head = vector("hc_head_read.weight", 3)
	r.standard.OutputNorm = vector("output_norm.weight", c.Dim)
	loadMatrix(&r.standard.TokenEmbd, "token_embd", c.Dim, c.VocabSize, false)
	matrix(&r.standard.Output, "output", c.Dim, c.VocabSize)
	w.layers = make([]nemoLayer, c.NLayers)
	for i := range w.layers {
		if err != nil {
			return err
		}
		prefix = fmt.Sprintf("blk.%d.", i)
		l := &w.layers[i]
		l.attn = link("attn")
		// Mapped projections share a single Metal submission per block.
		projection := func(dst *Weight, key string, rows int) {
			loadMatrix(dst, key, c.Dim, rows, metal && !borrow)
		}
		switch kv[i] {
		case 0:
			l.slot = i - w.attentionLayers
			l.gdp = &nemoGDP{}
			d := l.gdp
			projection(&l.q, "attn_q", nemoHeads*nemoKey)
			projection(&l.k, "attn_k", nemoHeads*nemoSteps*nemoKey)
			projection(&l.v, "attn_v", nemoHeads*nemoSteps*nemoValue)
			projection(&d.gate, "attn_gate", nemoHeads*nemoValue)
			projection(&d.alpha, "ssm_alpha", nemoHeads)
			projection(&d.beta, "ssm_beta", nemoHeads*nemoSteps)
			if metal && borrow && err == nil {
				l.group = bindMetalAttentionGroup([]Weight{l.q, l.k, l.v, d.gate, d.alpha, d.beta}, true)
			}
			matrix(&l.o, "attn_output", nemoHeads*nemoValue, c.Dim)
			d.conv = vector("ssm_conv1d.weight", 4, nemoChannels)
			d.a = vector("ssm_a.weight", nemoHeads)
			d.dt = vector("ssm_dt.bias", nemoHeads)
			d.norm = vector("ssm_norm.weight", nemoHeads*nemoValue)
		case 1:
			l.slot = w.attentionLayers
			w.attentionLayers++
			l.index = &nemoIndexer{}
			idx := l.index
			projection(&l.q, "attn_q", c.NHeads*c.HeadDim)
			projection(&l.k, "attn_k", c.HeadDim)
			projection(&l.v, "attn_v", c.ValueDim)
			if metal && borrow && err == nil {
				l.group = bindMetalAttentionGroup([]Weight{l.q, l.k, l.v}, true)
			}
			matrix(&l.o, "attn_output", c.NHeads*c.ValueDim, c.Dim)
			matrix(&idx.q, "indexer.attn_q_b", c.Dim, nemoIndexHeads*nemoIndexDim)
			matrix(&idx.k, "indexer.attn_k", c.Dim, nemoIndexDim)
			matrix(&idx.proj, "indexer.proj", c.Dim, nemoIndexHeads)
			idx.qNorm = vector("indexer.q_norm.weight", c.Dim)
			idx.qBias = vector("indexer.q_norm.bias", c.Dim)
			idx.kNorm = vector("indexer.k_norm.weight", nemoIndexDim)
			idx.kBias = vector("indexer.k_norm.bias", nemoIndexDim)
		default:
			return fmt.Errorf("nemochonk: invalid KV head count in block %d", i)
		}
		switch {
		case dense[i] == 0 && expert[i] == 0:
			continue
		case dense[i] == uint32(c.HiddenDim) && expert[i] == 0:
			l.ffn = link("ffn")
			matrix(&l.up, "ffn_up", c.Dim, c.HiddenDim)
			matrix(&l.down, "ffn_down", c.HiddenDim, c.Dim)
		case dense[i] == 0 && expert[i] == uint32(c.ExpertFeedForwardDim):
			l.ffn = link("ffn")
			l.moe = &nemoExperts{}
			m := l.moe
			m.read = vector("hc_moe_read.weight", 3)
			m.preNorm = vector("ffn_pre_exp_norm.weight", c.Dim)
			m.routedNorm = vector("ffn_routed_norm.weight", nemoLatent)
			m.bias = vector("exp_probs_b.bias", c.ExpertCount)
			matrix(&m.router, "ffn_gate_inp", c.Dim, c.ExpertCount)
			matrix(&m.compress, "ffn_latent_down", c.Dim, nemoLatent)
			matrix(&m.expand, "ffn_latent_up", nemoLatent, c.Dim)
			m.up = bank("ffn_up_exps", nemoLatent, c.ExpertFeedForwardDim)
			m.down = bank("ffn_down_exps", c.ExpertFeedForwardDim, nemoLatent)
			matrix(&l.up, "ffn_up_shexp", c.Dim, c.ExpertFeedForwardDim)
			matrix(&l.down, "ffn_down_shexp", c.ExpertFeedForwardDim, c.Dim)
		default:
			return fmt.Errorf("nemochonk: invalid FFN widths in block %d", i)
		}
	}
	if err != nil {
		return err
	}
	if metal {
		w.device = newNemoDevice()
	}
	return nil
}
