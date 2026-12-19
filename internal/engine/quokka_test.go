package engine

import (
	"context"
	"fmt"
	"slices"
	"testing"
)

// Repack the small, independent Qwen fixture like the published Quokka GGUF.
func tinyQuokka() ([]byte, Qwen35Weights) {
	c, w := qwen35BatchFixture(false)
	meta := []ggufKV{{"general.architecture", ggufStr, quokkaArch}, {"quokka.relay_after_layer", ggufU32, uint32(1)}}
	for k, v := range map[string]int{
		"embedding_length": c.Dim, "block_count": c.NLayers, "context_length": c.MaxSeqLen, "vocab_size": c.VocabSize,
		"attention.head_count": c.NHeads, "attention.head_count_kv": c.NKVHeads, "attention.key_length": c.HeadDim,
		"feed_forward_length": c.HiddenDim, "rope.dimension_count": c.RopeDimensionCount, "full_attention_interval": c.FullAttentionInterval,
		"ssm.inner_size": c.SSMInner, "ssm.state_size": c.SSMState, "ssm.conv_kernel": c.SSMConv, "ssm.group_count": c.SSMGroups, "ssm.time_step_rank": c.SSMHeads,
	} {
		meta = append(meta, ggufKV{"quokka." + k, ggufU32, uint32(v)})
	}
	var tensors []ggufTensor
	matrix := func(name string, weights ...Weight) {
		var data []float32
		for _, weight := range weights {
			data = append(data, weight.F32...)
		}
		cols := weights[0].Cols
		tensors = append(tensors, ggufTensor{name + ".weight", []uint64{uint64(cols), uint64(len(data) / cols)}, GGMLTypeF32, f32Bytes(data)})
	}
	vector := func(name string, data []float32) {
		tensors = append(tensors, ggufTensor{name, []uint64{uint64(len(data))}, GGMLTypeF32, f32Bytes(data)})
	}
	matrix("token_embd", w.TokenEmbd)
	matrix("output", w.Output)
	vector("output_norm.weight", w.OutputNorm)
	matrix("relay", Weight{Cols: c.Dim, F32: smallWeights(c.Dim*c.Dim, 44)})
	vector("relay.bias", smallWeights(c.Dim, 45))
	for i, l := range w.Layers {
		p := fmt.Sprintf("blk.%d.", i)
		vector(p+"attn_norm.weight", l.Norm)
		vector(p+"post_attention_norm.weight", l.PostAttnNorm)
		matrix(p+"ffn_gate", l.FFN.Gate)
		matrix(p+"ffn_up", l.FFN.Up)
		matrix(p+"ffn_down", l.FFN.Down)
		if l.Kind == qwen35Attention {
			a := l.Attention
			matrix(p+"attn_q", a.Q)
			matrix(p+"attn_k", a.K)
			matrix(p+"attn_v", a.V)
			matrix(p+"attn_output", a.O)
			vector(p+"attn_q_norm.weight", a.QNorm)
			vector(p+"attn_k_norm.weight", a.KNorm)
		} else {
			d := l.DeltaNet
			matrix(p+"attn_qkv_gate", d.QKVConv, d.Gate)
			matrix(p+"ssm_beta_alpha", d.BetaProj, d.AlphaProj)
			matrix(p+"ssm_conv1d", d.ConvKernel)
			matrix(p+"ssm_out", d.Out)
			vector(p+"ssm_dt.bias", d.DTBias)
			vector(p+"ssm_norm.weight", d.Norm)
			vector(p+"ssm_a", d.A)
		}
	}
	return buildGGUF(3, meta, tensors), w
}

func TestQuokkaRelayAndFusedProjections(t *testing.T) {
	data, original := tinyQuokka()
	g, err := ParseGGUF(data)
	if err != nil {
		t.Fatal(err)
	}
	c, w, err := LoadQwen35Model(data, g, true, false, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, l := range w.Layers {
		if (l.relay != nil) != (i == 1) {
			t.Fatalf("incorrect relay placement at %d", i)
		}
		if l.Kind == qwen35DeltaNet {
			a, b := l.DeltaNet, original.Layers[i].DeltaNet
			if !slices.Equal(a.QKVConv.F32, b.QKVConv.F32) || !slices.Equal(a.Gate.F32, b.Gate.F32) || !slices.Equal(a.BetaProj.F32, b.BetaProj.F32) || !slices.Equal(a.AlphaProj.F32, b.AlphaProj.F32) {
				t.Fatal("incorrect fused row layout")
			}
		}
	}
	// The affine map replaces the input rather than adding a residual.
	x := onesF32(c.Dim)
	var scratch []float32
	w.Layers[1].relay.apply(x, &scratch)
	m, bias := smallWeights(c.Dim*c.Dim, 44), smallWeights(c.Dim, 45)
	for i, v := range x {
		want := bias[i]
		for _, weight := range m[i*c.Dim : (i+1)*c.Dim] {
			want += weight
		}
		requireQwen35Close(t, v, want)
	}
	tokens := []uint32{1, 2, 3, 4, 5}
	newBuf := func() *DecodeBuffer { return NewDecodeBuffer(c, c.HeadDim, c.NKVHeads, c.ValueDim) }
	cache, buf := qwen35BatchCache(c, w, kvF32), newBuf()
	var got, want []float32
	for i, id := range tokens {
		ForwardQwen35Into(c, w, cache, buf, id, i, &want)
	}
	if err := forwardQwen35BatchInto(context.Background(), c, w, qwen35BatchCache(c, w, kvF32), newBuf(), tokens, 0, true, &got); err != nil {
		t.Fatal(err)
	}
	requireQwen35BatchValues(t, "quokka", got, want)
	w.Layers[1].relay = nil
	if err := forwardQwen35BatchInto(context.Background(), c, w, qwen35BatchCache(c, w, kvF32), newBuf(), tokens, 0, true, &got); err != nil {
		t.Fatal(err)
	}
	if slices.Equal(got, want) {
		t.Fatal("relay was ignored")
	}
}

func TestQuokkaRejectsInvalidRelayAndProjections(t *testing.T) {
	data, _ := tinyQuokka()
	for _, name := range []string{"quokka.relay_after_layer", "relay.weight", "relay.bias", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"} {
		g, err := ParseGGUF(data)
		if err != nil {
			t.Fatal(err)
		}
		delete(g.Metadata, name)
		for _, info := range g.Tensors {
			if info.Name == name {
				info.Dims[0]++
			}
		}
		if _, _, err := LoadQwen35Model(data, g, true, false, false, nil); err == nil {
			t.Fatalf("accepted malformed %s", name)
		}
	}
}
