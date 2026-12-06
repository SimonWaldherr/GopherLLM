package engine

import (
	"encoding/binary"
	"io"
	"math"
	"os"
	"slices"
	"strconv"
	"testing"
)

func TestQwen4FixtureAgainstLlamaCPP(t *testing.T) {
	t.Setenv("GOPHERLLM_KV_F16", "0")
	r, err := RunnerFromGGUFBytes(tinyQwen4GGUF(t, 6))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	// Captured from llama.cpp 74e7f44 with F32 K/V, one position per
	// batch and greedy continuation. The fixture begins sparse selection
	// at position five and includes both complete pools and partial tails.
	const prompt = "hello"
	inputs := [...]uint32{5, 14, 11, 18, 18, 21, 64, 64, 64, 64, 64, 64, 64}
	winners := [...]uint32{82, 14, 32, 82, 82, 64, 64, 64, 64, 64, 64, 64, 64}
	draftWinners := [...]uint32{14, 82, 57, 82, 14, 82, 90, 90, 14, 14, 90, 90, 90}
	if got := r.tok.Encode(prompt); !slices.Equal(got, inputs[:6]) {
		t.Fatalf("token IDs %v, want %v", got, inputs[:6])
	}
	columns := [...]uint32{0, 1, 2, 5, 14, 32, 64, 82}
	wantLogits := map[int][8]float32{
		0:  {-0.067844905, 0.305532694, 0, 0.416092783, 0.266046941, 0.0190237537, -0.501654863, 0.550344348},
		5:  {-0.496845752, 0.0366935842, 0, -0.0208880492, 0.0572584383, -0.542088509, 0.476975262, -0.0908086076},
		7:  {-0.341506898, 0.0332366079, 0, -0.103494525, 0.0820691288, -0.448938489, 0.662622809, -0.269525111},
		12: {-0.16744864, -0.105999306, 0, -0.240330234, -0.0580239743, -0.272994369, 0.635779202, -0.403446347},
	}
	// llama.cpp's independent NextN context receives the previous target
	// residual and the current teacher-forced token at each position.
	wantDraft := map[int][8]float32{
		0:  {-0.261956394, 0.436544299, 0, 0.301244974, 0.484865546, -0.368263006, -0.0935425684, 0.136952862},
		5:  {0.107340761, -0.264359653, 0, 0.0070035886, -0.361275077, 0.320554733, -0.294571787, 0.336516082},
		7:  {-0.103321172, 0.182845131, 0, -0.0343265906, 0.260406464, -0.27395609, 0.20080249, -0.298035145},
		12: {-0.108207867, 0.180688083, 0, -0.0161929913, 0.251002759, -0.262900144, 0.15268831, -0.255262882},
	}
	check := func(label string, pos int, logits []float32, winner uint32, expected map[int][8]float32) {
		t.Helper()
		if got := argmaxFiniteToken(logits); got != winner {
			t.Errorf("%s position %d, argmax %d, want %d", label, pos, got, winner)
		}
		if want, ok := expected[pos]; ok {
			for i, token := range columns {
				got := logits[token]
				if !finite32(got) || math.Abs(float64(got-want[i])) > 2e-6 {
					t.Errorf("%s position %d, logit %d = %g, want %g", label, pos, token, got, want[i])
				}
			}
		}
	}
	cache, buf := r.generationWorkspace(len(inputs))
	var draft qwen4DraftState
	for pos, token := range inputs {
		draft.step(r, token, pos)
		if got := draft.predict(r, nil, 1); got != draftWinners[pos] {
			t.Errorf("draft position %d, argmax %d, want %d", pos, got, draftWinners[pos])
		}
		ProjectLogitsInto(r.config, ModelWeights{Output: r.qwen4.output}, &draft.buffer, &draft.buffer.Logits)
		check("draft", pos, draft.buffer.Logits, draftWinners[pos], wantDraft)
		r.forwardTokenInto(cache, buf, token, pos, &buf.Logits)
		check("target", pos, buf.Logits, winners[pos], wantLogits)
		copy(draft.pending, buf.qwen4.residual)
	}
}

// TestQwen4ReferenceLogits compares a local Qwen4 GGUF against a CPU llama.cpp
// capture. The little-endian fixture records the prompt count, number of
// evaluated positions, and vocabulary size as uint32s, then one input ID and
// a float32 logit vector per position. Decode inputs follow the reference
// argmax to keep each comparison on the same prefix even if outputs diverge.
func TestQwen4ReferenceLogits(t *testing.T) {
	model := os.Getenv("GOPHERLLM_QWEN4_MODEL")
	if model == "" {
		t.Skip("set GOPHERLLM_QWEN4_MODEL to run the real-model Qwen4 reference comparison")
	}
	t.Setenv("GOPHERLLM_KV_F16", "0")
	prompt, err := os.ReadFile(os.Getenv("GOPHERLLM_QWEN4_REFERENCE_PROMPT"))
	if err != nil {
		t.Fatal(err)
	}
	fixture, err := os.Open(os.Getenv("GOPHERLLM_QWEN4_REFERENCE"))
	if err != nil {
		t.Fatal(err)
	}
	defer fixture.Close()
	var maxRMSE = math.Inf(1)
	if s := os.Getenv("GOPHERLLM_QWEN4_REFERENCE_RMSE"); s != "" {
		maxRMSE, err = strconv.ParseFloat(s, 64)
		if err != nil || math.IsNaN(maxRMSE) || math.IsInf(maxRMSE, 0) || maxRMSE <= 0 {
			t.Fatalf("invalid Qwen4 reference RMSE %q", s)
		}
	}
	useMetal := os.Getenv("GOPHERLLM_QWEN4_REFERENCE_METAL") == "1"
	r, info, err := RunnerFromPathWithOptions(model, LoadOptions{OutOfCore: !useMetal, UseMetal: useMetal})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.kind != loadedQwen4 {
		t.Fatalf("reference comparison requires Qwen4, loaded %q", r.Architecture())
	}
	var header [3]uint32
	if err := binary.Read(fixture, binary.LittleEndian, &header); err != nil {
		t.Fatal(err)
	}
	promptLen, count, vocab := int(header[0]), int(header[1]), int(header[2])
	if promptLen <= 0 || count < promptLen || count > r.config.MaxSeqLen || vocab != r.config.VocabSize {
		t.Fatalf("invalid reference dimensions %v for context %d and vocabulary %d", header, r.config.MaxSeqLen, r.config.VocabSize)
	}
	ids := r.tok.Encode(string(prompt))
	if len(ids) != promptLen {
		t.Errorf("tokenized %d input IDs, llama.cpp recorded %d", len(ids), promptLen)
	}
	t.Logf("loaded %d model bytes in %s, prompt %d, decode %d", info.FileSizeBytes, info.LoadTime, promptLen, count-promptLen)
	cache, buf := r.generationWorkspace(count)
	var draft *qwen4DraftState
	if os.Getenv("GOPHERLLM_QWEN4_REFERENCE_DRAFT") == "1" {
		if r.qwen4.draft == nil {
			t.Fatal("reference draft comparison requires a NextN block")
		}
		draft = new(qwen4DraftState)
	}
	logits := make([]float32, vocab)
	referenceIDs := make([]uint32, promptLen)
	trace := os.Getenv("GOPHERLLM_QWEN4_REFERENCE_TRACE") == "1"
	var previous uint32
	for pos := range count {
		var input uint32
		if err := binary.Read(fixture, binary.LittleEndian, &input); err != nil || input >= uint32(vocab) {
			t.Fatalf("position %d, invalid reference token %d: %v", pos, input, err)
		}
		if pos < promptLen {
			referenceIDs[pos] = input
		} else if draft == nil && input != previous {
			t.Fatalf("position %d, reference decode token %d differs from preceding argmax %d", pos, input, previous)
		}
		if err := binary.Read(fixture, binary.LittleEndian, logits); err != nil {
			t.Fatalf("position %d: %v", pos, err)
		}
		var gotLogits []float32
		if draft == nil {
			r.forwardTokenInto(cache, buf, input, pos, &buf.Logits)
			if trace {
				qwen4TraceReferenceShapes(t, r, cache.qwen4, buf, pos)
			}
			gotLogits = buf.Logits
		} else {
			draft.step(r, input, pos)
			draft.finish(r)
			ProjectLogitsInto(r.config, ModelWeights{Output: r.qwen4.output}, &draft.buffer, &draft.buffer.Logits)
			gotLogits = draft.buffer.Logits
			r.forwardQwen4Body(cache, buf, input, pos)
			copy(draft.pending, buf.qwen4.residual)
		}
		if len(gotLogits) != vocab {
			t.Fatalf("position %d, got %d logits, want %d", pos, len(gotLogits), vocab)
		}
		var maximum, squared float64
		for i, v := range gotLogits {
			if !finite32(v) || !finite32(logits[i]) {
				t.Fatalf("position %d, vocabulary %d, non-finite logit %g, reference %g", pos, i, v, logits[i])
			}
			diff := math.Abs(float64(v) - float64(logits[i]))
			maximum = max(maximum, diff)
			squared += diff * diff
		}
		rmse := math.Sqrt(squared / float64(vocab))
		got, want := argmaxFiniteToken(gotLogits), argmaxFiniteToken(logits)
		t.Logf("position %d, input %d, argmax %d (reference %d), RMSE %.6g, max abs %.6g", pos, input, got, want, rmse, maximum)
		if rmse > maxRMSE || got != want {
			t.Errorf("position %d, logit RMSE %.6g (limit %.6g), argmax %d, want %d", pos, rmse, maxRMSE, got, want)
		}
		previous = want
	}
	if !slices.Equal(ids, referenceIDs) {
		t.Errorf("input IDs %v, llama.cpp %v", ids, referenceIDs)
	}
	if useMetal && os.Getenv("GOPHERLLM_QWEN4_RESIDENT") == "1" && draft == nil && cache.qwen4.device.count() != count-1 {
		t.Errorf("resident Metal ran %d of %d decode positions: %s", cache.qwen4.device.count(), count-1, MetalError())
	}
	var trailing [1]byte
	if n, err := fixture.Read(trailing[:]); n != 0 || err != io.EOF {
		t.Fatal("reference has trailing data")
	}
}

func qwen4TraceReferenceShapes(t *testing.T, r *Runner, cache *qwen4State, buf *DecodeBuffer, pos int) {
	t.Helper()
	print := func(name string, dims [4]int, values []float32) {
		t.Logf("trace %d %s f32 %v %v", pos, name, dims, values[:min(len(values), 4)])
	}
	print("result_norm", [4]int{len(buf.XN), 1, 1, 1}, buf.XN)
	residual := buf.qwen4.residual
	print("h_nextn", [4]int{len(residual), 1, 1, 1}, residual)
	for i := len(r.qwen4.layers) - 1; i >= 0; i-- {
		layer := r.qwen4.layers[i]
		if layer.recurrent {
			continue
		}
		qsa := &cache.qsa[layer.slot]
		width := r.config.KVDim
		row := qwen4QSAReadRow(qsa.pages, pos, 2*width)
		dims := [4]int{r.config.HeadDim, r.config.NKVHeads, 1, 1}
		block := strconv.Itoa(i)
		print("Kcur-"+block, dims, row[:width])
		print("Vcur-"+block, dims, row[width:])
		if step := r.qwen4.qsa.IndexPool; step != 0 && (pos+1)%step == 0 {
			indexDim := r.qwen4.qsa.IndexDim
			pooled := qwen4QSAReadRow(qsa.indexPages, (pos+1)/step-1, indexDim)
			print("indexer_pool_k_new-"+block, [4]int{indexDim, 1, 1, 1}, pooled)
		}
		break
	}
}
