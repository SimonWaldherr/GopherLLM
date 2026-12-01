package engine

import (
	"os"
	"testing"
)

func BenchmarkShieldstralRequests(b *testing.B) {
	path := os.Getenv("GOPHERLLM_SHIELDSTRAL_MODEL")
	if path == "" {
		b.Skip("set GOPHERLLM_SHIELDSTRAL_MODEL to a Shieldstral GGUF")
	}
	model, err := Open(b.Context(), path)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { model.Close() })
	req := ShieldstralRequest{
		Instruction: "Answer the question using the document.",
		Query:       "Does the document describe a bicycle?",
		Document:    "A blue bicycle leans against a fence.",
	}
	if _, err := model.ClassifyShieldstral(b.Context(), req); err != nil {
		b.Fatal(err)
	}
	docs := []string{req.Document, "The report counts pine trees."}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		req.Document = docs[i%len(docs)]
		if _, err := model.ClassifyShieldstral(b.Context(), req); err != nil {
			b.Fatal(err)
		}
	}
}
