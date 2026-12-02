package rag

import (
	"context"
	"fmt"
	"math"
)

// VectorDoc is a document with a precomputed embedding in the index's shared
// embedding space. Text may carry a caption for lexical search and citations.
type VectorDoc struct {
	Doc       Doc
	Embedding []float32
}

// AddVectors indexes each document as one chunk, even when its text is
// empty. Embeddings are copied and normalized for cosine similarity.
// Reusing a document ID replaces its prior chunks. The supplied embeddings
// must come from the same space as any existing vectors and the Embedder.
func (ix *Index) AddVectors(ctx context.Context, docs ...VectorDoc) error {
	if len(docs) == 0 {
		return nil
	}
	plan := make([]pendingDoc, 0, len(docs))
	vectors := make([][]float32, 0, len(docs))
	dim := 0
	for i, item := range docs {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := validateVectorDimension(item.Embedding, dim); err != nil {
			return fmt.Errorf("rag: vector document %d: %w", i, err)
		}
		vector, err := normalizedVector(item.Embedding)
		if err != nil {
			return fmt.Errorf("rag: vector document %d: %w", i, err)
		}
		dim = len(vector)
		vectors = append(vectors, vector)
		doc := item.Doc
		plan = append(plan, pendingDoc{doc: doc, chunks: []Chunk{{DocID: doc.ID, End: len(doc.Text), Text: doc.Text}}})
	}
	return ix.addPrepared(ctx, plan, vectors, dim)
}

// SearchVector ranks chunks with embeddings against a supplied vector. It
// applies Query filters and limits. Ranking uses vector similarity and
// recency, with their configured weights rescaled to omit keyword matching.
func (ix *Index) SearchVector(ctx context.Context, embedding []float32, q Query) ([]Hit, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	vector, err := normalizedVector(embedding)
	if err != nil {
		return nil, fmt.Errorf("rag: query vector: %w", err)
	}
	return ix.search(ctx, "", vector, true, q)
}

func validateVectorDimension(vector []float32, dim int) error {
	if dim != 0 && len(vector) != dim {
		return fmt.Errorf("embedding has dimension %d, want %d", len(vector), dim)
	}
	return nil
}

func vectorNorm(vector []float32) (float64, error) {
	if len(vector) == 0 {
		return 0, fmt.Errorf("embedding is empty")
	}
	var squared float64
	for _, value := range vector {
		v := float64(value)
		squared += v * v
	}
	if squared == 0 || math.IsNaN(squared) || math.IsInf(squared, 0) {
		return 0, fmt.Errorf("embedding must be finite and nonzero")
	}
	return math.Sqrt(squared), nil
}

func normalizedVector(vector []float32) ([]float32, error) {
	norm, err := vectorNorm(vector)
	if err != nil {
		return nil, err
	}
	res := make([]float32, len(vector))
	for i, value := range vector {
		res[i] = float32(float64(value) / norm)
	}
	return res, nil
}
