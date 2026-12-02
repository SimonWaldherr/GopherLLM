package rag

import (
	"encoding/gob"
	"fmt"
	"io"
	"time"
)

// snapshotVersion guards Load against a file written by an incompatible
// future format. There is no cross-version migration promise yet: bump this
// on any field change and Load will refuse the old file outright rather than
// silently misreading it.
const snapshotVersion = 1

// persistedDoc is a Doc without its derived chunks — those are rebuilt from
// persistedChunk's offsets into Text, so a chunk's text is never stored
// twice.
type persistedDoc struct {
	ID, Title, Path, Text, Kind string
	Time                        time.Time
	Meta                        map[string]string
}

type persistedChunk struct {
	DocID      string
	Index      int
	Start, End int
	Vector     []float32
}

type snapshot struct {
	Version    int
	EmbedderID string
	Docs       []persistedDoc
	Chunks     []persistedChunk
}

// Save writes a snapshot of the index. The format is encoding/gob over plain
// Go structs — simpler and safer than a hand-rolled binary layout, at the
// cost of some size versus a packed float32 slab; this package has made no
// promise yet that a saved index is small, only that reloading it is fast
// compared to re-embedding a whole corpus.
func (ix *Index) Save(w io.Writer) error {
	ix.mu.RLock()
	defer ix.mu.RUnlock()

	snap := snapshot{Version: snapshotVersion, EmbedderID: ix.opts.EmbedderID}
	for _, d := range ix.docs {
		snap.Docs = append(snap.Docs, persistedDoc{
			ID: d.doc.ID, Title: d.doc.Title, Path: d.doc.Path, Text: d.doc.Text,
			Kind: d.doc.Kind, Time: d.doc.Time, Meta: d.doc.Meta,
		})
	}
	for _, key := range ix.order {
		ce := ix.chunks[key]
		snap.Chunks = append(snap.Chunks, persistedChunk{
			DocID: ce.chunk.DocID, Index: ce.chunk.Index,
			Start: ce.chunk.Start, End: ce.chunk.End, Vector: ce.vector,
		})
	}
	return gob.NewEncoder(w).Encode(&snap)
}

// Load rebuilds an Index from a snapshot written by Save. opts.EmbedderID
// must match the snapshot's recorded value. Use a stable identity for the
// embedding space so its vectors are compared with compatible queries.
// opts.Embedder is used for future text embeddings. Existing vectors can
// be loaded and queried with SearchVector without an Embedder.
func Load(r io.Reader, opts Options) (*Index, error) {
	var snap snapshot
	if err := gob.NewDecoder(r).Decode(&snap); err != nil {
		return nil, fmt.Errorf("rag: decode snapshot: %w", err)
	}
	if snap.Version != snapshotVersion {
		return nil, fmt.Errorf("rag: snapshot version %d, want %d", snap.Version, snapshotVersion)
	}
	if snap.EmbedderID != opts.EmbedderID {
		return nil, fmt.Errorf("rag: snapshot embedder %q does not match %q", snap.EmbedderID, opts.EmbedderID)
	}

	ix := New(opts)
	for _, d := range snap.Docs {
		if _, ok := ix.docs[d.ID]; ok {
			return nil, fmt.Errorf("rag: snapshot contains duplicate document %q", d.ID)
		}
		ix.docs[d.ID] = &docEntry{doc: Doc{ID: d.ID, Title: d.Title, Path: d.Path, Text: d.Text, Kind: d.Kind, Time: d.Time, Meta: d.Meta}}
	}
	for _, c := range snap.Chunks {
		entry, ok := ix.docs[c.DocID]
		if !ok {
			return nil, fmt.Errorf("rag: snapshot chunk references unknown doc %q", c.DocID)
		}
		if c.Index != len(entry.chunkKeys) || c.Start < 0 || c.End < c.Start || c.End > len(entry.doc.Text) {
			return nil, fmt.Errorf("rag: snapshot has invalid chunk %d for doc %q", c.Index, c.DocID)
		}
		if len(c.Vector) > 0 {
			if err := validateVectorDimension(c.Vector, ix.dim); err != nil {
				return nil, fmt.Errorf("rag: snapshot doc %q chunk %d: %w", c.DocID, c.Index, err)
			}
			if _, err := vectorNorm(c.Vector); err != nil {
				return nil, fmt.Errorf("rag: snapshot doc %q chunk %d: %w", c.DocID, c.Index, err)
			}
			ix.dim = len(c.Vector)
			ix.vectorCount++
		}
		key := chunkKey(c.DocID, c.Index)
		text := entry.doc.Text[c.Start:c.End]
		ix.bm25.add(key, entry.doc.Title+"\n"+text)
		ce := &chunkEntry{
			chunk: Chunk{DocID: c.DocID, Index: c.Index, Start: c.Start, End: c.End, Text: text},
			title: entry.doc.Title, path: entry.doc.Path, kind: entry.doc.Kind, time: entry.doc.Time,
			vector: c.Vector,
		}
		ix.chunks[key] = ce
		ix.order = append(ix.order, key)
		entry.chunkKeys = append(entry.chunkKeys, key)
	}
	return ix, nil
}
