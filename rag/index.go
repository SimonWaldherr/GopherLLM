package rag

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
)

// LexicalMode selects how a Query's BM25 half treats multiple query terms.
type LexicalMode int

const (
	// LexicalAny scores a chunk if it contains at least one query term (an OR
	// match) — the default, and the right choice for an ordinary question.
	LexicalAny LexicalMode = iota
	// LexicalAll requires every query term to appear in a chunk (an AND
	// match) — the right choice for a query that IS an identifier or a short
	// exact phrase, where a partial match is usually noise.
	LexicalAll
)

// GuessLexicalMode is a heuristic a caller MAY use when building a Query, not
// something Search applies automatically: the zero value of LexicalMode is
// LexicalAny, indistinguishable from "the caller wants OR-recall", so
// applying this automatically would reintroduce exactly the zero-value
// ambiguity Ranking's weight rule (see effectiveWeights) exists to avoid.
//
// It returns LexicalAll for a short query (at most 3 whitespace-separated
// tokens) containing a token that mixes letters and digits, or that joins two
// alphanumeric runs with a hyphen, underscore, dot or slash — the shape of an
// exact identifier lookup — and LexicalAny otherwise.
func GuessLexicalMode(query string) LexicalMode {
	fields := strings.Fields(query)
	if len(fields) == 0 || len(fields) > 3 {
		return LexicalAny
	}
	for _, f := range fields {
		if looksLikeIdentifier(f) {
			return LexicalAll
		}
	}
	return LexicalAny
}

func looksLikeIdentifier(tok string) bool {
	hasLetter, hasDigit, hasJoiner := false, false, false
	for _, c := range tok {
		switch {
		case unicode.IsLetter(c):
			hasLetter = true
		case unicode.IsDigit(c):
			hasDigit = true
		case c == '-' || c == '_' || c == '.' || c == '/':
			hasJoiner = true
		}
	}
	return (hasLetter && hasDigit) || (hasJoiner && (hasLetter || hasDigit))
}

// Ranking configures the blend Search uses to order results.
type Ranking struct {
	// VectorWeight, KeywordWeight and RecencyWeight blend the three signals.
	//
	// If ALL THREE are zero (the zero-value Ranking{} case), the documented
	// defaults apply: 0.7 / 0.2 / 0.1, renormalized over whichever signals
	// are actually present in this Index (an index with no Embedder scores
	// 0.67 keyword / 0.33 recency, not capped at 0.3 keyword).
	//
	// If ANY ONE of the three is non-zero, all three are taken EXACTLY as
	// given — including a zero among them, which then means exactly zero
	// weight for that signal. This is the whole rule: it is what lets
	// Ranking{KeywordWeight: 1} mean pure lexical search, rather than the
	// zero VectorWeight being silently reinterpreted as "use the default
	// 0.7" the way it would be under a naive per-field default.
	VectorWeight, KeywordWeight, RecencyWeight float32
	// RecencyHalfLife is the exponential decay half-life for the recency
	// signal. Zero means 180 days. A chunk whose Doc.Time is zero scores 0
	// for recency, regardless of this value.
	RecencyHalfLife time.Duration
	// KindWeight multiplies a chunk's final score by Doc.Kind. A Kind with no
	// entry here scores ×1.0, never ×0 — an unconfigured Kind is not
	// silently excluded.
	KindWeight map[string]float32
	// Stopwords are excluded from BM25 entirely: never indexed, never
	// counted in a query. Empty by default; this package ships no built-in
	// list for any language, so it embeds none.
	Stopwords map[string]bool
}

func (r Ranking) recencyHalfLife() time.Duration {
	if r.RecencyHalfLife > 0 {
		return r.RecencyHalfLife
	}
	return 180 * 24 * time.Hour
}

// effectiveWeights resolves Ranking's zero-vs-unset rule: default 0.7/0.2/0.1
// when all three fields are zero, or the literal configured values otherwise.
func effectiveWeights(r Ranking) (vector, keyword, recency float32) {
	if r.VectorWeight == 0 && r.KeywordWeight == 0 && r.RecencyWeight == 0 {
		return 0.7, 0.2, 0.1
	}
	return r.VectorWeight, r.KeywordWeight, r.RecencyWeight
}

// Options configures a new Index.
type Options struct {
	// Embedder produces vectors from text during Add and Search. With no
	// Embedder, Search uses BM25 and SearchVector takes a precomputed vector.
	// A dedicated encoder is opt-in because a chat
	// model's mean-pooled hidden states are not a trained embedding head,
	// every indexed chunk clears the Runner's KV prefix cache, and plain
	// BM25 already wins the queries people actually type at their own
	// documents: part numbers, error codes, invoice ids, surnames. Configure
	// a dedicated encoder (BGE/E5/Nomic/Granite) here when semantic recall is
	// worth those two costs.
	Embedder Embedder
	// EmbedderID identifies the shared embedding space used by this Index.
	// Load refuses to open a snapshot whose recorded EmbedderID does not
	// match, since comparing vectors from two different embedders as if they
	// shared a space would silently return meaningless neighbors.
	EmbedderID string
	// QueryPrefix and DocPrefix are prepended before embedding a query or a
	// document chunk, for models trained with an instruction convention
	// (E5's "query: "/"passage: ", Nomic's "search_query: "/
	// "search_document: "). Empty by default — GopherLLM embeds no
	// third-party convention for you to opt into by accident.
	QueryPrefix, DocPrefix string
	Chunker                Chunker
	Ranking
}

// Query configures one Search call.
type Query struct {
	// TopK bounds the number of hits returned. Zero means 5.
	TopK int
	// MinScore is the minimum blended Score (see Ranking) a hit must reach.
	// Zero means 0.25. For a chunk with no keyword match at all, the check is
	// made against the score with its recency contribution stripped out, so
	// a merely-recent, otherwise-irrelevant chunk cannot pass the bar on
	// freshness alone.
	MinScore float32
	// MinVector is the minimum cosine similarity for vector retrieval. In
	// Search, BM25 matches are exempt and zero requires a nonnegative vector
	// match for chunks with no lexical match. In SearchVector, zero leaves
	// the cosine threshold unset.
	MinVector float32
	// MaxChunksPerDoc caps how many of TopK's slots one Doc may occupy — a
	// diversity guard against one long document crowding out every other
	// source. Zero means 2; a negative value disables the cap.
	MaxChunksPerDoc int
	// MaxDocs caps the number of distinct documents represented across all
	// hits. Zero means unlimited.
	MaxDocs int
	// Neighbours widens each hit to include this many chunks before and
	// after the matched one, from the same Doc, using the ORIGINAL
	// contiguous text between their offsets (not a concatenation of the
	// individual chunk strings, which may overlap per Chunker.OverlapRunes).
	Neighbours int
	// Filter, when set, excludes a Doc from consideration before any scoring
	// happens.
	// The callback must treat the supplied document as read-only.
	Filter func(Doc) bool
	// Lexical selects BM25's OR/AND behavior. See GuessLexicalMode for a
	// heuristic a caller may apply when building a Query.
	Lexical LexicalMode
}

func (q Query) topK() int {
	if q.TopK > 0 {
		return q.TopK
	}
	return 5
}

func (q Query) minScore() float32 {
	if q.MinScore != 0 {
		return q.MinScore
	}
	return 0.25
}

func (q Query) maxChunksPerDoc() int {
	if q.MaxChunksPerDoc != 0 {
		return q.MaxChunksPerDoc
	}
	return 2
}

// docEntry is one indexed Doc's metadata plus the keys of its chunks, in
// Chunker.Split order.
type docEntry struct {
	doc       Doc
	chunkKeys []string
}

// chunkEntry is one indexed chunk: its Chunk plus denormalized Doc fields a
// Hit needs (so Search need not re-look-up the parent Doc for every result)
// and its vector, if this Index has an Embedder.
type chunkEntry struct {
	chunk  Chunk
	title  string
	path   string
	kind   string
	time   time.Time
	vector []float32
}

// Index is an in-memory hybrid index. Search holds a read lock while ranking
// indexed chunks. Add and Remove hold the write lock while updating them.
type Index struct {
	mu sync.RWMutex

	opts Options
	bm25 *bm25Index
	docs map[string]*docEntry
	// chunks and order together give a stable, insertion-ordered view of
	// every indexed chunk; chunks is keyed for O(1) lookup by chunkKey, order
	// exists because Go map iteration order is randomized and Search's
	// full scan should not depend on incidental map bucket layout for its own
	// reasoning (the final result order is always the explicit sort below).
	chunks      map[string]*chunkEntry
	order       []string
	dim         int
	vectorCount int
}

// New returns an empty Index configured by opts.
func New(opts Options) *Index {
	return &Index{
		opts:   opts,
		bm25:   newBM25Index(opts.Stopwords),
		docs:   map[string]*docEntry{},
		chunks: map[string]*chunkEntry{},
	}
}

func chunkKey(docID string, index int) string {
	return docID + "\x00" + strconv.Itoa(index)
}

type pendingDoc struct {
	doc    Doc
	chunks []Chunk
}

// Add chunks and indexes docs. Re-adding an existing Doc.ID replaces its
// chunks (and their BM25 postings) entirely rather than duplicating them.
// Every document's chunks are embedded in one batch (when an Embedder is
// configured), so adding a corpus's worth of documents in one Add call is
// materially cheaper than one call per document.
func (ix *Index) Add(ctx context.Context, docs ...Doc) error {
	if len(docs) == 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	plan := make([]pendingDoc, 0, len(docs))
	var texts []string
	for _, doc := range docs {
		chunks := ix.opts.Chunker.Split(doc)
		plan = append(plan, pendingDoc{doc: doc, chunks: chunks})
		if ix.opts.Embedder != nil {
			for _, c := range chunks {
				embedText := c.Text
				if ix.opts.Chunker.TitlePrefix && doc.Title != "" {
					embedText = doc.Title + " > " + embedText
				}
				texts = append(texts, ix.opts.DocPrefix+embedText)
			}
		}
	}

	var vectors [][]float32
	dim := 0
	if ix.opts.Embedder != nil && len(texts) > 0 {
		results, err := ix.opts.Embedder.EmbedBatch(ctx, texts)
		if err != nil {
			return fmt.Errorf("rag: embed documents: %w", err)
		}
		if len(results) != len(texts) {
			return fmt.Errorf("rag: embedder returned %d vectors for %d texts", len(results), len(texts))
		}
		vectors = make([][]float32, len(results))
		for i, r := range results {
			if err := validateVectorDimension(r.Embedding, dim); err != nil {
				return fmt.Errorf("rag: embedded chunk %d: %w", i, err)
			}
			if _, err := vectorNorm(r.Embedding); err != nil {
				return fmt.Errorf("rag: embedded chunk %d: %w", i, err)
			}
			dim = len(r.Embedding)
			vectors[i] = slices.Clone(r.Embedding)
		}
	}
	return ix.addPrepared(ctx, plan, vectors, dim)
}

// addPrepared publishes a fully validated batch under the index write lock.
// When vectors is set it contains one owned vector per chunk, in plan order.
func (ix *Index) addPrepared(ctx context.Context, plan []pendingDoc, vectors [][]float32, dim int) error {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	if dim != 0 && ix.dim != 0 && dim != ix.dim {
		return fmt.Errorf("rag: embedding has dimension %d, want %d", dim, ix.dim)
	}
	if dim != 0 {
		ix.dim = dim
	}

	retired := make(map[string]int)
	vi := 0
	for _, p := range plan {
		if existing, ok := ix.docs[p.doc.ID]; ok {
			ix.retireChunks(existing, retired)
		}
		p.doc.Meta = maps.Clone(p.doc.Meta)
		entry := &docEntry{doc: p.doc, chunkKeys: make([]string, 0, len(p.chunks))}
		for _, c := range p.chunks {
			key := chunkKey(p.doc.ID, c.Index)
			ix.bm25.add(key, p.doc.Title+"\n"+c.Text)
			ce := &chunkEntry{chunk: c, title: p.doc.Title, path: p.doc.Path, kind: p.doc.Kind, time: p.doc.Time}
			if vectors != nil {
				ce.vector = vectors[vi]
				vi++
				ix.vectorCount++
			}
			ix.chunks[key] = ce
			ix.order = append(ix.order, key)
			entry.chunkKeys = append(entry.chunkKeys, key)
		}
		ix.docs[p.doc.ID] = entry
	}
	ix.compactOrder(retired)
	if ix.vectorCount == 0 {
		ix.dim = 0
	}
	return nil
}

// retireChunks removes the postings immediately, so later replacements in
// the same batch can safely index a new chunk under the same key.
func (ix *Index) retireChunks(entry *docEntry, retired map[string]int) {
	for _, key := range entry.chunkKeys {
		if len(ix.chunks[key].vector) > 0 {
			ix.vectorCount--
		}
		ix.bm25.remove(key)
		delete(ix.chunks, key)
		retired[key]++
	}
}

// Replacements append to order. For each key, discard its retired
// occurrences from the front and keep the final occurrence if still live.
func (ix *Index) compactOrder(retired map[string]int) {
	if len(retired) == 0 {
		return
	}
	// A single replaced chunk only needs a string search and one slice move.
	if len(retired) == 1 {
		for key, count := range retired {
			if count == 1 {
				i := slices.Index(ix.order, key)
				ix.order = slices.Delete(ix.order, i, i+1)
				return
			}
		}
	}
	live := ix.order[:0]
	for _, key := range ix.order {
		if retired[key] > 0 {
			retired[key]--
			continue
		}
		live = append(live, key)
	}
	clear(ix.order[len(live):])
	ix.order = live
}

// Len reports the total number of indexed chunks.
func (ix *Index) Len() int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return len(ix.chunks)
}

// Docs reports the total number of indexed documents.
func (ix *Index) Docs() int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return len(ix.docs)
}

// HasEmbedder reports whether Search embeds text queries. SearchVector can
// query indexed vectors without an Embedder.
func (ix *Index) HasEmbedder() bool {
	return ix.opts.Embedder != nil
}

// DocInfo summarizes one indexed Doc for a listing UI, without its
// (potentially large) Text.
type DocInfo struct {
	ID, Title, Path, Kind string
	Time                  time.Time
	Chunks                int
}

// List reports every indexed Doc, in the order each was first added (or, for
// an Index rebuilt by Load, the order Save wrote them in).
func (ix *Index) List() []DocInfo {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	seen := make(map[string]bool, len(ix.docs))
	out := make([]DocInfo, 0, len(ix.docs))
	for _, key := range ix.order {
		id := ix.chunks[key].chunk.DocID
		if seen[id] {
			continue
		}
		seen[id] = true
		entry := ix.docs[id]
		out = append(out, DocInfo{
			ID: entry.doc.ID, Title: entry.doc.Title, Path: entry.doc.Path,
			Kind: entry.doc.Kind, Time: entry.doc.Time, Chunks: len(entry.chunkKeys),
		})
	}
	return out
}

// Remove deletes docs by ID, along with their chunks and BM25 postings. An ID
// not present in the Index is silently ignored. It returns how many of the
// given IDs were actually present and removed.
func (ix *Index) Remove(ids ...string) int {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	retired := make(map[string]int)
	removed := 0
	for _, id := range ids {
		entry, ok := ix.docs[id]
		if !ok {
			continue
		}
		ix.retireChunks(entry, retired)
		delete(ix.docs, id)
		removed++
	}
	ix.compactOrder(retired)
	if ix.vectorCount == 0 {
		ix.dim = 0
	}
	return removed
}

type scored struct {
	entry              *chunkEntry
	vecRaw, kwRaw, rec float32
	score              float32
	lexicalOnly        bool
}

func compareScored(a, b scored) int {
	if a.score != b.score {
		return cmp.Compare(b.score, a.score)
	}
	if id := strings.Compare(a.entry.chunk.DocID, b.entry.chunk.DocID); id != 0 {
		return id
	}
	return cmp.Compare(a.entry.chunk.Index, b.entry.chunk.Index)
}

// keepTopCandidate maintains the sorted top K subject to the per-document
// cap. A candidate can replace its document's lowest-ranked slot when that
// document is at the cap, or the lowest-ranked slot overall otherwise.
func keepTopCandidate(best []scored, candidate scored, topK, maxPerDoc int) []scored {
	if len(best) == topK && compareScored(candidate, best[len(best)-1]) >= 0 {
		return best
	}
	drop := len(best)
	if maxPerDoc > 0 && maxPerDoc <= len(best) {
		count := 0
		for i, kept := range best {
			if kept.entry.chunk.DocID == candidate.entry.chunk.DocID {
				count++
				if count == maxPerDoc {
					if compareScored(candidate, kept) >= 0 {
						return best
					}
					drop = i
					break
				}
			}
		}
	}
	if drop == len(best) {
		if len(best) < topK {
			best = append(best, scored{})
		} else {
			drop--
		}
	}
	i, _ := slices.BinarySearchFunc(best[:drop], candidate, compareScored)
	copy(best[i+1:drop+1], best[i:drop])
	best[i] = candidate
	return best
}

// Search ranks the index against query, blending BM25 keyword matching,
// cosine vector similarity (when this Index has an Embedder), and recency,
// per q and the Index's Ranking.
func (ix *Index) Search(ctx context.Context, query string, q Query) ([]Hit, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var qvec []float32
	embedder := ix.opts.Embedder
	if embedder != nil {
		ix.mu.RLock()
		empty := len(ix.chunks) == 0
		ix.mu.RUnlock()
		if empty {
			return nil, nil
		}
		// Model inference can be slow. Allow index writes while it runs.
		results, err := embedder.EmbedBatch(ctx, []string{ix.opts.QueryPrefix + query})
		if err != nil {
			return nil, fmt.Errorf("rag: embed query: %w", err)
		}
		if len(results) != 1 {
			return nil, fmt.Errorf("rag: embedder returned %d vectors for one query", len(results))
		}
		qvec = results[0].Embedding
		if _, err := vectorNorm(qvec); err != nil {
			return nil, fmt.Errorf("rag: embed query: %w", err)
		}
	}
	return ix.search(ctx, query, qvec, false, q)
}

func (ix *Index) search(ctx context.Context, query string, qvec []float32, vectorOnly bool, q Query) ([]Hit, error) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(ix.chunks) == 0 || vectorOnly && ix.vectorCount == 0 {
		return nil, nil
	}
	hasVectorQuery := len(qvec) > 0 && ix.vectorCount > 0
	if hasVectorQuery {
		if err := validateVectorDimension(qvec, ix.dim); err != nil {
			return nil, fmt.Errorf("rag: query vector: %w", err)
		}
	}

	var kwScores map[string]float32
	if !vectorOnly {
		kwScores = ix.bm25.scores(query, q.Lexical)
	}
	var maxKw float32
	for _, s := range kwScores {
		if s > maxKw {
			maxKw = s
		}
	}

	vw, kwWeight, recWeight := effectiveWeights(ix.opts.Ranking)
	if vectorOnly {
		total := vw + recWeight
		if total > 0 {
			vw, recWeight = vw/total, recWeight/total
		} else {
			vw, recWeight = 1, 0
		}
		kwWeight = 0
	} else if !hasVectorQuery {
		total := kwWeight + recWeight
		if total > 0 {
			kwWeight, recWeight = kwWeight/total, recWeight/total
		} else {
			kwWeight, recWeight = 1, 0
		}
		vw = 0
	}
	halfLife := ix.opts.Ranking.recencyHalfLife()
	minScore, topK, maxPerDoc := q.minScore(), q.topK(), q.maxChunksPerDoc()

	keys := ix.order
	// Without vectors or kind multipliers, an unmatched chunk scores zero
	// after subtracting recency for MinScore. A Filter must still see all
	// chunks in insertion order. For dense matches reuse the existing keys.
	// A fused multiply-subtract can leave a rounding residual on removal of
	// recency. Since recNorm is at most 1, one float32 epsilon times the
	// weight bounds it. Preserve full-scan results at smaller thresholds.
	recencyRoundoff := math.Abs(float64(recWeight)) * 0x1p-23
	if !hasVectorQuery && len(ix.opts.KindWeight) == 0 && q.Filter == nil &&
		float64(minScore) > recencyRoundoff && len(kwScores) <= len(keys)/2 {
		keys = make([]string, 0, len(kwScores))
		for key := range kwScores {
			keys = append(keys, key)
		}
	}

	now := time.Now()
	// MaxDocs admits documents in rank order. A chunk outside the global top
	// K may still be needed if its document qualifies and others are excluded.
	bounded := topK <= 32 && q.MaxDocs <= 0
	capacity := len(keys)
	if bounded {
		capacity = min(capacity, topK)
	}
	candidates := make([]scored, 0, capacity)
	for i, key := range keys {
		if i%256 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		ce := ix.chunks[key]
		if vectorOnly && len(ce.vector) == 0 {
			continue
		}
		if q.Filter != nil {
			if doc := ix.docs[ce.chunk.DocID]; doc != nil && !q.Filter(doc.doc) {
				continue
			}
		}
		kwRaw := kwScores[key]
		var vecRaw, vecNorm float32
		hasVector := hasVectorQuery && len(ce.vector) > 0
		if hasVector {
			vecRaw = min(1, max(-1, dot(qvec, ce.vector)))
			vecNorm = (vecRaw + 1) / 2
		}
		belowVector := hasVectorQuery && (!hasVector || (vecRaw < q.MinVector && (!vectorOnly || q.MinVector != 0)))
		if belowVector && kwRaw <= 0 {
			continue
		}
		lexicalOnly := belowVector && kwRaw > 0

		kwNorm := float32(0)
		if maxKw > 0 {
			kwNorm = kwRaw / maxKw
		}
		recNorm := recencyScore(ce.time, now, halfLife)

		score := vw*vecNorm + kwWeight*kwNorm + recWeight*recNorm
		if kind := ce.kind; kind != "" {
			if weight, ok := ix.opts.Ranking.KindWeight[kind]; ok {
				score *= weight
			}
		}
		if math.IsNaN(float64(score)) || math.IsInf(float64(score), 0) {
			continue
		}

		threshold := score
		if kwNorm == 0 {
			threshold -= recWeight * recNorm
		}
		if threshold < minScore {
			continue
		}

		candidate := scored{entry: ce, vecRaw: vecRaw, kwRaw: kwNorm, rec: recNorm, score: score, lexicalOnly: lexicalOnly}
		if bounded {
			candidates = keepTopCandidate(candidates, candidate, topK, maxPerDoc)
		} else {
			candidates = append(candidates, candidate)
		}
	}

	if !bounded {
		slices.SortFunc(candidates, compareScored)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	perDoc := map[string]int{}
	hits := make([]Hit, 0, min(topK, len(candidates)))
	for _, c := range candidates {
		if len(hits) >= topK {
			break
		}
		ce := c.entry
		docID := ce.chunk.DocID
		if !bounded && (maxPerDoc > 0 || q.MaxDocs > 0) {
			count := perDoc[docID]
			if (maxPerDoc > 0 && count >= maxPerDoc) || (q.MaxDocs > 0 && count == 0 && len(perDoc) >= q.MaxDocs) {
				continue
			}
			perDoc[docID] = count + 1
		}
		chunk := ce.chunk
		if q.Neighbours > 0 {
			chunk = ix.widen(docID, chunk, q.Neighbours)
		}
		hits = append(hits, Hit{
			Chunk: chunk, Title: ce.title, Path: ce.path, Kind: ce.kind, Time: ce.time,
			Vector: c.vecRaw, Keyword: c.kwRaw, Recency: c.rec, Score: c.score, LexicalOnly: c.lexicalOnly,
		})
	}
	return hits, nil
}

// widen expands chunk to cover its Neighbours siblings within the same Doc,
// using the ORIGINAL Doc.Text between the widened range's offsets rather than
// concatenating the individual (possibly overlapping) chunk strings.
func (ix *Index) widen(docID string, chunk Chunk, neighbours int) Chunk {
	entry, ok := ix.docs[docID]
	if !ok {
		return chunk
	}
	lo := max(0, chunk.Index-neighbours)
	hi := min(len(entry.chunkKeys)-1, chunk.Index+neighbours)
	if lo == chunk.Index && hi == chunk.Index {
		return chunk
	}
	loChunk := ix.chunks[entry.chunkKeys[lo]].chunk
	hiChunk := ix.chunks[entry.chunkKeys[hi]].chunk
	return Chunk{
		DocID: chunk.DocID, Index: chunk.Index,
		Start: loChunk.Start, End: hiChunk.End,
		Text: entry.doc.Text[loChunk.Start:hiChunk.End],
	}
}

func dot(a, b []float32) float32 {
	n := min(len(a), len(b))
	var sum float32
	for i := 0; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

// recencyScore is exponential decay against halfLife: 1.0 for a document
// dated now, 0.5 at exactly one half-life old, approaching 0 beyond that. A
// zero Time (Doc.Time never set) scores 0 — there is nothing to decay from.
func recencyScore(t, now time.Time, halfLife time.Duration) float32 {
	if t.IsZero() || halfLife <= 0 {
		return 0
	}
	age := now.Sub(t)
	if age < 0 {
		age = 0
	}
	return float32(math.Pow(0.5, float64(age)/float64(halfLife)))
}
