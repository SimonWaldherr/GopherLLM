package engine

import (
	"cmp"
	"slices"
)

type attentionCandidate struct {
	position int
	score    float32
}

// attentionTopK keeps the best indexed blocks (Qwen4) or individual
// positions (Nano). Call consider in position order so equal scores at
// the cutoff keep the earliest entries.
type attentionTopK []attentionCandidate

func (q *attentionTopK) consider(pos int, score float32, limit int) {
	if len(*q) < limit {
		*q = append(*q, attentionCandidate{position: pos, score: score})
		attentionHeapUp(*q)
	} else if score > (*q)[0].score {
		(*q)[0] = attentionCandidate{position: pos, score: score}
		attentionHeapDown(*q)
	}
}

func (q attentionTopK) causalOrder() {
	slices.SortFunc(q, func(a, b attentionCandidate) int { return cmp.Compare(a.position, b.position) })
}

func attentionWorse(a, b attentionCandidate) bool {
	return a.score < b.score || a.score == b.score && a.position > b.position
}

func attentionHeapUp(q []attentionCandidate) {
	for i := len(q) - 1; i > 0; {
		parent := (i - 1) / 2
		if !attentionWorse(q[i], q[parent]) {
			return
		}
		q[i], q[parent] = q[parent], q[i]
		i = parent
	}
}

func attentionHeapDown(q []attentionCandidate) {
	for i := 0; 2*i+1 < len(q); {
		child := 2*i + 1
		if child+1 < len(q) && attentionWorse(q[child+1], q[child]) {
			child++
		}
		if !attentionWorse(q[child], q[i]) {
			return
		}
		q[i], q[child] = q[child], q[i]
		i = child
	}
}
