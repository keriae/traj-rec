package services

import (
	"sort"

	"github.com/keriae/traj-rec/internal/domain/entities"
)

// SessionTurnIndex holds pre-sorted human prompt and assistant prose sequence numbers
// for a single session so Exchange Frame resolution runs in O(log T).
type SessionTurnIndex struct {
	SessionID  string
	Prompts    []int                 // sorted seqs of genuine human prompts
	Summaries  []int                 // sorted seqs of assistant prose turns
	TurnsBySeq map[int]entities.Turn // full turns keyed by seq
}

// BuildSessionTurnIndex builds an Exchange Frame lookup structure from session turns.
func BuildSessionTurnIndex(sessionID string, turns []entities.Turn) *SessionTurnIndex {
	idx := &SessionTurnIndex{
		SessionID:  sessionID,
		TurnsBySeq: make(map[int]entities.Turn, len(turns)),
	}
	for _, t := range turns {
		idx.TurnsBySeq[t.Seq] = t
		if t.IsHumanPrompt() {
			idx.Prompts = append(idx.Prompts, t.Seq)
		}
		if t.IsAssistantProse() {
			idx.Summaries = append(idx.Summaries, t.Seq)
		}
	}
	sort.Ints(idx.Prompts)
	sort.Ints(idx.Summaries)
	return idx
}

// ExchangeFrameResolver is a pure domain service that resolves the Exchange Frame [p, s, n]
// surrounding any hit turn:
//   - p: the genuine human prompt that opened the hit's exchange (max prompt seq <= hit.Seq)
//   - s: the assistant's final prose turn before the next human prompt (max summary seq in [p, n))
//   - n: the next human prompt after the hit (min prompt seq > hit.Seq; often a user ruling/decision!)
type ExchangeFrameResolver struct{}

// NewExchangeFrameResolver returns a new ExchangeFrameResolver.
func NewExchangeFrameResolver() *ExchangeFrameResolver {
	return &ExchangeFrameResolver{}
}

// ResolveSeqs returns the sorted, deduplicated frame sequence numbers [p, s, n] for hitSeq.
func (r *ExchangeFrameResolver) ResolveSeqs(idx *SessionTurnIndex, hitSeq int) []int {
	if idx == nil {
		return nil
	}
	p, hasP := lastLE(idx.Prompts, hitSeq)
	n, hasN := firstGT(idx.Prompts, hitSeq)

	lo := -1 << 30
	if hasP {
		lo = p
	}
	hi := 1 << 30
	if hasN {
		hi = n
	}
	s, hasS := lastInRange(idx.Summaries, lo, hi)

	raw := make([]int, 0, 3)
	if hasP {
		raw = append(raw, p)
	}
	if hasS {
		raw = append(raw, s)
	}
	if hasN {
		raw = append(raw, n)
	}
	sort.Ints(raw)
	out := raw[:0]
	for _, v := range raw {
		if len(out) == 0 || out[len(out)-1] != v {
			out = append(out, v)
		}
	}
	return out
}

// ContextTurns returns the Exchange Frame turns (excluding hitSeq itself) for reranker context.
func (r *ExchangeFrameResolver) ContextTurns(idx *SessionTurnIndex, hitSeq int) []entities.ExchangeTurn {
	seqs := r.ResolveSeqs(idx, hitSeq)
	var out []entities.ExchangeTurn
	for _, seq := range seqs {
		if seq == hitSeq {
			continue
		}
		t, ok := idx.TurnsBySeq[seq]
		if !ok {
			continue
		}
		txt := t.ProseText()
		if txt == "" {
			txt = t.FullRenderedText()
		}
		out = append(out, entities.ExchangeTurn{
			Seq:                t.Seq,
			SourceMessageIndex: t.SourceMessageIndex,
			Role:               t.Role,
			Text:               txt,
		})
	}
	return out
}

// CausalContextTurns returns the strictly preceding causal context turn (j < hitSeq):
//   - For human/user turns: the immediately preceding assistant prose turn a_prev(s, i) = max{j < i : IsAssistantProse},
//     supplying the assistant proposal/question to short follow-up user rulings while returning empty for opening prompts.
//   - For assistant/tool turns: the enclosing preceding human prompt p(s, i) = max{j < i : IsHumanPrompt}.
// Because every returned turn satisfies j < hitSeq, a following assistant answer a(s, p) > p can never leak backward into p.
func (r *ExchangeFrameResolver) CausalContextTurns(idx *SessionTurnIndex, hitSeq int) []entities.ExchangeTurn {
	if idx == nil {
		return nil
	}
	cur, ok := idx.TurnsBySeq[hitSeq]
	if !ok {
		return nil
	}
	var prevSeq int
	var hasPrev bool
	if cur.Role == entities.RoleUser {
		prevSeq, hasPrev = lastLT(idx.Summaries, hitSeq)
	} else {
		prevSeq, hasPrev = lastLT(idx.Prompts, hitSeq)
	}
	if !hasPrev {
		return nil
	}
	pt, ok := idx.TurnsBySeq[prevSeq]
	if !ok {
		return nil
	}
	txt := pt.ProseText()
	if txt == "" {
		txt = pt.FullRenderedText()
	}
	return []entities.ExchangeTurn{{
		Seq:                pt.Seq,
		SourceMessageIndex: pt.SourceMessageIndex,
		Role:               pt.Role,
		Text:               txt,
	}}
}

// AttachFramesDeduplicated attaches Exchange Frames using the default "pre" contract
// (pre-populating taken with all Top-K primary turns, matching funes v1.14.0).
func (r *ExchangeFrameResolver) AttachFramesDeduplicated(
	hits []entities.RecallHit,
	indices map[string]*SessionTurnIndex,
) []entities.RecallHit {
	return r.AttachFramesWithMode(hits, indices, "pre")
}

// AttachFramesWithMode attaches Exchange Frames using explicit deduplication semantics:
//   - "pre" (matches funes v1.14.0): pre-populates taken with all Top-K primary turns before
//     attaching frames; zero duplicates, but earlier frames cannot include later primary hits.
//   - "incremental": populates taken in rank order (0..K-1) and skips emitting a later primary
//     hit if it was already rendered inside a higher-ranked hit's Exchange Frame (preserving
//     the "each (session_id, seq) rendered at most once" invariant while mitigating Proposition 1).
func (r *ExchangeFrameResolver) AttachFramesWithMode(
	hits []entities.RecallHit,
	indices map[string]*SessionTurnIndex,
	mode string,
) []entities.RecallHit {
	return r.AttachFramesWithModeLimit(hits, indices, mode, len(hits))
}

// AttachFramesWithModeLimit attaches Exchange Frames with explicit mode and output cap:
//   - "pre": pre-populates taken with Top-K primary turns (funes v1.14.0 contract).
//   - "incremental": rank-order deduplication over the truncated Top-K list (may emit < topK hits).
//   - "incremental-backfill": rank-order deduplication scanning past rank K to backfill up to topK hits.
func (r *ExchangeFrameResolver) AttachFramesWithModeLimit(
	hits []entities.RecallHit,
	indices map[string]*SessionTurnIndex,
	mode string,
	topK int,
) []entities.RecallHit {
	taken := make(map[entities.TurnKey]struct{}, len(hits)*4)
	if mode == "" {
		mode = "pre"
	}
	if topK <= 0 || topK > len(hits) {
		topK = len(hits)
	}

	if mode == "pre" {
		hits = hits[:topK]
		for _, h := range hits {
			taken[entities.TurnKey{SessionID: h.SessionID, Seq: h.Seq}] = struct{}{}
		}
		out := make([]entities.RecallHit, len(hits))
		for i, h := range hits {
			idx := indices[h.SessionID]
			if idx != nil {
				for _, seq := range r.ResolveSeqs(idx, h.Seq) {
					if seq == h.Seq {
						continue
					}
					key := entities.TurnKey{SessionID: h.SessionID, Seq: seq}
					if _, already := taken[key]; already {
						continue
					}
					t, ok := idx.TurnsBySeq[seq]
					if !ok {
						continue
					}
					taken[key] = struct{}{}
					txt := t.ProseText()
					if txt == "" {
						txt = t.FullRenderedText()
					}
					h.Exchange = append(h.Exchange, entities.ExchangeTurn{
						Seq:                t.Seq,
						SourceMessageIndex: t.SourceMessageIndex,
						Role:               t.Role,
						Text:               txt,
					})
				}
			}
			out[i] = h
		}
		return out
	}

	// Incremental rank-order deduplication (each turn rendered at most once).
	// "incremental" scans only the first topK hits; "incremental-backfill" backfills from hits[topK:].
	scan := hits
	if mode != "incremental-backfill" && mode != "inc-backfill" && len(scan) > topK {
		scan = scan[:topK]
	}
	out := make([]entities.RecallHit, 0, topK)
	for _, h := range scan {
		primaryKey := entities.TurnKey{SessionID: h.SessionID, Seq: h.Seq}
		if _, already := taken[primaryKey]; already {
			continue
		}
		taken[primaryKey] = struct{}{}
		idx := indices[h.SessionID]
		if idx != nil {
			for _, seq := range r.ResolveSeqs(idx, h.Seq) {
				if seq == h.Seq {
					continue
				}
				key := entities.TurnKey{SessionID: h.SessionID, Seq: seq}
				if _, already := taken[key]; already {
					continue
				}
				t, ok := idx.TurnsBySeq[seq]
				if !ok {
					continue
				}
				taken[key] = struct{}{}
				txt := t.ProseText()
				if txt == "" {
					txt = t.FullRenderedText()
				}
				h.Exchange = append(h.Exchange, entities.ExchangeTurn{
					Seq:                t.Seq,
					SourceMessageIndex: t.SourceMessageIndex,
					Role:               t.Role,
					Text:               txt,
				})
			}
		}
		out = append(out, h)
		if len(out) >= topK {
			break
		}
	}
	return out
}

func lastLE(sorted []int, target int) (int, bool) {
	i := sort.SearchInts(sorted, target+1) - 1
	if i >= 0 && i < len(sorted) {
		return sorted[i], true
	}
	return 0, false
}

func lastLT(sorted []int, target int) (int, bool) {
	i := sort.SearchInts(sorted, target) - 1
	if i >= 0 && i < len(sorted) {
		return sorted[i], true
	}
	return 0, false
}

func firstGT(sorted []int, target int) (int, bool) {
	i := sort.SearchInts(sorted, target+1)
	if i >= 0 && i < len(sorted) {
		return sorted[i], true
	}
	return 0, false
}

func lastInRange(sorted []int, lo, hi int) (int, bool) {
	i := sort.SearchInts(sorted, hi) - 1
	if i >= 0 && i < len(sorted) && sorted[i] >= lo {
		return sorted[i], true
	}
	return 0, false
}
