package services

import (
	"sort"

	"github.com/keriae/traj-rec/internal/domain/entities"
)

// RankedLane represents one ordered retrieval result list with a fusion weight.
type RankedLane struct {
	Weight float64
	Chunks []entities.ScoredChunk
}

// FusionEngine is a pure domain service implementing:
//  1. Weighted Reciprocal Rank Fusion (RRF) across lexical, dense, multi-query, and prose-boost lanes;
//  2. ShareByType round-robin pool allocation (preventing bulky tool_results from crowding prose);
//  3. Exchange-Frame Candidate Promotion (promoting assistant summary & next user ruling into the pool);
//  4. Zero-LLM Echo-Debiasing (swapping adjacent user-question / assistant-answer pairs).
type FusionEngine struct {
	rrfK          float64
	fwdWeight     float64
	bwdWeight     float64
	frameResolver *ExchangeFrameResolver
}

// NewFusionEngine constructs a FusionEngine with RRF constant k (default 60.0) and default directional weights (0.65 / 0.35).
func NewFusionEngine(rrfK float64, resolver *ExchangeFrameResolver) *FusionEngine {
	return NewFusionEngineWithWeights(rrfK, 0.65, 0.35, resolver)
}

// NewFusionEngineWithWeights constructs a FusionEngine with explicit directional frame promotion weights.
func NewFusionEngineWithWeights(rrfK, fwdWeight, bwdWeight float64, resolver *ExchangeFrameResolver) *FusionEngine {
	if rrfK <= 0 {
		rrfK = 60.0
	}
	if resolver == nil {
		resolver = NewExchangeFrameResolver()
	}
	return &FusionEngine{
		rrfK:          rrfK,
		fwdWeight:     fwdWeight,
		bwdWeight:     bwdWeight,
		frameResolver: resolver,
	}
}

// ShareByType selects up to limit chunks in round-robin order across BlockTypes
// (every type's #1, then #2, ...) so prose never loses its pool quota to tool traffic.
func ShareByType(chunks []entities.ScoredChunk, limit int) []entities.ScoredChunk {
	if limit <= 0 || len(chunks) == 0 {
		return nil
	}
	type rankedItem struct {
		depth int
		order int
		item  entities.ScoredChunk
	}
	depths := make(map[entities.BlockType]int, 4)
	items := make([]rankedItem, 0, len(chunks))
	for i, ch := range chunks {
		depths[ch.Chunk.BlockType]++
		items = append(items, rankedItem{
			depth: depths[ch.Chunk.BlockType],
			order: i,
			item:  ch,
		})
	}
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].depth != items[j].depth {
			return items[i].depth < items[j].depth
		}
		return items[i].order < items[j].order
	})
	if len(items) > limit {
		items = items[:limit]
	}
	out := make([]entities.ScoredChunk, len(items))
	for i, it := range items {
		out[i] = it.item
	}
	return out
}

// FuseChunks merges multiple RankedLanes at the chunk level by weighted RRF.
func (f *FusionEngine) FuseChunks(lanes []RankedLane, limit int) []entities.ScoredChunk {
	scores := make(map[entities.ChunkID]float64)
	byID := make(map[entities.ChunkID]entities.Chunk)

	for _, lane := range lanes {
		w := lane.Weight
		if w <= 0 {
			w = 1.0
		}
		for rank, sc := range lane.Chunks {
			id := sc.Chunk.ID
			scores[id] += w / (f.rrfK + float64(rank+1))
			if _, ok := byID[id]; !ok {
				byID[id] = sc.Chunk
			}
		}
	}

	out := make([]entities.ScoredChunk, 0, len(scores))
	for id, score := range scores {
		out = append(out, entities.ScoredChunk{
			Chunk: byID[id],
			Score: score,
		})
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].Chunk.ID < out[j].Chunk.ID
	})
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out
}

// FuseAndPromoteCandidates fuses multiple retrieval lanes to turn-level Candidates and,
// when enableFramePromo is true, explicitly promotes Exchange Frame turns (assistant final
// prose summary and next user ruling) into the candidate pool prior to reranking.
func (f *FusionEngine) FuseAndPromoteCandidates(
	lanes []RankedLane,
	indices map[string]*SessionTurnIndex,
	enableFramePromo bool,
	maxCandidates int,
) []entities.Candidate {
	return f.FuseAndPromoteCandidatesWithQuota(lanes, indices, enableFramePromo, maxCandidates, 0)
}

// FuseAndPromoteCandidatesWithQuota extends FuseAndPromoteCandidates with optional
// Session-Quota-Bounded Candidate Pooling (maxPerSession > 0), capping how many turns
// any single session can claim in the primary pass before backfilling up to maxCandidates.
func (f *FusionEngine) FuseAndPromoteCandidatesWithQuota(
	lanes []RankedLane,
	indices map[string]*SessionTurnIndex,
	enableFramePromo bool,
	maxCandidates int,
	maxPerSession int,
) []entities.Candidate {
	scores := make(map[entities.TurnKey]float64)
	best := make(map[entities.TurnKey]entities.Candidate)

	for _, lane := range lanes {
		w := lane.Weight
		if w <= 0 {
			w = 1.0
		}
		for rank, sc := range lane.Chunks {
			ch := sc.Chunk
			key := entities.TurnKey{SessionID: ch.SessionID, Seq: ch.Seq}
			scores[key] += w / (f.rrfK + float64(rank+1))

			cur, exists := best[key]
			if !exists || len(ch.Text) > len(cur.Passage) || cur.PromotedFromFrame {
				best[key] = entities.Candidate{
					SessionID:          ch.SessionID,
					Seq:                ch.Seq,
					SourceMessageIndex: ch.SourceMessageIndex,
					TurnUUID:           ch.TurnUUID,
					Timestamp:          ch.Timestamp,
					Role:               ch.Role,
					BlockType:          ch.BlockType,
					Harness:            ch.Harness,
					Repo:               ch.Repo,
					Workdir:            ch.Workdir,
					Passage:            ch.Text,
					PromotedFromFrame:  false,
				}
			}

			if !enableFramePromo {
				continue
			}
			idx := indices[ch.SessionID]
			if idx == nil {
				continue
			}
			for _, fseq := range f.frameResolver.ResolveSeqs(idx, ch.Seq) {
				if fseq == ch.Seq {
					continue
				}
				fturn, ok := idx.TurnsBySeq[fseq]
				if !ok {
					continue
				}
				fkey := entities.TurnKey{SessionID: ch.SessionID, Seq: fseq}
				// Favor forward turns (assistant final summary & next user decision) over opening prompts.
				alpha := f.bwdWeight
				if fseq > ch.Seq {
					alpha = f.fwdWeight
				}
				if alpha <= 0 {
					continue
				}
				scores[fkey] += (alpha * w) / (f.rrfK + float64(rank+2))
				if _, fexists := best[fkey]; !fexists {
					ftxt := fturn.ProseText()
					if ftxt == "" {
						ftxt = fturn.FullRenderedText()
					}
					best[fkey] = entities.Candidate{
						SessionID:          fturn.SessionID,
						Seq:                fturn.Seq,
						SourceMessageIndex: fturn.SourceMessageIndex,
						TurnUUID:           fturn.TurnUUID,
						Timestamp:          fturn.Timestamp,
						Role:               fturn.Role,
						BlockType:          entities.BlockTypeText,
						Harness:            fturn.Harness,
						Repo:               fturn.Repo,
						Workdir:            fturn.Workdir,
						Passage:            ftxt,
						FullTurnText:       ftxt,
						PromotedFromFrame:  true,
					}
				}
			}
		}
	}

	cands := make([]entities.Candidate, 0, len(scores))
	for key, score := range scores {
		c := best[key]
		c.FusedScore = score
		if idx := indices[c.SessionID]; idx != nil {
			if t, ok := idx.TurnsBySeq[c.Seq]; ok {
				ft := t.ProseText()
				if ft == "" {
					ft = t.FullRenderedText()
				}
				c.FullTurnText = ft
			}
			c.ContextTurns = f.frameResolver.ContextTurns(idx, c.Seq)
			c.CausalContextTurns = f.frameResolver.CausalContextTurns(idx, c.Seq)
		}
		cands = append(cands, c)
	}

	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].FusedScore != cands[j].FusedScore {
			return cands[i].FusedScore > cands[j].FusedScore
		}
		if cands[i].SessionID != cands[j].SessionID {
			return cands[i].SessionID < cands[j].SessionID
		}
		return cands[i].Seq < cands[j].Seq
	})
	if maxPerSession > 0 && maxCandidates > 0 && len(cands) > maxCandidates {
		primary := make([]entities.Candidate, 0, maxCandidates)
		overflow := make([]entities.Candidate, 0, len(cands))
		counts := make(map[string]int, maxCandidates)
		for _, c := range cands {
			if counts[c.SessionID] < maxPerSession {
				counts[c.SessionID]++
				primary = append(primary, c)
				if len(primary) == maxCandidates {
					break
				}
			} else {
				overflow = append(overflow, c)
			}
		}
		for _, c := range overflow {
			if len(primary) >= maxCandidates {
				break
			}
			primary = append(primary, c)
		}
		return primary
	}
	if maxCandidates > 0 && len(cands) > maxCandidates {
		cands = cands[:maxCandidates]
	}
	return cands
}

// EchoDebiasAdjacentQA applies the zero-LLM QA-Swap rule within a ranked slice:
// if a user turn immediately precedes an assistant reply from the same session (delta <= 2),
// swap them so the answering turn outranks the echoed user question.
func EchoDebiasAdjacentQA(cands []entities.Candidate) []entities.Candidate {
	out := make([]entities.Candidate, len(cands))
	copy(out, cands)
	changed := true
	for changed {
		changed = false
		for i := 0; i < len(out)-1; i++ {
			a, b := out[i], out[i+1]
			if a.SessionID == b.SessionID &&
				a.Role == entities.RoleUser &&
				b.Role == entities.RoleAssistant &&
				b.SourceMessageIndex > a.SourceMessageIndex &&
				b.SourceMessageIndex-a.SourceMessageIndex <= 2 {
				out[i], out[i+1] = out[i+1], out[i]
				changed = true
			}
		}
	}
	return out
}
