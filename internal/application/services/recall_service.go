package services

import (
	"context"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand"
	"strconv"
	"strings"
	"time"

	"github.com/keriae/traj-rec/internal/application/common"
	"github.com/keriae/traj-rec/internal/application/interfaces"
	"github.com/keriae/traj-rec/internal/application/mapper"
	"github.com/keriae/traj-rec/internal/application/query"
	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/events"
	"github.com/keriae/traj-rec/internal/domain/repositories"
	domainservices "github.com/keriae/traj-rec/internal/domain/services"
)

// RecallServiceImpl orchestrates the traj-rec retrieval pipeline:
//  1. Multi-Query Expansion (pluggable Strategy)
//  2. Per-block-type Hybrid BM25 + Vector Retrieval + Dedicated Prose-Boost Lane
//  3. Weighted RRF Fusion + Exchange-Frame Candidate Promotion
//  4. Pluggable Reranker (Noop, EchoDebias, Qwen3-Reranker HTTP, RankGPT Generic, or Answer-Oriented Listwise LLM)
//  5. Deduplicated Native Exchange Frame Attachment ("pre" or "incremental") & Agent-Format Rendering
type RecallServiceImpl struct {
	repo          repositories.TrajectoryRepository
	embedder      repositories.Embedder
	expander      repositories.QueryExpander
	reranker      repositories.Reranker
	frameResolver *domainservices.ExchangeFrameResolver
	publisher     repositories.EventPublisher
}

// NewRecallService constructs a RecallService with injected ports.
func NewRecallService(
	repo repositories.TrajectoryRepository,
	embedder repositories.Embedder,
	expander repositories.QueryExpander,
	reranker repositories.Reranker,
	publisher repositories.EventPublisher,
) interfaces.RecallService {
	return &RecallServiceImpl{
		repo:          repo,
		embedder:      embedder,
		expander:      expander,
		reranker:      reranker,
		frameResolver: domainservices.NewExchangeFrameResolver(),
		publisher:     publisher,
	}
}

// Recall executes the full end-to-end trajectory retrieval pipeline with fine-grained telemetry.
func (s *RecallServiceImpl) Recall(ctx context.Context, q *query.RecallQuery) (*query.RecallQueryResult, error) {
	if q == nil || strings.TrimSpace(q.Question) == "" {
		return nil, entities.ErrEmptyQuery
	}
	policy := q.Policy
	if policy.TopK == 0 {
		policy = entities.DefaultRetrievalPolicy()
	}
	if policy.EnableFramePromo && policy.FrameFwdWeight == 0 && policy.FrameBwdWeight == 0 {
		policy.FrameFwdWeight = 0.65
		policy.FrameBwdWeight = 0.35
	}
	if policy.FrameDedupMode == "" {
		policy.FrameDedupMode = "pre"
	}
	if err := policy.Validate(); err != nil {
		return nil, err
	}

	tStart := time.Now()
	fallbackCount := 0

	// Stage 1: Multi-Query Expansion
	tExpStart := time.Now()
	queries := []string{strings.TrimSpace(q.Question)}
	expanderName := "noop"
	if s.expander != nil {
		expanderName = s.expander.Name()
		expanded, err := s.expander.Expand(ctx, q.Question)
		if err != nil {
			fallbackCount++
		} else if len(expanded) > 0 {
			queries = expanded
		}
	}
	expandMS := time.Since(tExpStart).Milliseconds()

	// Stage 2: Hybrid Multi-Lane Retrieval (Per-block-type ShareByType + Prose-Boost)
	tRetStart := time.Now()
	var embedQMS, bm25MS, vecMS int64
	fusion := domainservices.NewFusionEngineWithWeights(policy.RRFK, policy.FrameFwdWeight, policy.FrameBwdWeight, s.frameResolver)
	var lanes []domainservices.RankedLane
	sessionSet := make(map[string]struct{})
	var rawBM25Q0, rawVecQ0 []float64

	hasVec, _ := s.repo.HasVectors(ctx)
	useVec := policy.EnableVector && s.embedder != nil && s.embedder.ModelID() != "" && s.embedder.ModelID() != "noop" && hasVec

	for qIdx, subQuery := range queries {
		weight := 1.0
		if qIdx == 0 {
			weight = 1.5
		}

		var qVec []float32
		if useVec {
			tEq := time.Now()
			v, err := s.embedder.EmbedQuery(ctx, subQuery)
			embedQMS += time.Since(tEq).Milliseconds()
			if err != nil {
				fallbackCount++
			} else if len(v) > 0 {
				qVec = v
			}
		}

		// Single wide FTS5 BM25 scan partitioned in memory by block_type.
		tBm := time.Now()
		bm25ByType := make(map[entities.BlockType][]entities.ScoredChunk, 4)
		bm25Filter := q.Filter
		if policy.DisableStopwordFilter {
			bm25Filter.DisableStopwordFilter = true
		}
		if q.Filter.BlockType != nil {
			hits, err := s.repo.SearchBM25(ctx, subQuery, bm25Filter, policy.PoolPerLane)
			if err != nil {
				return nil, fmt.Errorf("bm25 search failed: %w", err)
			}
			bm25ByType[*q.Filter.BlockType] = hits
			if qIdx == 0 {
				rawBM25Q0 = extractChunkScores(hits, 40)
			}
		} else {
			wideLimit := policy.PoolPerLane * 16
			if wideLimit < 512 {
				wideLimit = 512
			}
			allBM25, err := s.repo.SearchBM25(ctx, subQuery, bm25Filter, wideLimit)
			if err != nil {
				return nil, fmt.Errorf("bm25 search failed: %w", err)
			}
			if qIdx == 0 {
				rawBM25Q0 = extractChunkScores(allBM25, 40)
			}
			for _, sc := range allBM25 {
				bt := sc.Chunk.BlockType
				if len(bm25ByType[bt]) < policy.PoolPerLane {
					bm25ByType[bt] = append(bm25ByType[bt], sc)
				}
			}
		}
		bm25MS += time.Since(tBm).Milliseconds()

		blockTypes := entities.AllBlockTypes
		if q.Filter.BlockType != nil {
			blockTypes = []entities.BlockType{*q.Filter.BlockType}
		}
		var perTypeFused []entities.ScoredChunk
		vecByType := make(map[entities.BlockType][]entities.ScoredChunk, 4)
		for _, bt := range blockTypes {
			btCopy := bt
			subFilter := q.Filter
			subFilter.BlockType = &btCopy
			subFilter.VectorDim = policy.VectorDim
			var subLanes []domainservices.RankedLane

			if bm25Hits := bm25ByType[bt]; len(bm25Hits) > 0 {
				subLanes = append(subLanes, domainservices.RankedLane{Weight: 1.0, Chunks: bm25Hits})
			}

			if len(qVec) > 0 {
				tVc := time.Now()
				vecHits, err := s.repo.SearchVector(ctx, qVec, subFilter, policy.PoolPerLane)
				vecMS += time.Since(tVc).Milliseconds()
				if err != nil {
					fallbackCount++
				} else if len(vecHits) > 0 {
					vecByType[bt] = vecHits
					if qIdx == 0 && bt == entities.BlockTypeText {
						rawVecQ0 = extractChunkScores(vecHits, 40)
					}
					subLanes = append(subLanes, domainservices.RankedLane{Weight: 1.0, Chunks: vecHits})
				}
			}

			if len(subLanes) > 0 {
				fusedType := fusion.FuseChunks(subLanes, policy.PoolPerLane)
				perTypeFused = append(perTypeFused, fusedType...)
			}
		}
		balanced := domainservices.ShareByType(perTypeFused, policy.PoolPerLane)
		if len(balanced) > 0 {
			lanes = append(lanes, domainservices.RankedLane{Weight: weight, Chunks: balanced})
			for _, sc := range balanced {
				sessionSet[sc.Chunk.SessionID] = struct{}{}
			}
		}

		// Dedicated Prose-Boost lane (--type text) for top-2 queries.
		if policy.EnableProseBoost && q.Filter.BlockType == nil && qIdx < 2 {
			var proseLanes []domainservices.RankedLane
			if bm25Prose := bm25ByType[entities.BlockTypeText]; len(bm25Prose) > 0 {
				proseLanes = append(proseLanes, domainservices.RankedLane{Weight: 1.0, Chunks: bm25Prose})
			}
			if vecProse := vecByType[entities.BlockTypeText]; len(vecProse) > 0 {
				proseLanes = append(proseLanes, domainservices.RankedLane{Weight: 1.0, Chunks: vecProse})
			}
			if len(proseLanes) > 0 {
				proseFused := fusion.FuseChunks(proseLanes, policy.PoolPerLane)
				lanes = append(lanes, domainservices.RankedLane{Weight: weight * 0.9, Chunks: proseFused})
				for _, sc := range proseFused {
					sessionSet[sc.Chunk.SessionID] = struct{}{}
				}
			}
		}
	}

	// Stage 3: Load session turns for Exchange Frame Promotion & Context Attachment
	tFrm := time.Now()
	sessionIDs := make([]string, 0, len(sessionSet))
	for sid := range sessionSet {
		sessionIDs = append(sessionIDs, sid)
	}
	turnsMap, err := s.repo.GetTurnsBySessions(ctx, sessionIDs)
	if err != nil {
		return nil, fmt.Errorf("loading session turns for exchange frames: %w", err)
	}
	turnIndices := make(map[string]*domainservices.SessionTurnIndex, len(turnsMap))
	for sid, turns := range turnsMap {
		turnIndices[sid] = domainservices.BuildSessionTurnIndex(sid, turns)
	}

	candidates := fusion.FuseAndPromoteCandidatesWithQuota(lanes, turnIndices, policy.EnableFramePromo, policy.MaxCandidates, policy.MaxPerSession)
	frameLoadMS := time.Since(tFrm).Milliseconds()
	retrieveMS := time.Since(tRetStart).Milliseconds()

	// Compute Stage-1 QPP signals over canonical RRF-sorted candidates before any order permutation.
	qpp := computeStage1QPPFull(candidates)
	rawBM25QPP := computeRawScoreQPP(rawBM25Q0)
	rawVecQPP := computeRawScoreQPP(rawVecQ0)

	// Optional candidate order permutation for Positional Bias / Order-Sensitivity Audits.
	rerankInput := permuteCandidates(candidates, policy.CandidateOrder, q.Question)

	// Stage 4: Reranking
	tRerankStart := time.Now()
	rerankerName := "noop"
	ranked := rerankInput
	confident := true
	confScore := 1.0
	if s.reranker != nil && len(rerankInput) > 0 {
		rerankerName = s.reranker.Name()
		if gcr, ok := s.reranker.(repositories.GradedConfidenceReranker); ok {
			reranked, conf, score, err := gcr.RerankWithGradedConfidence(ctx, q.Question, rerankInput, policy.TopK)
			if err != nil {
				fallbackCount++
				confident = false
				confScore = 0.0
			} else if len(reranked) > 0 {
				ranked = reranked
				confident = conf
				confScore = score
			}
		} else if cr, ok := s.reranker.(repositories.ConfidenceReranker); ok {
			reranked, conf, err := cr.RerankWithConfidence(ctx, q.Question, rerankInput, policy.TopK)
			if err != nil {
				fallbackCount++
				confident = false
				confScore = 0.0
			} else if len(reranked) > 0 {
				ranked = reranked
				confident = conf
				if conf {
					confScore = 1.0
				} else {
					confScore = 0.0
				}
			}
		} else {
			reranked, err := s.reranker.Rerank(ctx, q.Question, rerankInput, policy.TopK)
			if err != nil {
				fallbackCount++
			} else if len(reranked) > 0 {
				ranked = reranked
			}
		}
	}
	// Compute Stage-2 score QPP (meaningful for calibrated pointwise cross-encoders like Qwen3-Reranker-4B).
	s2Top1, s2Margin, s2Ent := computeStage2ScoreQPP(ranked)
	isBackfill := policy.FrameDedupMode == "incremental-backfill" || policy.FrameDedupMode == "inc-backfill"
	if isBackfill {
		seenKey := make(map[entities.TurnKey]struct{}, len(ranked))
		for _, c := range ranked {
			seenKey[entities.TurnKey{SessionID: c.SessionID, Seq: c.Seq}] = struct{}{}
		}
		for _, c := range candidates {
			k := entities.TurnKey{SessionID: c.SessionID, Seq: c.Seq}
			if _, ok := seenKey[k]; !ok {
				seenKey[k] = struct{}{}
				ranked = append(ranked, c)
			}
		}
	} else if len(ranked) > policy.TopK {
		ranked = ranked[:policy.TopK]
	}
	rerankMS := time.Since(tRerankStart).Milliseconds()

	// Compute Stage-1 / Stage-2 structural rank disagreement features.
	s12Top1Rank, s12Jaccard8 := computeStage12Disagreement(candidates, ranked)

	// Stage 5: Convert to RecallHits & attach deduplicated Exchange Frames
	domainHits := make([]entities.RecallHit, len(ranked))
	for i, c := range ranked {
		passage := c.Passage
		if passage == "" {
			passage = c.FullTurnText
		}
		domainHits[i] = entities.RecallHit{
			SessionID:          c.SessionID,
			Seq:                c.Seq,
			SourceMessageIndex: c.SourceMessageIndex,
			TurnUUID:           c.TurnUUID,
			Timestamp:          c.Timestamp,
			Role:               c.Role,
			BlockType:          c.BlockType,
			Harness:            c.Harness,
			Workdir:            c.Workdir,
			Passage:            passage,
			Score:              c.FusedScore,
		}
	}
	if policy.EnableFrameOut {
		domainHits = s.frameResolver.AttachFramesWithModeLimit(domainHits, turnIndices, policy.FrameDedupMode, policy.TopK)
	}

	hitDTOs := make([]common.HitDTO, len(domainHits))
	for i, h := range domainHits {
		hitDTOs[i] = mapper.ToHitDTO(h)
	}
	rendered := mapper.RenderRecallAgentFormat(hitDTOs, q.Oneline)
	totalMS := time.Since(tStart).Milliseconds()

	if s.publisher != nil {
		_ = s.publisher.Publish(ctx, events.NewRecallExecutedEvent(q.Question, len(candidates), len(hitDTOs), len(rendered), totalMS))
	}

	return &query.RecallQueryResult{
		Query:           q.Question,
		ExpandedQueries: queries,
		CandidateCount:  len(candidates),
		Hits:            hitDTOs,
		Rendered:        rendered,
		ReplyChars:      len(rendered),
		ExpandMS:        expandMS,
		EmbedQueryMS:    embedQMS,
		BM25MS:          bm25MS,
		VectorMS:        vecMS,
		FrameLoadMS:     frameLoadMS,
		RetrieveMS:      retrieveMS,
		RerankMS:        rerankMS,
		TotalMS:         totalMS,
		ExpanderName:    expanderName,
		RerankerName:    rerankerName,
		Confident:            confident,
		ConfidenceScore:      confScore,
		FallbackCount:        fallbackCount,
		Stage1Margin:         qpp.margin,
		Stage1Entropy:        qpp.entropy,
		Stage1NQC:            qpp.nqc,
		Stage1WIG:            qpp.wig,
		Stage1SMV:            qpp.smv,
		Stage1StdTop8:        qpp.std8,
		Stage1UniqueSessions: qpp.uniqueSessions,
		Stage1TopSessShare:   qpp.topSessShare,
		Stage12Top1Rank:      s12Top1Rank,
		Stage12Jaccard8:      s12Jaccard8,
		RawBM25WIG:           rawBM25QPP.wig,
		RawBM25NQC:           rawBM25QPP.nqc,
		RawBM25Std8:          rawBM25QPP.std8,
		RawBM25Margin:        rawBM25QPP.margin,
		RawVecWIG:            rawVecQPP.wig,
		RawVecNQC:            rawVecQPP.nqc,
		RawVecStd8:           rawVecQPP.std8,
		RawVecMargin:         rawVecQPP.margin,
		Stage2Top1Score:      s2Top1,
		Stage2Margin12:       s2Margin,
		Stage2Entropy8:       s2Ent,
	}, nil
}

type stage1QPPFeatures struct {
	margin         float64
	entropy        float64
	nqc            float64
	wig            float64
	smv            float64
	std8           float64
	uniqueSessions int
	topSessShare   float64
}

func computeStage1QPPFull(cands []entities.Candidate) stage1QPPFeatures {
	if len(cands) == 0 {
		return stage1QPPFeatures{entropy: 1.0}
	}
	sessAll := make(map[string]struct{}, len(cands))
	var poolSum float64
	for _, c := range cands {
		sessAll[c.SessionID] = struct{}{}
		if c.FusedScore > 0 {
			poolSum += c.FusedScore
		}
	}
	poolMean := poolSum / float64(len(cands))
	if poolMean <= 1e-12 {
		poolMean = 1e-12
	}

	if len(cands) == 1 {
		return stage1QPPFeatures{
			margin:         cands[0].FusedScore,
			entropy:        0.0,
			uniqueSessions: 1,
			topSessShare:   1.0,
		}
	}

	margin := cands[0].FusedScore - cands[1].FusedScore
	topN := 8
	if len(cands) < topN {
		topN = len(cands)
	}
	var topSum float64
	topSessCnt := make(map[string]int, topN)
	maxSessCnt := 0
	for i := 0; i < topN; i++ {
		if cands[i].FusedScore > 0 {
			topSum += cands[i].FusedScore
		}
		topSessCnt[cands[i].SessionID]++
		if topSessCnt[cands[i].SessionID] > maxSessCnt {
			maxSessCnt = topSessCnt[cands[i].SessionID]
		}
	}
	topMean := topSum / float64(topN)
	topSessShare := float64(maxSessCnt) / float64(topN)

	// Normalized Top-8 Entropy
	entropy := 1.0
	if topSum > 0 {
		var h float64
		for i := 0; i < topN; i++ {
			if cands[i].FusedScore <= 0 {
				continue
			}
			p := cands[i].FusedScore / topSum
			h -= p * math.Log(p)
		}
		maxH := math.Log(float64(topN))
		if maxH > 0 {
			entropy = h / maxH
		}
	}

	// Top-8 StdDev (sigma_k), NQC (Shtok et al., TOIS 2012), WIG (Zhou & Croft, SIGIR 2007), SMV (Tao & Wu, 2014)
	var varSum, wigSum, smvSum float64
	for i := 0; i < topN; i++ {
		s := cands[i].FusedScore
		diff := s - topMean
		varSum += diff * diff
		wigSum += (s - poolMean)
		if s > 1e-12 && topMean > 1e-12 {
			smvSum += s * math.Abs(math.Log(s/topMean))
		}
	}
	std8 := math.Sqrt(varSum / float64(topN))
	nqc := std8 / poolMean
	wig := wigSum / float64(topN)
	smv := (smvSum / float64(topN)) / poolMean

	return stage1QPPFeatures{
		margin:         margin,
		entropy:        entropy,
		nqc:            nqc,
		wig:            wig,
		smv:            smv,
		std8:           std8,
		uniqueSessions: len(sessAll),
		topSessShare:   topSessShare,
	}
}

type rawScoreQPP struct {
	wig    float64
	nqc    float64
	std8   float64
	margin float64
}

func extractChunkScores(chunks []entities.ScoredChunk, maxN int) []float64 {
	n := len(chunks)
	if maxN > 0 && n > maxN {
		n = maxN
	}
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = chunks[i].Score
	}
	return out
}

func computeRawScoreQPP(scores []float64) rawScoreQPP {
	if len(scores) == 0 {
		return rawScoreQPP{}
	}
	var poolSum float64
	for _, sc := range scores {
		poolSum += sc
	}
	poolMean := poolSum / float64(len(scores))
	if math.Abs(poolMean) <= 1e-12 {
		poolMean = 1e-12
	}
	topN := 8
	if len(scores) < topN {
		topN = len(scores)
	}
	var topSum, wigSum, varSum float64
	for i := 0; i < topN; i++ {
		topSum += scores[i]
		wigSum += scores[i] - poolMean
	}
	topMean := topSum / float64(topN)
	for i := 0; i < topN; i++ {
		d := scores[i] - topMean
		varSum += d * d
	}
	std8 := math.Sqrt(varSum / float64(topN))
	margin := scores[0]
	if len(scores) > 1 {
		margin = scores[0] - scores[1]
	}
	return rawScoreQPP{
		wig:    wigSum / float64(topN),
		nqc:    std8 / math.Abs(poolMean),
		std8:   std8,
		margin: margin,
	}
}

func computeStage2ScoreQPP(ranked []entities.Candidate) (top1, margin12, entropy8 float64) {
	if len(ranked) == 0 {
		return 0, 0, 1.0
	}
	top1 = ranked[0].FusedScore
	if len(ranked) > 1 {
		margin12 = ranked[0].FusedScore - ranked[1].FusedScore
	}
	topN := 8
	if len(ranked) < topN {
		topN = len(ranked)
	}
	var sum float64
	for i := 0; i < topN; i++ {
		if ranked[i].FusedScore > 0 {
			sum += ranked[i].FusedScore
		}
	}
	if sum <= 0 || topN <= 1 {
		return top1, margin12, 1.0
	}
	var h float64
	for i := 0; i < topN; i++ {
		if ranked[i].FusedScore <= 0 {
			continue
		}
		p := ranked[i].FusedScore / sum
		h -= p * math.Log(p)
	}
	return top1, margin12, h / math.Log(float64(topN))
}

func computeStage12Disagreement(stage1, stage2 []entities.Candidate) (top1Rank int, jaccard8 float64) {
	if len(stage1) == 0 || len(stage2) == 0 {
		return 0, 0
	}
	s1Rank := make(map[entities.TurnKey]int, len(stage1))
	for i, c := range stage1 {
		s1Rank[entities.TurnKey{SessionID: c.SessionID, Seq: c.Seq}] = i + 1
	}
	top1Key := entities.TurnKey{SessionID: stage2[0].SessionID, Seq: stage2[0].Seq}
	top1Rank = s1Rank[top1Key]

	k1 := 8
	if len(stage1) < k1 {
		k1 = len(stage1)
	}
	k2 := 8
	if len(stage2) < k2 {
		k2 = len(stage2)
	}
	set1 := make(map[entities.TurnKey]struct{}, k1)
	for i := 0; i < k1; i++ {
		set1[entities.TurnKey{SessionID: stage1[i].SessionID, Seq: stage1[i].Seq}] = struct{}{}
	}
	inter := 0
	union := len(set1)
	seen2 := make(map[entities.TurnKey]struct{}, k2)
	for i := 0; i < k2; i++ {
		k := entities.TurnKey{SessionID: stage2[i].SessionID, Seq: stage2[i].Seq}
		if _, dup := seen2[k]; dup {
			continue
		}
		seen2[k] = struct{}{}
		if _, ok := set1[k]; ok {
			inter++
		} else {
			union++
		}
	}
	if union > 0 {
		jaccard8 = float64(inter) / float64(union)
	}
	return top1Rank, jaccard8
}

func permuteCandidates(cands []entities.Candidate, order, queryText string) []entities.Candidate {
	ord := strings.ToLower(strings.TrimSpace(order))
	if ord == "" || ord == "rrf" || len(cands) <= 1 {
		return cands
	}
	out := make([]entities.Candidate, len(cands))
	copy(out, cands)
	if ord == "reverse" {
		for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
			out[i], out[j] = out[j], out[i]
		}
		return out
	}
	if strings.HasPrefix(ord, "shuffle") {
		var seed int64 = 42
		if parts := strings.SplitN(ord, ":", 2); len(parts) == 2 {
			if parsed, err := strconv.ParseInt(parts[1], 10, 64); err == nil {
				seed = parsed
			}
		}
		h := fnv.New64a()
		_, _ = h.Write([]byte(queryText))
		rng := rand.New(rand.NewSource(seed ^ int64(h.Sum64())))
		rng.Shuffle(len(out), func(i, j int) {
			out[i], out[j] = out[j], out[i]
		})
		return out
	}
	return out
}

// GetTurns loads verbatim turns in a [From, To] sequence range.
func (s *RecallServiceImpl) GetTurns(ctx context.Context, q *query.GetTurnsQuery) (*query.GetTurnsResult, error) {
	if q == nil || strings.TrimSpace(q.SessionID) == "" {
		return nil, fmt.Errorf("%w: session_id is required", entities.ErrValidation)
	}
	if q.From != nil && q.To != nil && *q.From > *q.To {
		return nil, fmt.Errorf("%w: from (%d) > to (%d)", entities.ErrInvalidTurnRange, *q.From, *q.To)
	}
	turns, total, err := s.repo.GetSessionTurns(ctx, q.SessionID, q.From, q.To)
	if err != nil {
		return nil, err
	}
	dtos := make([]common.TurnDTO, len(turns))
	for i, t := range turns {
		dtos[i] = mapper.ToTurnDTO(t)
	}
	rendered := mapper.RenderTurnsAgentFormat(q.SessionID, dtos, total, q.MaxChars)
	return &query.GetTurnsResult{
		SessionID:  q.SessionID,
		TotalTurns: total,
		Turns:      dtos,
		Rendered:   rendered,
	}, nil
}

// ListSessions lists indexed sessions with pagination.
func (s *RecallServiceImpl) ListSessions(ctx context.Context, q *query.ListSessionsQuery) (*query.ListSessionsResult, error) {
	limit := 50
	offset := 0
	var filter entities.RecallFilter
	if q != nil {
		filter = q.Filter
		if q.Limit > 0 {
			limit = q.Limit
		}
		if limit > 200 {
			limit = 200
		}
		if q.Offset > 0 {
			offset = q.Offset
		}
	}
	sessions, total, err := s.repo.ListSessions(ctx, filter, limit, offset)
	if err != nil {
		return nil, err
	}
	dtos := make([]common.SessionSummaryDTO, len(sessions))
	for i, sess := range sessions {
		dtos[i] = mapper.ToSessionSummaryDTO(sess)
	}
	return &query.ListSessionsResult{Sessions: dtos, Total: total}, nil
}

// ScanSession executes exact literal substring scanning across a session.
func (s *RecallServiceImpl) ScanSession(ctx context.Context, q *query.ScanSessionQuery) (*query.ScanSessionResult, error) {
	if q == nil || strings.TrimSpace(q.SessionID) == "" || q.Needle == "" {
		return nil, entities.ErrEmptyQuery
	}
	ctxChars := q.ContextChars
	if ctxChars <= 0 {
		ctxChars = 100
	}
	matches, err := s.repo.ScanLiteral(ctx, q.SessionID, q.Needle, q.IgnoreCase, q.From, q.To, ctxChars)
	if err != nil {
		return nil, err
	}
	dtos := make([]common.ScanMatchDTO, len(matches))
	for i, m := range matches {
		dtos[i] = mapper.ToScanMatchDTO(m)
	}
	return &query.ScanSessionResult{
		SessionID: q.SessionID,
		Needle:    q.Needle,
		Matches:   dtos,
	}, nil
}

// Status returns corpus coverage statistics.
func (s *RecallServiceImpl) Status(ctx context.Context) (*common.CorpusStatsDTO, error) {
	stats, err := s.repo.Stats(ctx)
	if err != nil {
		return nil, err
	}
	dto := mapper.ToCorpusStatsDTO(stats)
	return &dto, nil
}
