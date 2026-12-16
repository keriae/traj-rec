package services

import (
	"context"

	"github.com/keriae/traj-rec/internal/application/common"
	"github.com/keriae/traj-rec/internal/application/interfaces"
	"github.com/keriae/traj-rec/internal/application/query"
)

// AdaptiveRecallService is a Decorator around RecallService implementing
// Confidence-Gated Selective Escalation (Algorithm 2):
//  1. Execute the fast path (single-query Hybrid + zero-thinking listwise rerank).
//  2. When confThreshold > 0 (graded mode), return immediately iff ConfidenceScore > confThreshold;
//     otherwise (binary mode, confThreshold <= 0), return immediately iff Confident == true.
//  3. Otherwise escalate to the deep path (Multi-Query Expansion + reasoning listwise rerank
//     with expanded candidate pool) and aggregate end-to-end latency metrics.
type AdaptiveRecallService struct {
	fast           interfaces.RecallService
	deep           interfaces.RecallService
	deepCandidates int
	confThreshold  float64 // Optional graded threshold tau_c in (0, 1]; <= 0 selects binary mode.
}

// NewAdaptiveRecallService constructs a binary confidence-gated two-tier RecallService.
func NewAdaptiveRecallService(fast, deep interfaces.RecallService, deepCandidates int) interfaces.RecallService {
	return NewAdaptiveRecallServiceWithThreshold(fast, deep, deepCandidates, 0)
}

// NewAdaptiveRecallServiceWithThreshold constructs a two-tier RecallService with an explicit
// graded-confidence escalation threshold tau_c in (0, 1] (escalates when ConfidenceScore <= tau_c).
// Passing confThreshold <= 0 falls back to binary Confident gating.
func NewAdaptiveRecallServiceWithThreshold(fast, deep interfaces.RecallService, deepCandidates int, confThreshold float64) interfaces.RecallService {
	if deepCandidates <= 0 {
		deepCandidates = 50
	}
	if confThreshold > 1.0 {
		confThreshold = confThreshold / 100.0
	}
	return &AdaptiveRecallService{
		fast:           fast,
		deep:           deep,
		deepCandidates: deepCandidates,
		confThreshold:  confThreshold,
	}
}

func (a *AdaptiveRecallService) Recall(ctx context.Context, q *query.RecallQuery) (*query.RecallQueryResult, error) {
	fastRes, err := a.fast.Recall(ctx, q)
	if err != nil {
		return nil, err
	}
	keepFast := fastRes.Confident
	if a.confThreshold > 0 {
		keepFast = fastRes.ConfidenceScore > a.confThreshold
	}
	if keepFast || a.deep == nil {
		fastRes.Escalated = false
		fastRes.FastHits = fastRes.Hits
		return fastRes, nil
	}

	deepQ := *q
	if deepQ.Policy.MaxCandidates < a.deepCandidates {
		deepQ.Policy.MaxCandidates = a.deepCandidates
	}
	deepRes, err := a.deep.Recall(ctx, &deepQ)
	if err != nil {
		// Graceful fallback to fast-path hits if escalation encounters an error.
		fastRes.Escalated = false
		fastRes.FastHits = fastRes.Hits
		fastRes.FallbackCount++
		return fastRes, nil
	}
	deepRes.Escalated = true
	deepRes.FastHits = fastRes.Hits
	deepRes.ConfidenceScore = fastRes.ConfidenceScore
	deepRes.Stage1Margin = fastRes.Stage1Margin
	deepRes.Stage1Entropy = fastRes.Stage1Entropy
	deepRes.Stage1NQC = fastRes.Stage1NQC
	deepRes.Stage1WIG = fastRes.Stage1WIG
	deepRes.Stage1SMV = fastRes.Stage1SMV
	deepRes.Stage1StdTop8 = fastRes.Stage1StdTop8
	deepRes.Stage1UniqueSessions = fastRes.Stage1UniqueSessions
	deepRes.Stage1TopSessShare = fastRes.Stage1TopSessShare
	deepRes.Stage12Top1Rank = fastRes.Stage12Top1Rank
	deepRes.Stage12Jaccard8 = fastRes.Stage12Jaccard8
	deepRes.RawBM25WIG = fastRes.RawBM25WIG
	deepRes.RawBM25NQC = fastRes.RawBM25NQC
	deepRes.RawBM25Std8 = fastRes.RawBM25Std8
	deepRes.RawBM25Margin = fastRes.RawBM25Margin
	deepRes.RawVecWIG = fastRes.RawVecWIG
	deepRes.RawVecNQC = fastRes.RawVecNQC
	deepRes.RawVecStd8 = fastRes.RawVecStd8
	deepRes.RawVecMargin = fastRes.RawVecMargin
	deepRes.ExpandMS += fastRes.ExpandMS
	deepRes.EmbedQueryMS += fastRes.EmbedQueryMS
	deepRes.BM25MS += fastRes.BM25MS
	deepRes.VectorMS += fastRes.VectorMS
	deepRes.FrameLoadMS += fastRes.FrameLoadMS
	deepRes.RetrieveMS += fastRes.RetrieveMS
	deepRes.RerankMS += fastRes.RerankMS
	deepRes.TotalMS += fastRes.TotalMS
	deepRes.FallbackCount += fastRes.FallbackCount
	return deepRes, nil
}

func (a *AdaptiveRecallService) GetTurns(ctx context.Context, q *query.GetTurnsQuery) (*query.GetTurnsResult, error) {
	return a.fast.GetTurns(ctx, q)
}

func (a *AdaptiveRecallService) ListSessions(ctx context.Context, q *query.ListSessionsQuery) (*query.ListSessionsResult, error) {
	return a.fast.ListSessions(ctx, q)
}

func (a *AdaptiveRecallService) ScanSession(ctx context.Context, q *query.ScanSessionQuery) (*query.ScanSessionResult, error) {
	return a.fast.ScanSession(ctx, q)
}

func (a *AdaptiveRecallService) Status(ctx context.Context) (*common.CorpusStatsDTO, error) {
	return a.fast.Status(ctx)
}
