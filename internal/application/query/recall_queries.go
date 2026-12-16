package query

import (
	"github.com/keriae/traj-rec/internal/application/common"
	"github.com/keriae/traj-rec/internal/domain/entities"
)

// RecallQuery asks the trajectory store for passages answering a retrospective question.
type RecallQuery struct {
	Question string
	Filter   entities.RecallFilter
	Policy   entities.RetrievalPolicy
	Oneline  bool
}

// RecallQueryResult carries both structured HitDTOs (for programmatic eval / JSON API)
// and the stable agent-format text rendering (for CLI & MCP), plus detailed systems telemetry.
type RecallQueryResult struct {
	Query           string          `json:"query"`
	ExpandedQueries []string        `json:"expanded_queries"`
	CandidateCount  int             `json:"candidate_count"`
	Hits            []common.HitDTO `json:"hits"`
	FastHits        []common.HitDTO `json:"fast_hits,omitempty"` // Paired pre-escalation hits (Adaptive mode)
	Rendered        string          `json:"rendered"`
	ReplyChars      int             `json:"reply_chars"`
	ExpandMS        int64           `json:"expand_ms"`
	EmbedQueryMS    int64           `json:"embed_query_ms"`
	BM25MS          int64           `json:"bm25_ms"`
	VectorMS        int64           `json:"vector_ms"`
	FrameLoadMS     int64           `json:"frame_load_ms"`
	RetrieveMS      int64           `json:"retrieve_ms"`
	RerankMS        int64           `json:"rerank_ms"`
	TotalMS         int64           `json:"total_ms"`
	ExpanderName    string          `json:"expander"`
	RerankerName    string          `json:"reranker"`
	Confident            bool            `json:"confident"`
	ConfidenceScore      float64         `json:"confidence_score"` // Continuous calibrated confidence in [0, 1]
	Escalated            bool            `json:"escalated"`
	FallbackCount        int             `json:"fallback_count"`
	Stage1Margin         float64         `json:"stage1_margin"`          // Top-1 minus Top-2 fused RRF score (QPP signal)
	Stage1Entropy        float64         `json:"stage1_entropy"`         // Normalized entropy of Top-8 fused RRF scores (QPP signal)
	Stage1NQC            float64         `json:"stage1_nqc"`             // Normalized Query Commitment (Shtok et al., TOIS 2012)
	Stage1WIG            float64         `json:"stage1_wig"`             // Weighted Information Gain (Zhou & Croft, SIGIR 2007)
	Stage1SMV            float64         `json:"stage1_smv"`             // Score Magnitude & Variance (Tao & Wu, 2014)
	Stage1StdTop8        float64         `json:"stage1_std8"`            // Top-8 score std-dev (sigma_k)
	Stage1UniqueSessions int             `json:"stage1_unique_sessions"` // Distinct sessions in Top-M candidate pool (U_M)
	Stage1TopSessShare   float64         `json:"stage1_top_sess_share"`  // Share of Top-8 candidates from modal session
	Stage12Top1Rank      int             `json:"stage12_top1_rank"`      // 1-indexed Stage-1 rank of Stage-2 Rank-1 hit
	Stage12Jaccard8      float64         `json:"stage12_jaccard8"`       // Jaccard overlap between Stage-1 & Stage-2 Top-8
	RawBM25WIG           float64         `json:"raw_bm25_wig,omitempty"`
	RawBM25NQC           float64         `json:"raw_bm25_nqc,omitempty"`
	RawBM25Std8          float64         `json:"raw_bm25_std8,omitempty"`
	RawBM25Margin        float64         `json:"raw_bm25_margin,omitempty"`
	RawVecWIG            float64         `json:"raw_vec_wig,omitempty"`
	RawVecNQC            float64         `json:"raw_vec_nqc,omitempty"`
	RawVecStd8           float64         `json:"raw_vec_std8,omitempty"`
	RawVecMargin         float64         `json:"raw_vec_margin,omitempty"`
	Stage2Top1Score      float64         `json:"s2_top1_score,omitempty"`
	Stage2Margin12       float64         `json:"s2_margin12,omitempty"`
	Stage2Entropy8       float64         `json:"s2_entropy8,omitempty"`
}

// GetTurnsQuery retrieves a contiguous [From, To] sequence window of verbatim turns.
type GetTurnsQuery struct {
	SessionID string
	From      *int
	To        *int
	MaxChars  int
}

// GetTurnsResult returns reassembled verbatim turns plus rendered output.
type GetTurnsResult struct {
	SessionID  string           `json:"session_id"`
	TotalTurns int              `json:"total_turns"`
	Turns      []common.TurnDTO `json:"turns"`
	Rendered   string           `json:"rendered"`
}

// ListSessionsQuery lists indexed sessions matching Filter with pagination.
type ListSessionsQuery struct {
	Filter entities.RecallFilter
	Limit  int
	Offset int
}

// ListSessionsResult returns session summaries and total match count.
type ListSessionsResult struct {
	Sessions []common.SessionSummaryDTO `json:"sessions"`
	Total    int                        `json:"total"`
}

// ScanSessionQuery searches a single session for an exact literal substring.
type ScanSessionQuery struct {
	SessionID    string
	Needle       string
	IgnoreCase   bool
	From         *int
	To           *int
	ContextChars int
}

// ScanSessionResult returns exact literal matches in reading order.
type ScanSessionResult struct {
	SessionID string                `json:"session_id"`
	Needle    string                `json:"needle"`
	Matches   []common.ScanMatchDTO `json:"matches"`
}
