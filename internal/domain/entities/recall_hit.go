package entities

import (
	"fmt"
	"time"
)

// TurnKey uniquely identifies one turn within the trajectory corpus.
type TurnKey struct {
	SessionID string
	Seq       int
}

// ScoredChunk carries a retrieved Chunk along with its retrieval score.
type ScoredChunk struct {
	Chunk Chunk
	Score float64
}

// Candidate represents a deduplicated turn-level candidate entering the reranker,
// carrying both its matched verbatim passage and compact Exchange Frame context.
type Candidate struct {
	SessionID          string
	Seq                int
	SourceMessageIndex int
	TurnUUID           string
	Timestamp          time.Time
	Role               Role
	BlockType          BlockType
	Harness            string
	Repo               string
	Workdir            string
	Passage            string
	FullTurnText       string
	FusedScore         float64
	PromotedFromFrame  bool
	ContextTurns       []ExchangeTurn
	CausalContextTurns []ExchangeTurn
}

// ExchangeTurn represents one prose turn in the Exchange Frame surrounding a hit:
// opening user prompt (p), assistant final prose summary (s), or next user prompt (n).
type ExchangeTurn struct {
	Seq                int
	SourceMessageIndex int
	Role               Role
	Text               string
}

// RecallHit is one final ranked result returned to the caller or agent.
type RecallHit struct {
	SessionID          string
	Seq                int
	SourceMessageIndex int
	TurnUUID           string
	Timestamp          time.Time
	Role               Role
	BlockType          BlockType
	Harness            string
	Workdir            string
	Passage            string
	Score              float64
	Exchange           []ExchangeTurn
}

// MessageRef identifies a message coordinate in the recall-eval scoring format.
type MessageRef struct {
	SessionID string `json:"session_id"`
	Message   int    `json:"message"`
}

// AllMessageRefs returns the primary hit message followed by any attached Exchange Frame messages.
func (h RecallHit) AllMessageRefs() []MessageRef {
	refs := make([]MessageRef, 0, 1+len(h.Exchange))
	seen := map[int]struct{}{h.SourceMessageIndex: {}}
	refs = append(refs, MessageRef{SessionID: h.SessionID, Message: h.SourceMessageIndex})
	for _, ex := range h.Exchange {
		if _, ok := seen[ex.SourceMessageIndex]; ok {
			continue
		}
		seen[ex.SourceMessageIndex] = struct{}{}
		refs = append(refs, MessageRef{SessionID: h.SessionID, Message: ex.SourceMessageIndex})
	}
	return refs
}

// RecallFilter constrains retrieval by facets (block_type, role, harness, repo, date range).
type RecallFilter struct {
	BlockType *BlockType
	Role      *Role
	Harness   string
	Repo      string
	Since     *time.Time
	Until     *time.Time
	VectorDim             int  // Optional Matryoshka query-time truncation dim (0 = full stored dim)
	DisableStopwordFilter bool // Optional ablation toggle: disable FTS5 query-time stopword filtering
}

// RetrievalPolicy configures the multi-stage traj-rec retrieval pipeline.
type RetrievalPolicy struct {
	TopK             int     // Final hits returned (default 8)
	PoolPerLane      int     // Depth per hybrid retrieval lane (default 32)
	MaxCandidates    int     // Max fused candidates passed to reranker (default 40)
	MaxPerSession    int     // Optional per-session candidate quota in Top-M pool (0 = unlimited)
	CandidateOrder   string  // Candidate presentation order for reranker: "" | "rrf" | "reverse" | "shuffle:<seed>"
	VectorDim        int     // Optional query-time Matryoshka truncation dim (0 = use stored dim)
	EnableProseBoost bool    // Add dedicated --type text lanes to prevent tool_result crowding
	EnableFramePromo bool    // Promote Exchange Frame turns into candidate pool before reranking
	EnableFrameOut   bool    // Attach deduplicated Exchange Frame to final Top-K hits
	FrameDedupMode        string  // "pre" | "incremental" | "incremental-backfill"
	EnableVector          bool    // Include dense vector retrieval alongside BM25 when embeddings exist
	DisableStopwordFilter bool    // Optional ablation toggle: disable FTS5 query-time stopword filtering
	RRFK                  float64 // Reciprocal Rank Fusion smoothing constant (default 60.0)
	FrameFwdWeight        float64 // Forward Exchange-Frame promotion decay (default 0.65)
	FrameBwdWeight        float64 // Backward Exchange-Frame promotion decay (default 0.35)
}

// DefaultRetrievalPolicy returns the validated traj-rec defaults.
func DefaultRetrievalPolicy() RetrievalPolicy {
	return RetrievalPolicy{
		TopK:             8,
		PoolPerLane:      32,
		MaxCandidates:    40,
		VectorDim:        0,
		EnableProseBoost: true,
		EnableFramePromo: true,
		EnableFrameOut:   true,
		FrameDedupMode:   "pre", // Default matches funes v1.14.0's strict pre-populated taken contract
		EnableVector:     true,
		RRFK:             60.0,
		FrameFwdWeight:   0.65,
		FrameBwdWeight:   0.35,
	}
}

// Validate checks RetrievalPolicy invariants.
func (p RetrievalPolicy) Validate() error {
	if p.TopK <= 0 {
		return fmt.Errorf("%w: top_k must be > 0", ErrValidation)
	}
	if p.PoolPerLane < p.TopK {
		return fmt.Errorf("%w: pool_per_lane (%d) must be >= top_k (%d)", ErrValidation, p.PoolPerLane, p.TopK)
	}
	if p.MaxCandidates < p.TopK {
		return fmt.Errorf("%w: max_candidates (%d) must be >= top_k (%d)", ErrValidation, p.MaxCandidates, p.TopK)
	}
	if p.RRFK <= 0 {
		return fmt.Errorf("%w: rrf_k must be > 0", ErrValidation)
	}
	return nil
}

// ScanMatch records one exact literal match inside a session.
type ScanMatch struct {
	SessionID          string
	Seq                int
	SourceMessageIndex int
	TurnUUID           string
	Timestamp          time.Time
	BlockType          BlockType
	Offset             int
	Excerpt            string
}
