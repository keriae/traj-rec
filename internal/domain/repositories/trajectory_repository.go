package repositories

import (
	"context"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/events"
)

// TrajectoryRepository is the primary persistence & search port owned by the domain layer.
// Write methods accept Validated aggregates, while read methods return plain domain entities
// so historical data always remains readable.
type TrajectoryRepository interface {
	// SaveSession persists a ValidatedSession and its ValidatedChunks idempotently (append-only).
	// Returns the number of newly inserted chunks.
	SaveSession(ctx context.Context, session *entities.ValidatedSession) (int, error)

	// ListUnembeddedChunks returns chunks awaiting dense embedding in strict tier order (L1 -> L2 -> L3)
	// up to maxTier and batch limit.
	ListUnembeddedChunks(ctx context.Context, maxTier entities.Tier, limit int) ([]entities.Chunk, error)

	// SaveEmbeddings writes dense float32 vectors for the given ChunkIDs in place.
	SaveEmbeddings(ctx context.Context, model string, vectors map[entities.ChunkID][]float32) error

	// SearchBM25 executes full-text Okapi BM25 lexical search over indexed chunks.
	SearchBM25(ctx context.Context, query string, filter entities.RecallFilter, limit int) ([]entities.ScoredChunk, error)

	// SearchVector executes dense cosine similarity search over embedded chunks.
	SearchVector(ctx context.Context, queryVec []float32, filter entities.RecallFilter, limit int) ([]entities.ScoredChunk, error)

	// GetSessionTurns loads turns for sessionID within optional [fromSeq, toSeq] bounds.
	// Returns ErrSessionNotFound if sessionID does not exist.
	GetSessionTurns(ctx context.Context, sessionID string, fromSeq, toSeq *int) ([]entities.Turn, int, error)

	// GetTurnsBySessions batch-loads all turns for the given session IDs (used to build Exchange Frames).
	GetTurnsBySessions(ctx context.Context, sessionIDs []string) (map[string][]entities.Turn, error)

	// ListSessions returns session summaries matching filter with pagination.
	ListSessions(ctx context.Context, filter entities.RecallFilter, limit, offset int) ([]entities.SessionSummary, int, error)

	// ScanLiteral searches all reassembled blocks of a session for an exact literal substring.
	ScanLiteral(ctx context.Context, sessionID, needle string, ignoreCase bool, fromSeq, toSeq *int, contextChars int) ([]entities.ScanMatch, error)

	// Stats returns corpus statistics (sessions, turns, chunks, embedded chunks, embedding model).
	Stats(ctx context.Context) (CorpusStats, error)

	// HasVectors reports cheaply (cached) whether any dense embeddings exist in the store.
	HasVectors(ctx context.Context) (bool, error)
}

// CorpusStats summarizes an indexed trajectory store.
type CorpusStats struct {
	SessionCount       int
	TurnCount          int
	ChunkCount         int
	EmbeddedChunkCount int
	EmbeddingModel     string
	EmbeddingDim       int
	TierCounts         map[entities.Tier]int
}

// Embedder is the Strategy port for dense vector encoding (e.g. Qwen3-Embedding-8B or Noop).
type Embedder interface {
	ModelID() string
	EmbedPassages(ctx context.Context, texts []string) ([][]float32, error)
	EmbedQuery(ctx context.Context, query string) ([]float32, error)
}

// QueryExpander is the Strategy port for generating complementary search queries.
type QueryExpander interface {
	Name() string
	Expand(ctx context.Context, question string) ([]string, error)
}

// Reranker is the Strategy port for reordering fused turn candidates into Top-K hits.
type Reranker interface {
	Name() string
	Rerank(ctx context.Context, question string, candidates []entities.Candidate, topK int) ([]entities.Candidate, error)
}

// ConfidenceReranker is an optional extension of Reranker that also reports whether
// the top-ranked candidate directly and unambiguously answers the question, enabling
// Confidence-Gated Adaptive Selective Escalation.
type ConfidenceReranker interface {
	Reranker
	RerankWithConfidence(ctx context.Context, question string, candidates []entities.Candidate, topK int) ([]entities.Candidate, bool, error)
}

// GradedConfidenceReranker extends ConfidenceReranker with a continuous calibrated
// confidence score in [0, 1] for hybrid QPP + verbalized confidence escalation.
type GradedConfidenceReranker interface {
	ConfidenceReranker
	RerankWithGradedConfidence(ctx context.Context, question string, candidates []entities.Candidate, topK int) ([]entities.Candidate, bool, float64, error)
}

// EventPublisher publishes immutable DomainEvents raised by aggregates and services.
type EventPublisher interface {
	Publish(ctx context.Context, evts ...events.DomainEvent) error
}
