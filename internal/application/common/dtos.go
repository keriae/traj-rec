package common

import "time"

// MessageRefDTO is the recall-eval compatible message coordinate.
type MessageRefDTO struct {
	SessionID string `json:"session_id"`
	Message   int    `json:"message"`
}

// ExchangeTurnDTO represents one prose turn in a hit's Exchange Frame.
type ExchangeTurnDTO struct {
	Seq                int    `json:"seq"`
	SourceMessageIndex int    `json:"source_message_index"`
	Role               string `json:"role"`
	Text               string `json:"text"`
}

// HitDTO is the application-level representation of a ranked recall hit.
type HitDTO struct {
	SessionID          string            `json:"session_id"`
	Seq                int               `json:"seq"`
	SourceMessageIndex int               `json:"source_message_index"`
	TurnUUID           string            `json:"turn_uuid"`
	Timestamp          time.Time         `json:"timestamp"`
	Role               string            `json:"role"`
	BlockType          string            `json:"block_type"`
	Harness            string            `json:"harness"`
	Workdir            string            `json:"workdir"`
	Passage            string            `json:"passage"`
	Score              float64           `json:"score"`
	Exchange           []ExchangeTurnDTO `json:"exchange,omitempty"`
	MessageRefs        []MessageRefDTO   `json:"message_refs"`
}

// TurnDTO represents one reassembled turn returned by GetTurns.
type TurnDTO struct {
	Seq                int       `json:"seq"`
	SourceMessageIndex int       `json:"source_message_index"`
	TurnUUID           string    `json:"turn_uuid"`
	Timestamp          time.Time `json:"timestamp"`
	Role               string    `json:"role"`
	Text               string    `json:"text"`
}

// SessionSummaryDTO is the read model for session listings.
type SessionSummaryDTO struct {
	SessionID   string    `json:"session_id"`
	Harness     string    `json:"harness"`
	Repo        string    `json:"repo"`
	Workdir     string    `json:"workdir"`
	StartedAt   time.Time `json:"started_at"`
	LastAt      time.Time `json:"last_at"`
	TurnCount   int       `json:"turn_count"`
	ChunkCount  int       `json:"chunk_count"`
	FirstPrompt string    `json:"first_prompt"`
}

// ScanMatchDTO represents one literal substring match inside a session.
type ScanMatchDTO struct {
	SessionID          string    `json:"session_id"`
	Seq                int       `json:"seq"`
	SourceMessageIndex int       `json:"source_message_index"`
	TurnUUID           string    `json:"turn_uuid"`
	Timestamp          time.Time `json:"timestamp"`
	BlockType          string    `json:"block_type"`
	Offset             int       `json:"offset"`
	Excerpt            string    `json:"excerpt"`
}

// CorpusStatsDTO summarizes storage and embedding coverage.
type CorpusStatsDTO struct {
	SessionCount       int            `json:"session_count"`
	TurnCount          int            `json:"turn_count"`
	ChunkCount         int            `json:"chunk_count"`
	EmbeddedChunkCount int            `json:"embedded_chunk_count"`
	EmbeddingModel     string         `json:"embedding_model"`
	EmbeddingDim       int            `json:"embedding_dim"`
	TierCounts         map[string]int `json:"tier_counts"`
}
