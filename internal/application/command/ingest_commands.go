package command

import "github.com/keriae/traj-rec/internal/domain/entities"

// IngestSessionCommand ingests one parsed coding-agent session into the append-only trajectory store.
type IngestSessionCommand struct {
	SessionID string
	Harness   string
	Repo      string
	Workdir   string
	Turns     []entities.Turn
}

// IngestSessionResult reports the outcome of a session ingest command.
type IngestSessionResult struct {
	SessionID    string `json:"session_id"`
	TotalTurns   int    `json:"total_turns"`
	TotalChunks  int    `json:"total_chunks"`
	NewChunks    int    `json:"new_chunks"`
	SkippedCount int    `json:"skipped_count"`
}

// EmbedPendingCommand computes dense embeddings for unembedded chunks in strict tier order
// (L1 text/thinking -> L2 tool_use -> L3 tool_result) up to MaxTier (Tier-Selective Embedding).
type EmbedPendingCommand struct {
	MaxTier     entities.Tier
	BatchSize   int
	Concurrency int
}

// EmbedPendingResult summarizes a tier-selective embedding run.
type EmbedPendingResult struct {
	Model         string `json:"model"`
	MaxTier       string `json:"max_tier"`
	EmbeddedCount int    `json:"embedded_count"`
	ElapsedMS     int64  `json:"elapsed_ms"`
}
