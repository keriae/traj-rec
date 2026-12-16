package interfaces

import (
	"context"

	"github.com/keriae/traj-rec/internal/application/command"
	"github.com/keriae/traj-rec/internal/application/common"
	"github.com/keriae/traj-rec/internal/application/query"
)

// IngestionService defines CQRS write use-cases for trajectory ingestion and embedding.
type IngestionService interface {
	IngestSession(ctx context.Context, cmd *command.IngestSessionCommand) (*command.IngestSessionResult, error)
	EmbedPending(ctx context.Context, cmd *command.EmbedPendingCommand) (*command.EmbedPendingResult, error)
}

// RecallService defines CQRS read use-cases for trajectory retrieval and inspection.
type RecallService interface {
	Recall(ctx context.Context, q *query.RecallQuery) (*query.RecallQueryResult, error)
	GetTurns(ctx context.Context, q *query.GetTurnsQuery) (*query.GetTurnsResult, error)
	ListSessions(ctx context.Context, q *query.ListSessionsQuery) (*query.ListSessionsResult, error)
	ScanSession(ctx context.Context, q *query.ScanSessionQuery) (*query.ScanSessionResult, error)
	Status(ctx context.Context) (*common.CorpusStatsDTO, error)
}
