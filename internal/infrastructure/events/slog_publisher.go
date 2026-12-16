package events

import (
	"context"
	"log/slog"

	domainevents "github.com/keriae/traj-rec/internal/domain/events"
	"github.com/keriae/traj-rec/internal/domain/repositories"
)

// SlogPublisher logs immutable domain events via Go's structured slog logger.
type SlogPublisher struct {
	logger *slog.Logger
}

// NewSlogPublisher creates a structured EventPublisher.
func NewSlogPublisher(logger *slog.Logger) repositories.EventPublisher {
	if logger == nil {
		logger = slog.Default()
	}
	return &SlogPublisher{logger: logger}
}

// Publish emits each domain event at Debug level for observability.
func (p *SlogPublisher) Publish(ctx context.Context, evts ...domainevents.DomainEvent) error {
	for _, e := range evts {
		p.logger.DebugContext(ctx, "domain_event",
			slog.String("event", e.EventName()),
			slog.String("event_id", e.EventID().String()),
			slog.String("aggregate_id", e.AggregateID()),
			slog.Time("occurred_at", e.OccurredAt()),
		)
	}
	return nil
}
