package events

import (
	"time"

	"github.com/google/uuid"
)

// DomainEvent is implemented by every immutable domain fact raised by aggregates
// or application workflows.
type DomainEvent interface {
	EventID() uuid.UUID
	EventName() string
	OccurredAt() time.Time
	AggregateID() string
}

// BaseEvent carries fields shared across all domain events.
type BaseEvent struct {
	ID          uuid.UUID
	Aggregate   string
	OccurredAtT time.Time
}

// NewBaseEvent creates a BaseEvent with a time-ordered UUIDv7 and UTC timestamp.
func NewBaseEvent(aggregateID string) BaseEvent {
	id, err := uuid.NewV7()
	if err != nil {
		id = uuid.New()
	}
	return BaseEvent{
		ID:          id,
		Aggregate:   aggregateID,
		OccurredAtT: time.Now().UTC(),
	}
}

func (e BaseEvent) EventID() uuid.UUID    { return e.ID }
func (e BaseEvent) AggregateID() string   { return e.Aggregate }
func (e BaseEvent) OccurredAt() time.Time { return e.OccurredAtT }

// SessionIngestedEvent is raised after a coding-agent session is validated and persisted.
type SessionIngestedEvent struct {
	BaseEvent
	Harness    string
	TurnCount  int
	ChunkCount int
}

func (e SessionIngestedEvent) EventName() string { return "trajectory.session_ingested" }

// NewSessionIngestedEvent constructs a SessionIngestedEvent.
func NewSessionIngestedEvent(sessionID, harness string, turns, chunks int) SessionIngestedEvent {
	return SessionIngestedEvent{
		BaseEvent:  NewBaseEvent(sessionID),
		Harness:    harness,
		TurnCount:  turns,
		ChunkCount: chunks,
	}
}

// ChunksEmbeddedEvent is raised after a batch of chunks receives dense embeddings.
type ChunksEmbeddedEvent struct {
	BaseEvent
	Model      string
	Tier       string
	ChunkCount int
	Dimension  int
}

func (e ChunksEmbeddedEvent) EventName() string { return "trajectory.chunks_embedded" }

// NewChunksEmbeddedEvent constructs a ChunksEmbeddedEvent.
func NewChunksEmbeddedEvent(scope, model, tier string, count, dim int) ChunksEmbeddedEvent {
	return ChunksEmbeddedEvent{
		BaseEvent:  NewBaseEvent(scope),
		Model:      model,
		Tier:       tier,
		ChunkCount: count,
		Dimension:  dim,
	}
}

// RecallExecutedEvent records observability metrics for a completed recall query.
type RecallExecutedEvent struct {
	BaseEvent
	Query          string
	CandidateCount int
	HitCount       int
	ReplyChars     int
	LatencyMS      int64
}

func (e RecallExecutedEvent) EventName() string { return "trajectory.recall_executed" }

// NewRecallExecutedEvent constructs a RecallExecutedEvent.
func NewRecallExecutedEvent(query string, candidates, hits, replyChars int, latencyMS int64) RecallExecutedEvent {
	return RecallExecutedEvent{
		BaseEvent:      NewBaseEvent("recall"),
		Query:          query,
		CandidateCount: candidates,
		HitCount:       hits,
		ReplyChars:     replyChars,
		LatencyMS:      latencyMS,
	}
}
