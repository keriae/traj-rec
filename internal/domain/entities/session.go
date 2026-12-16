package entities

import (
	"fmt"
	"strings"
	"time"

	"github.com/keriae/traj-rec/internal/domain/events"
)

// Session is the Aggregate Root representing a single coding-agent trajectory.
// All invariants on turn ordering, provenance, and derived chunks are enforced here.
type Session struct {
	ID          string
	Harness     string
	Repo        string
	Workdir     string
	StartedAt   time.Time
	LastAt      time.Time
	FirstPrompt string
	Turns       []Turn
	Chunks      []ValidatedChunk

	domainEvents []events.DomainEvent
}

// NewSession constructs a Session aggregate root with domain-enforced defaults.
func NewSession(id, harness, repo, workdir string, turns []Turn) *Session {
	if strings.TrimSpace(harness) == "" {
		harness = "unknown"
	}
	var startedAt, lastAt time.Time
	firstPrompt := ""
	for i := range turns {
		ts := turns[i].Timestamp
		if !ts.IsZero() {
			if startedAt.IsZero() || ts.Before(startedAt) {
				startedAt = ts
			}
			if lastAt.IsZero() || ts.After(lastAt) {
				lastAt = ts
			}
		}
		if firstPrompt == "" && turns[i].IsHumanPrompt() {
			p := strings.TrimSpace(turns[i].ProseText())
			runes := []rune(p)
			if len(runes) > 160 {
				p = string(runes[:160]) + "…"
			}
			firstPrompt = strings.ReplaceAll(p, "\n", " ")
		}
	}
	if startedAt.IsZero() {
		startedAt = time.Unix(0, 0).UTC()
		lastAt = startedAt
	}
	return &Session{
		ID:          strings.TrimSpace(id),
		Harness:     harness,
		Repo:        strings.TrimSpace(repo),
		Workdir:     strings.TrimSpace(workdir),
		StartedAt:   startedAt,
		LastAt:      lastAt,
		FirstPrompt: firstPrompt,
		Turns:       turns,
	}
}

// AttachChunks binds validated derived chunks to the aggregate and records a domain event.
func (s *Session) AttachChunks(chunks []ValidatedChunk) {
	s.Chunks = chunks
	s.domainEvents = append(s.domainEvents, events.NewSessionIngestedEvent(s.ID, s.Harness, len(s.Turns), len(chunks)))
}

// PullEvents returns and clears pending domain events raised by this aggregate.
func (s *Session) PullEvents() []events.DomainEvent {
	out := make([]events.DomainEvent, len(s.domainEvents))
	copy(out, s.domainEvents)
	s.domainEvents = nil
	return out
}

// Validate enforces aggregate invariants before persistence.
func (s *Session) Validate() error {
	if strings.TrimSpace(s.ID) == "" {
		return fmt.Errorf("%w: session id is required", ErrValidation)
	}
	if len(s.Turns) == 0 {
		return fmt.Errorf("%w: session %s must contain at least one turn", ErrValidation, s.ID)
	}
	for i := range s.Turns {
		if err := s.Turns[i].Validate(); err != nil {
			return fmt.Errorf("session %s turn[%d]: %w", s.ID, i, err)
		}
		if s.Turns[i].SessionID != s.ID {
			return fmt.Errorf("%w: turn[%d] belongs to session %q, expected %q", ErrValidation, i, s.Turns[i].SessionID, s.ID)
		}
	}
	return nil
}

// ValidatedSession proves at compile time that the Session aggregate passed validation
// before being handed to TrajectoryRepository.SaveSession.
type ValidatedSession struct {
	Session
	isValidated bool
}

// NewValidatedSession validates s and wraps it in a ValidatedSession.
func NewValidatedSession(s *Session) (*ValidatedSession, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: session is nil", ErrValidation)
	}
	if err := s.Validate(); err != nil {
		return nil, err
	}
	return &ValidatedSession{
		Session:     *s,
		isValidated: true,
	}, nil
}

// IsValid reports whether the session passed domain validation.
func (vs *ValidatedSession) IsValid() bool {
	return vs != nil && vs.isValidated
}

// SessionSummary is a lightweight read model for session listings.
type SessionSummary struct {
	SessionID   string
	Harness     string
	Repo        string
	Workdir     string
	StartedAt   time.Time
	LastAt      time.Time
	TurnCount   int
	ChunkCount  int
	FirstPrompt string
}
