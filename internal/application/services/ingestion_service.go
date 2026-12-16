package services

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/keriae/traj-rec/internal/application/command"
	"github.com/keriae/traj-rec/internal/application/interfaces"
	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/events"
	"github.com/keriae/traj-rec/internal/domain/repositories"
	domainservices "github.com/keriae/traj-rec/internal/domain/services"
)

// IngestionServiceImpl orchestrates deterministic trajectory ingestion and
// Tier-Selective Embedding (L1 text/thinking -> L2 tool_use -> L3 tool_result).
type IngestionServiceImpl struct {
	repo      repositories.TrajectoryRepository
	embedder  repositories.Embedder
	chunker   *domainservices.Chunker
	publisher repositories.EventPublisher
}

// NewIngestionService constructs an IngestionService with injected domain ports.
func NewIngestionService(
	repo repositories.TrajectoryRepository,
	embedder repositories.Embedder,
	chunker *domainservices.Chunker,
	publisher repositories.EventPublisher,
) interfaces.IngestionService {
	if chunker == nil {
		chunker = domainservices.DefaultChunker()
	}
	return &IngestionServiceImpl{
		repo:      repo,
		embedder:  embedder,
		chunker:   chunker,
		publisher: publisher,
	}
}

// IngestSession builds the Session aggregate, deterministically chunks all blocks,
// validates all invariants, persists idempotently, and publishes domain events.
func (s *IngestionServiceImpl) IngestSession(
	ctx context.Context,
	cmd *command.IngestSessionCommand,
) (*command.IngestSessionResult, error) {
	if cmd == nil {
		return nil, fmt.Errorf("%w: ingest command is nil", entities.ErrValidation)
	}
	session := entities.NewSession(cmd.SessionID, cmd.Harness, cmd.Repo, cmd.Workdir, cmd.Turns)
	if err := session.Validate(); err != nil {
		return nil, err
	}
	chunks, err := s.chunker.ChunkSession(session)
	if err != nil {
		return nil, err
	}
	session.AttachChunks(chunks)

	validated, err := entities.NewValidatedSession(session)
	if err != nil {
		return nil, err
	}

	inserted, err := s.repo.SaveSession(ctx, validated)
	if err != nil {
		return nil, fmt.Errorf("saving session %s: %w", session.ID, err)
	}

	if s.publisher != nil {
		_ = s.publisher.Publish(ctx, session.PullEvents()...)
	}

	return &command.IngestSessionResult{
		SessionID:    session.ID,
		TotalTurns:   len(session.Turns),
		TotalChunks:  len(chunks),
		NewChunks:    inserted,
		SkippedCount: len(chunks) - inserted,
	}, nil
}

// EmbedPending computes dense vectors for unembedded chunks in strict tier order up to cmd.MaxTier.
func (s *IngestionServiceImpl) EmbedPending(
	ctx context.Context,
	cmd *command.EmbedPendingCommand,
) (*command.EmbedPendingResult, error) {
	if s.embedder == nil || s.embedder.ModelID() == "" || s.embedder.ModelID() == "noop" {
		return &command.EmbedPendingResult{Model: "noop", MaxTier: cmd.MaxTier.String()}, nil
	}
	maxTier := cmd.MaxTier
	if maxTier == 0 {
		maxTier = entities.TierText // Default Tier-Selective Embedding: L1 text/thinking
	}
	batchSize := cmd.BatchSize
	if batchSize <= 0 {
		batchSize = 64
	}
	workers := cmd.Concurrency
	if workers <= 0 {
		workers = 8
	}

	start := time.Now()
	totalEmbedded := 0
	dim := 0

	for {
		pending, err := s.repo.ListUnembeddedChunks(ctx, maxTier, batchSize*workers)
		if err != nil {
			return nil, fmt.Errorf("listing unembedded chunks: %w", err)
		}
		if len(pending) == 0 {
			break
		}

		// Split into sub-batches and embed concurrently.
		type batchJob struct {
			chunks []entities.Chunk
		}
		var jobs []batchJob
		for i := 0; i < len(pending); i += batchSize {
			end := i + batchSize
			if end > len(pending) {
				end = len(pending)
			}
			jobs = append(jobs, batchJob{chunks: pending[i:end]})
		}

		var (
			mu      sync.Mutex
			wg      sync.WaitGroup
			firstEr error
			vectors = make(map[entities.ChunkID][]float32, len(pending))
		)
		sem := make(chan struct{}, workers)

		for _, jb := range jobs {
			wg.Add(1)
			go func(job batchJob) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()

				texts := make([]string, len(job.chunks))
				for i, c := range job.chunks {
					texts[i] = c.Text
				}
				vecs, err := s.embedder.EmbedPassages(ctx, texts)
				if err != nil {
					mu.Lock()
					if firstEr == nil {
						firstEr = err
					}
					mu.Unlock()
					return
				}
				if len(vecs) != len(job.chunks) {
					mu.Lock()
					if firstEr == nil {
						firstEr = fmt.Errorf("embedder returned %d vectors for %d chunks", len(vecs), len(job.chunks))
					}
					mu.Unlock()
					return
				}
				mu.Lock()
				for i, c := range job.chunks {
					vectors[c.ID] = vecs[i]
					if dim == 0 && len(vecs[i]) > 0 {
						dim = len(vecs[i])
					}
				}
				mu.Unlock()
			}(jb)
		}
		wg.Wait()
		if firstEr != nil {
			return nil, fmt.Errorf("embedding batch: %w", firstEr)
		}

		if err := s.repo.SaveEmbeddings(ctx, s.embedder.ModelID(), vectors); err != nil {
			return nil, fmt.Errorf("saving embeddings: %w", err)
		}
		totalEmbedded += len(vectors)
	}

	if totalEmbedded > 0 && s.publisher != nil {
		_ = s.publisher.Publish(ctx, events.NewChunksEmbeddedEvent("corpus", s.embedder.ModelID(), maxTier.String(), totalEmbedded, dim))
	}

	return &command.EmbedPendingResult{
		Model:         s.embedder.ModelID(),
		MaxTier:       maxTier.String(),
		EmbeddedCount: totalEmbedded,
		ElapsedMS:     time.Since(start).Milliseconds(),
	}, nil
}
