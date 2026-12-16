package entities

import (
	"fmt"
	"strings"
	"time"
)

// Chunk is the immutable, verbatim storage and retrieval unit derived from a Turn block.
// Chunks are append-only: text is never rewritten or distilled by an LLM at ingest time.
type Chunk struct {
	ID                 ChunkID
	SessionID          string
	TurnUUID           string
	ParentUUID         string
	Seq                int
	SourceMessageIndex int
	BlockIdx           int
	SplitIdx           int
	Timestamp          time.Time
	Role               Role
	BlockType          BlockType
	Tier               Tier
	ToolName           string
	ToolUseID          string
	Harness            string
	Repo               string
	Workdir            string
	Model              string
	IsError            bool
	Text               string
	Vector             []float32 // nil while awaiting tier-selective or async embedding
}

// Validate enforces domain invariants on Chunk.
func (c *Chunk) Validate() error {
	if c.ID.IsEmpty() {
		return fmt.Errorf("%w: chunk id is required", ErrValidation)
	}
	if strings.TrimSpace(c.SessionID) == "" {
		return fmt.Errorf("%w: chunk session_id is required", ErrValidation)
	}
	if strings.TrimSpace(c.TurnUUID) == "" {
		return fmt.Errorf("%w: chunk turn_uuid is required", ErrValidation)
	}
	if c.Seq < 0 || c.BlockIdx < 0 || c.SplitIdx < 0 {
		return fmt.Errorf("%w: chunk coordinates must be non-negative", ErrValidation)
	}
	if !c.Role.IsValid() {
		return fmt.Errorf("%w: invalid chunk role %q", ErrValidation, c.Role)
	}
	if !c.BlockType.IsValid() {
		return fmt.Errorf("%w: invalid chunk block_type %q", ErrValidation, c.BlockType)
	}
	if strings.TrimSpace(c.Text) == "" {
		return fmt.Errorf("%w: chunk text must not be empty", ErrValidation)
	}
	return nil
}

// ValidatedChunk proves at compile time that a Chunk has passed domain validation
// before crossing into the infrastructure repository layer.
type ValidatedChunk struct {
	Chunk
	isValidated bool
}

// NewValidatedChunk validates chunk and wraps it in a ValidatedChunk.
func NewValidatedChunk(chunk *Chunk) (*ValidatedChunk, error) {
	if chunk == nil {
		return nil, fmt.Errorf("%w: chunk is nil", ErrValidation)
	}
	if err := chunk.Validate(); err != nil {
		return nil, err
	}
	return &ValidatedChunk{
		Chunk:       *chunk,
		isValidated: true,
	}, nil
}

// IsValid reports whether the chunk passed domain validation.
func (vc *ValidatedChunk) IsValid() bool {
	return vc != nil && vc.isValidated
}
