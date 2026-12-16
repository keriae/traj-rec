package entities

import (
	"crypto/sha1"
	"encoding/hex"
	"fmt"
	"strings"
)

// ChunkID is a deterministic, idempotent 16-hex-char identifier derived from
// (session_id, turn_uuid, block_idx, split_idx). Re-ingesting the same turn
// always yields identical ChunkIDs, making incremental indexing safe and cheap.
type ChunkID string

// NewChunkID computes a deterministic ChunkID from provenance coordinates.
func NewChunkID(sessionID, turnUUID string, blockIdx, splitIdx int) (ChunkID, error) {
	if strings.TrimSpace(sessionID) == "" {
		return "", fmt.Errorf("%w: chunk session_id is required", ErrValidation)
	}
	if strings.TrimSpace(turnUUID) == "" {
		return "", fmt.Errorf("%w: chunk turn_uuid is required", ErrValidation)
	}
	if blockIdx < 0 || splitIdx < 0 {
		return "", fmt.Errorf("%w: block_idx (%d) and split_idx (%d) must be non-negative", ErrValidation, blockIdx, splitIdx)
	}
	sum := sha1.Sum([]byte(fmt.Sprintf("%s:%s:%d:%d", sessionID, turnUUID, blockIdx, splitIdx)))
	return ChunkID(hex.EncodeToString(sum[:])[:16]), nil
}

// String returns the canonical hex representation.
func (id ChunkID) String() string {
	return string(id)
}

// IsEmpty reports whether the ChunkID is unset.
func (id ChunkID) IsEmpty() bool {
	return strings.TrimSpace(string(id)) == ""
}
