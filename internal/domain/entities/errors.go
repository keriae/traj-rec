package entities

import "errors"

// Sentinel domain errors translated by the interface layer (CLI exit codes,
// MCP JSON-RPC error codes, or HTTP 400/404/500 responses).
var (
	// ErrValidation wraps all domain invariant violations.
	ErrValidation = errors.New("validation failed")

	// ErrSessionNotFound indicates the requested session does not exist in storage.
	ErrSessionNotFound = errors.New("session not found")

	// ErrInvalidBlockType indicates an unrecognized content block type.
	ErrInvalidBlockType = errors.New("invalid block type")

	// ErrInvalidRole indicates an unrecognized message role.
	ErrInvalidRole = errors.New("invalid role")

	// ErrInvalidTier indicates an unrecognized indexing tier.
	ErrInvalidTier = errors.New("invalid indexing tier")

	// ErrInvalidTurnRange indicates an invalid [from, to] sequence range.
	ErrInvalidTurnRange = errors.New("invalid turn range")

	// ErrEmptyQuery indicates an empty search query or literal needle.
	ErrEmptyQuery = errors.New("query must not be empty")
)
