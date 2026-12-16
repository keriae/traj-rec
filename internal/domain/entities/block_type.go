package entities

import (
	"fmt"
	"strings"
)

// BlockType classifies a content block within a turn.
type BlockType string

const (
	BlockTypeText       BlockType = "text"
	BlockTypeThinking   BlockType = "thinking"
	BlockTypeToolUse    BlockType = "tool_use"
	BlockTypeToolResult BlockType = "tool_result"
)

// AllBlockTypes lists the canonical block types in retrieval priority order.
var AllBlockTypes = []BlockType{
	BlockTypeText,
	BlockTypeThinking,
	BlockTypeToolUse,
	BlockTypeToolResult,
}

// ParseBlockType validates and constructs a BlockType value object.
func ParseBlockType(raw string) (BlockType, error) {
	bt := BlockType(strings.ToLower(strings.TrimSpace(raw)))
	switch bt {
	case BlockTypeText, BlockTypeThinking, BlockTypeToolUse, BlockTypeToolResult:
		return bt, nil
	default:
		return "", fmt.Errorf("%w: %q", ErrInvalidBlockType, raw)
	}
}

// IsValid reports whether b is one of the canonical block types.
func (b BlockType) IsValid() bool {
	switch b {
	case BlockTypeText, BlockTypeThinking, BlockTypeToolUse, BlockTypeToolResult:
		return true
	default:
		return false
	}
}

// Role identifies the speaker of a trajectory turn.
type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
	RoleSystem    Role = "system"
)

// ParseRole validates and constructs a Role value object.
func ParseRole(raw string) (Role, error) {
	r := Role(strings.ToLower(strings.TrimSpace(raw)))
	switch r {
	case RoleUser, RoleAssistant, RoleTool, RoleSystem:
		return r, nil
	default:
		return "", fmt.Errorf("%w: %q", ErrInvalidRole, raw)
	}
}

// IsValid reports whether r is a supported turn role.
func (r Role) IsValid() bool {
	switch r {
	case RoleUser, RoleAssistant, RoleTool, RoleSystem:
		return true
	default:
		return false
	}
}

// Tier defines the dense-embedding priority order:
// L1 (Text/Thinking) -> L2 (ToolUse) -> L3 (ToolResult).
// Tier-Selective Embedding embeds up to a configured max tier (e.g. L1+L2)
// while keeping all tiers (L1-L3) indexed for BM25 lexical recall.
type Tier int

const (
	TierText       Tier = 1
	TierToolUse    Tier = 2
	TierToolResult Tier = 3
)

// AllTiers lists all indexing tiers in priority order.
var AllTiers = []Tier{TierText, TierToolUse, TierToolResult}

// TierOfBlock maps a BlockType to its indexing tier.
// Unknown or thinking blocks fold into L1 so prose is never dropped.
func TierOfBlock(bt BlockType) Tier {
	switch bt {
	case BlockTypeToolUse:
		return TierToolUse
	case BlockTypeToolResult:
		return TierToolResult
	default:
		return TierText
	}
}

// ParseTier parses a tier label ("text", "tool_use", "tool_result", "L1", "L2", "L3").
func ParseTier(raw string) (Tier, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "text", "l1", "1":
		return TierText, nil
	case "tool_use", "l2", "2":
		return TierToolUse, nil
	case "tool_result", "l3", "3":
		return TierToolResult, nil
	default:
		return 0, fmt.Errorf("%w: %q", ErrInvalidTier, raw)
	}
}

// String returns the human-readable tier label.
func (t Tier) String() string {
	switch t {
	case TierText:
		return "text"
	case TierToolUse:
		return "tool_use"
	case TierToolResult:
		return "tool_result"
	default:
		return fmt.Sprintf("tier(%d)", int(t))
	}
}
