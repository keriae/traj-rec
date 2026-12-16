package services

import (
	"fmt"
	"strings"
	"unicode"

	"github.com/keriae/traj-rec/internal/domain/entities"
)

const (
	// DefaultMaxChars matches funes's chunk size in Unicode code points (runes).
	DefaultMaxChars = 1200
	// DefaultOverlap matches funes's overlapping window for lossless reassembly.
	DefaultOverlap = 150

	base64Marker = ";base64,"
)

// Chunker is a pure, deterministic domain service that converts Session Turns into
// immutable ValidatedChunks with base64 elision, tool labeling, and Unicode splitting.
type Chunker struct {
	maxChars int
	overlap  int
}

// NewChunker creates a Chunker with the given rune budget and overlap.
func NewChunker(maxChars, overlap int) (*Chunker, error) {
	if maxChars <= 0 {
		return nil, fmt.Errorf("%w: maxChars must be > 0", entities.ErrValidation)
	}
	if overlap < 0 || overlap >= maxChars {
		return nil, fmt.Errorf("%w: overlap (%d) must be in [0, %d)", entities.ErrValidation, overlap, maxChars)
	}
	return &Chunker{maxChars: maxChars, overlap: overlap}, nil
}

// DefaultChunker returns the standard 1200/150 Chunker matching funes.
func DefaultChunker() *Chunker {
	return &Chunker{maxChars: DefaultMaxChars, overlap: DefaultOverlap}
}

// ChunkSession deterministically produces ValidatedChunks for every block of every turn.
func (c *Chunker) ChunkSession(session *entities.Session) ([]entities.ValidatedChunk, error) {
	if session == nil {
		return nil, fmt.Errorf("%w: session is nil", entities.ErrValidation)
	}
	var out []entities.ValidatedChunk
	for _, turn := range session.Turns {
		for blockIdx, block := range turn.Blocks {
			cleaned := ElideDataURIs(block.Text)
			rendered := RenderBlock(block.BlockType, cleaned, block.ToolName)
			splits := c.Split(rendered)
			tier := entities.TierOfBlock(block.BlockType)
			for splitIdx, piece := range splits {
				cid, err := entities.NewChunkID(turn.SessionID, turn.TurnUUID, blockIdx, splitIdx)
				if err != nil {
					return nil, err
				}
				chunk := &entities.Chunk{
					ID:                 cid,
					SessionID:          turn.SessionID,
					TurnUUID:           turn.TurnUUID,
					ParentUUID:         turn.ParentUUID,
					Seq:                turn.Seq,
					SourceMessageIndex: turn.SourceMessageIndex,
					BlockIdx:           blockIdx,
					SplitIdx:           splitIdx,
					Timestamp:          turn.Timestamp,
					Role:               turn.Role,
					BlockType:          block.BlockType,
					Tier:               tier,
					ToolName:           block.ToolName,
					ToolUseID:          block.ToolUseID,
					Harness:            turn.Harness,
					Repo:               turn.Repo,
					Workdir:            turn.Workdir,
					Model:              turn.Model,
					IsError:            block.IsError,
					Text:               piece,
				}
				vc, err := entities.NewValidatedChunk(chunk)
				if err != nil {
					return nil, err
				}
				out = append(out, *vc)
			}
		}
	}
	return out, nil
}

// RenderBlock prefixes tool_use and tool_result blocks so lexical & semantic retrieval
// can match tool names alongside arguments/outputs.
func RenderBlock(bt entities.BlockType, text, toolName string) string {
	switch bt {
	case entities.BlockTypeToolUse:
		name := toolName
		if name == "" {
			name = "None"
		}
		return strings.TrimSpace(fmt.Sprintf("[tool_use %s] %s", name, text))
	case entities.BlockTypeToolResult:
		if toolName != "" {
			return strings.TrimSpace(fmt.Sprintf("[tool_result %s] %s", toolName, text))
		}
		return strings.TrimSpace(fmt.Sprintf("[tool_result] %s", text))
	default:
		return text
	}
}

// ElideDataURIs replaces inline base64 data: URI payloads with [elided] so pasted
// screenshots do not swamp chunks or trigger false-positive secret scans.
func ElideDataURIs(text string) string {
	if !strings.Contains(text, base64Marker) {
		return text
	}
	var b strings.Builder
	rest := text
	for {
		at := strings.Index(rest, base64Marker)
		if at < 0 {
			b.WriteString(rest)
			break
		}
		head := rest[:at+len(base64Marker)]
		tail := rest[at+len(base64Marker):]
		b.WriteString(head)

		payloadLen := 0
		for payloadLen < len(tail) && isBase64Byte(tail[payloadLen]) {
			payloadLen++
		}
		if payloadLen > 0 && isDataURIHead(head) {
			b.WriteString("[elided]")
			rest = tail[payloadLen:]
		} else {
			rest = tail
		}
	}
	return b.String()
}

func isBase64Byte(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '='
}

func isDataURIHead(head string) bool {
	media := head[:len(head)-len(base64Marker)]
	i := strings.LastIndex(media, "data:")
	if i < 0 {
		return false
	}
	if i > 0 {
		prev := rune(media[i-1])
		if unicode.IsLetter(prev) || unicode.IsDigit(prev) || prev == '+' || prev == '-' || prev == '.' {
			return false
		}
	}
	for _, r := range media[i+len("data:"):] {
		if unicode.IsSpace(r) || r == ',' || r == '"' || r == '\'' {
			return false
		}
	}
	return true
}

// Split divides text into overlapping rune chunks, preferring natural newline/space boundaries.
func (c *Chunker) Split(text string) []string {
	runes := []rune(strings.TrimSpace(text))
	n := len(runes)
	if n == 0 {
		return nil
	}
	if n <= c.maxChars {
		return []string{string(runes)}
	}

	half := c.maxChars / 2
	var pieces []string
	start := 0
	for start < n {
		end := start + c.maxChars
		if end > n {
			end = n
		}
		if end < n {
			// Prefer breaking on newline, then space, in the second half of the window.
			cut := rfindRune(runes, '\n', start+half, end)
			if cut < 0 {
				cut = rfindRune(runes, ' ', start+half, end)
			}
			if cut > start {
				end = cut
			}
		}
		piece := strings.TrimSpace(string(runes[start:end]))
		if piece != "" {
			pieces = append(pieces, piece)
		}
		if end >= n {
			break
		}
		next := end - c.overlap
		if next <= start {
			next = end
		}
		start = next
	}
	return pieces
}

func rfindRune(runes []rune, target rune, start, end int) int {
	for i := end - 1; i >= start; i-- {
		if runes[i] == target {
			return i
		}
	}
	return -1
}

// Stitch losslessly reassembles overlapping chunk pieces back into the original block text.
func Stitch(pieces []string, maxOverlap int) string {
	if len(pieces) == 0 {
		return ""
	}
	out := pieces[0]
	for _, next := range pieces[1:] {
		outRunes := []rune(out)
		nextRunes := []rune(next)
		limit := maxOverlap + 16
		if limit > len(outRunes) {
			limit = len(outRunes)
		}
		if limit > len(nextRunes) {
			limit = len(nextRunes)
		}
		matched := 0
		for k := limit; k >= 8; k-- {
			if string(outRunes[len(outRunes)-k:]) == string(nextRunes[:k]) {
				matched = k
				break
			}
		}
		if matched > 0 {
			out += string(nextRunes[matched:])
		} else {
			out += "\n" + next
		}
	}
	return out
}
