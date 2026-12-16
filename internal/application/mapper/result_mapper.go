package mapper

import (
	"fmt"
	"strings"
	"time"

	"github.com/keriae/traj-rec/internal/application/common"
	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/repositories"
)

// ToHitDTO maps a domain RecallHit into an application HitDTO.
func ToHitDTO(h entities.RecallHit) common.HitDTO {
	ex := make([]common.ExchangeTurnDTO, len(h.Exchange))
	for i, e := range h.Exchange {
		ex[i] = common.ExchangeTurnDTO{
			Seq:                e.Seq,
			SourceMessageIndex: e.SourceMessageIndex,
			Role:               string(e.Role),
			Text:               e.Text,
		}
	}
	refs := h.AllMessageRefs()
	refDTOs := make([]common.MessageRefDTO, len(refs))
	for i, r := range refs {
		refDTOs[i] = common.MessageRefDTO{
			SessionID: r.SessionID,
			Message:   r.Message,
		}
	}
	return common.HitDTO{
		SessionID:          h.SessionID,
		Seq:                h.Seq,
		SourceMessageIndex: h.SourceMessageIndex,
		TurnUUID:           h.TurnUUID,
		Timestamp:          h.Timestamp,
		Role:               string(h.Role),
		BlockType:          string(h.BlockType),
		Harness:            h.Harness,
		Workdir:            h.Workdir,
		Passage:            h.Passage,
		Score:              h.Score,
		Exchange:           ex,
		MessageRefs:        refDTOs,
	}
}

// ToTurnDTO maps a domain Turn into an application TurnDTO.
func ToTurnDTO(t entities.Turn) common.TurnDTO {
	return common.TurnDTO{
		Seq:                t.Seq,
		SourceMessageIndex: t.SourceMessageIndex,
		TurnUUID:           t.TurnUUID,
		Timestamp:          t.Timestamp,
		Role:               string(t.Role),
		Text:               t.FullRenderedText(),
	}
}

// ToSessionSummaryDTO maps a domain SessionSummary into an application DTO.
func ToSessionSummaryDTO(s entities.SessionSummary) common.SessionSummaryDTO {
	return common.SessionSummaryDTO{
		SessionID:   s.SessionID,
		Harness:     s.Harness,
		Repo:        s.Repo,
		Workdir:     s.Workdir,
		StartedAt:   s.StartedAt,
		LastAt:      s.LastAt,
		TurnCount:   s.TurnCount,
		ChunkCount:  s.ChunkCount,
		FirstPrompt: s.FirstPrompt,
	}
}

// ToScanMatchDTO maps a domain ScanMatch into an application DTO.
func ToScanMatchDTO(m entities.ScanMatch) common.ScanMatchDTO {
	return common.ScanMatchDTO{
		SessionID:          m.SessionID,
		Seq:                m.Seq,
		SourceMessageIndex: m.SourceMessageIndex,
		TurnUUID:           m.TurnUUID,
		Timestamp:          m.Timestamp,
		BlockType:          string(m.BlockType),
		Offset:             m.Offset,
		Excerpt:            m.Excerpt,
	}
}

// ToCorpusStatsDTO maps repository CorpusStats into an application DTO.
func ToCorpusStatsDTO(s repositories.CorpusStats) common.CorpusStatsDTO {
	tiers := make(map[string]int, len(s.TierCounts))
	for t, c := range s.TierCounts {
		tiers[t.String()] = c
	}
	return common.CorpusStatsDTO{
		SessionCount:       s.SessionCount,
		TurnCount:          s.TurnCount,
		ChunkCount:         s.ChunkCount,
		EmbeddedChunkCount: s.EmbeddedChunkCount,
		EmbeddingModel:     s.EmbeddingModel,
		EmbeddingDim:       s.EmbeddingDim,
		TierCounts:         tiers,
	}
}

// RenderRecallAgentFormat renders RecallHit DTOs in the stable agent-friendly layout
// (compatible with funes's `→ get` drill-down and `↳ [role text seqN]` Exchange Frame).
func RenderRecallAgentFormat(hits []common.HitDTO, oneline bool) string {
	if len(hits) == 0 {
		return "no results\n"
	}
	var b strings.Builder
	for _, h := range hits {
		ts := h.Timestamp.UTC().Format(time.RFC3339)
		shortID := h.SessionID
		if len(shortID) > 8 {
			shortID = shortID[:8]
		}
		from := h.Seq - 3
		if from < 0 {
			from = 0
		}
		to := h.Seq + 3
		if oneline {
			snippet := strings.ReplaceAll(strings.TrimSpace(h.Passage), "\n", " ")
			runes := []rune(snippet)
			if len(runes) > 120 {
				snippet = string(runes[:120]) + "…"
			}
			fmt.Fprintf(&b, "[%s] %s %s/%s %s  score=%.3f  → get %s --from %d --to %d · %s\n",
				ts, h.Harness, h.Workdir, shortID, h.BlockType, h.Score, h.SessionID, from, to, snippet)
			continue
		}
		fmt.Fprintf(&b, "[%s] %s %s/%s %s  score=%.3f\n",
			ts, h.Harness, h.Workdir, shortID, h.BlockType, h.Score)
		fmt.Fprintf(&b, "  → get %s --from %d --to %d\n", h.SessionID, from, to)
		b.WriteString(strings.TrimSpace(h.Passage))
		b.WriteByte('\n')
		for _, ex := range h.Exchange {
			fmt.Fprintf(&b, "  ↳ [%s text seq%d]\n", ex.Role, ex.Seq)
			b.WriteString(strings.TrimSpace(ex.Text))
			b.WriteByte('\n')
		}
		b.WriteString("---\n")
	}
	return b.String()
}

// RenderTurnsAgentFormat renders a slice of TurnDTOs within a character budget.
func RenderTurnsAgentFormat(sessionID string, turns []common.TurnDTO, totalTurns, maxChars int) string {
	if len(turns) == 0 {
		return fmt.Sprintf("no turns in that range of session %s\n", sessionID)
	}
	if maxChars <= 0 {
		maxChars = 40000
	}
	var b strings.Builder
	firstSeq := turns[0].Seq
	lastRendered := firstSeq
	remaining := 0
	for i, t := range turns {
		entry := fmt.Sprintf("[%s] %s seq%d (%s)\n%s\n---\n",
			t.Timestamp.UTC().Format(time.RFC3339), t.Role, t.Seq, t.TurnUUID, strings.TrimSpace(t.Text))
		if i > 0 && b.Len()+len(entry) > maxChars {
			remaining = len(turns) - i
			break
		}
		b.WriteString(entry)
		lastRendered = t.Seq
	}
	fmt.Fprintf(&b, "turns %d-%d of %d\n", firstSeq, lastRendered, totalTurns)
	if remaining > 0 {
		fmt.Fprintf(&b, "%d more turn(s) in range not shown — read them with --from %d\n", remaining, lastRendered+1)
	}
	return b.String()
}
