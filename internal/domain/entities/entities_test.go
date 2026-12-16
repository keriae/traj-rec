package entities_test

import (
	"errors"
	"testing"
	"time"

	"github.com/keriae/traj-rec/internal/domain/entities"
)

func TestBlockTypeAndTierMapping(t *testing.T) {
	bt, err := entities.ParseBlockType("tool_use")
	if err != nil || bt != entities.BlockTypeToolUse {
		t.Fatalf("ParseBlockType(tool_use) = %q, %v", bt, err)
	}
	if _, err := entities.ParseBlockType("invalid"); !errors.Is(err, entities.ErrInvalidBlockType) {
		t.Fatalf("expected ErrInvalidBlockType, got %v", err)
	}
	if entities.TierOfBlock(entities.BlockTypeText) != entities.TierText ||
		entities.TierOfBlock(entities.BlockTypeThinking) != entities.TierText ||
		entities.TierOfBlock(entities.BlockTypeToolUse) != entities.TierToolUse ||
		entities.TierOfBlock(entities.BlockTypeToolResult) != entities.TierToolResult {
		t.Fatalf("unexpected tier mapping")
	}
}

func TestChunkIDDeterministic(t *testing.T) {
	id1, err := entities.NewChunkID("sess-1", "turn-1", 0, 2)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	id2, _ := entities.NewChunkID("sess-1", "turn-1", 0, 2)
	id3, _ := entities.NewChunkID("sess-1", "turn-1", 0, 3)
	if id1 != id2 {
		t.Fatalf("expected deterministic ChunkID: %s vs %s", id1, id2)
	}
	if id1 == id3 {
		t.Fatalf("expected distinct ChunkIDs for different split indices")
	}
	if len(id1) != 16 {
		t.Fatalf("expected 16-char hex id, got %d", len(id1))
	}
}

func TestScaffoldingDetectionAndValidatedSession(t *testing.T) {
	if !entities.IsScaffolding("<system-reminder>hello</system-reminder>") {
		t.Fatalf("expected system-reminder to be detected as scaffolding")
	}
	if entities.IsScaffolding("Use automatic port allocation") {
		t.Fatalf("did not expect normal human prose to be scaffolding")
	}

	turns := []entities.Turn{
		{
			SessionID:          "s1",
			TurnUUID:           "s1-0",
			Seq:                0,
			SourceMessageIndex: 0,
			Timestamp:          time.Now().UTC(),
			Role:               entities.RoleUser,
			Harness:            "claude",
			Blocks:             []entities.Block{{BlockType: entities.BlockTypeText, Text: "How should we handle missing ports?"}},
		},
	}
	sess := entities.NewSession("s1", "claude", "org/repo", "-work", turns)
	vs, err := entities.NewValidatedSession(sess)
	if err != nil || !vs.IsValid() {
		t.Fatalf("expected valid session, got err=%v", err)
	}
	sess.AttachChunks(nil)
	evts := sess.PullEvents()
	if len(evts) != 1 || evts[0].EventName() != "trajectory.session_ingested" {
		t.Fatalf("expected 1 session_ingested event, got %d", len(evts))
	}
	if len(sess.PullEvents()) != 0 {
		t.Fatalf("PullEvents should clear pending events")
	}

	// Empty session must fail domain validation.
	empty := entities.NewSession("s2", "claude", "", "", nil)
	if _, err := entities.NewValidatedSession(empty); !errors.Is(err, entities.ErrValidation) {
		t.Fatalf("expected ErrValidation for empty session, got %v", err)
	}
}
