package services_test

import (
	"strings"
	"testing"
	"time"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/services"
)

func TestChunkerElideSplitAndStitch(t *testing.T) {
	raw := "Screenshot: data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA== end"
	got := services.ElideDataURIs(raw)
	if got != "Screenshot: data:image/png;base64,[elided] end" {
		t.Fatalf("unexpected elision: %q", got)
	}
	// Non-data URI prose containing ;base64, must remain intact.
	prose := "metadata:foo;base64,ABC"
	if services.ElideDataURIs(prose) != prose {
		t.Fatalf("should not elide non-data URI prose")
	}

	chunker, err := services.NewChunker(100, 20)
	if err != nil {
		t.Fatalf("NewChunker: %v", err)
	}
	longText := strings.Repeat("alpha beta gamma delta epsilon ", 10)
	pieces := chunker.Split(longText)
	if len(pieces) < 3 {
		t.Fatalf("expected >=3 splits, got %d", len(pieces))
	}
	stitched := services.Stitch(pieces, 20)
	if !strings.Contains(stitched, "alpha beta") || len(stitched) < len(strings.TrimSpace(longText))-5 {
		t.Fatalf("stitched text lost content: len=%d vs orig=%d", len(stitched), len(longText))
	}
}

func TestExchangeFrameAndPromotion(t *testing.T) {
	now := time.Now().UTC()
	turns := []entities.Turn{
		{SessionID: "s1", TurnUUID: "t0", Seq: 0, SourceMessageIndex: 0, Timestamp: now, Role: entities.RoleUser,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Please import ny format with tunnel selection"}}},
		{SessionID: "s1", TurnUUID: "t1", Seq: 1, SourceMessageIndex: 1, Timestamp: now, Role: entities.RoleAssistant,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeToolUse, ToolName: "grep", Text: "forward.tsx"}}},
		{SessionID: "s1", TurnUUID: "t2", Seq: 2, SourceMessageIndex: 9, Timestamp: now, Role: entities.RoleAssistant,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "How should missing listen_port be handled? Option A: auto-assign."}}},
		{SessionID: "s1", TurnUUID: "t3", Seq: 3, SourceMessageIndex: 10, Timestamp: now, Role: entities.RoleUser,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Auto-assign port (recommended)"}}},
		{SessionID: "s1", TurnUUID: "t4", Seq: 4, SourceMessageIndex: 20, Timestamp: now, Role: entities.RoleAssistant,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Implemented auto-assign when listen_port is null."}}},
	}

	idx := services.BuildSessionTurnIndex("s1", turns)
	resolver := services.NewExchangeFrameResolver()

	// Hit on seq=1 (tool_use) should resolve exchange frame [0 (prompt), 2 (assistant summary), 3 (next user decision)].
	frameSeqs := resolver.ResolveSeqs(idx, 1)
	if len(frameSeqs) != 3 || frameSeqs[0] != 0 || frameSeqs[1] != 2 || frameSeqs[2] != 3 {
		t.Fatalf("unexpected frame seqs for hit=1: %v", frameSeqs)
	}

	// FusionEngine with Frame Candidate Promotion must promote seq 2 & seq 3 into candidate pool!
	fusion := services.NewFusionEngine(60.0, resolver)
	cid, _ := entities.NewChunkID("s1", "t1", 0, 0)
	lanes := []services.RankedLane{{
		Weight: 1.5,
		Chunks: []entities.ScoredChunk{{
			Chunk: entities.Chunk{
				ID: cid, SessionID: "s1", TurnUUID: "t1", Seq: 1, SourceMessageIndex: 1,
				Role: entities.RoleAssistant, BlockType: entities.BlockTypeToolUse, Text: "[tool_use grep] forward.tsx",
			},
			Score: 10.0,
		}},
	}}
	cands := fusion.FuseAndPromoteCandidates(lanes, map[string]*services.SessionTurnIndex{"s1": idx}, true, 10)
	foundDecision := false
	for _, c := range cands {
		if c.Seq == 3 && c.PromotedFromFrame {
			foundDecision = true
		}
	}
	if !foundDecision {
		t.Fatalf("expected user decision turn seq=3 to be promoted from Exchange Frame, got %+v", cands)
	}
}

func TestShareByTypeAndEchoDebias(t *testing.T) {
	chunks := []entities.ScoredChunk{
		{Chunk: entities.Chunk{ID: "tr1", BlockType: entities.BlockTypeToolResult}},
		{Chunk: entities.Chunk{ID: "tr2", BlockType: entities.BlockTypeToolResult}},
		{Chunk: entities.Chunk{ID: "tr3", BlockType: entities.BlockTypeToolResult}},
		{Chunk: entities.Chunk{ID: "tx1", BlockType: entities.BlockTypeText}},
	}
	shared := services.ShareByType(chunks, 2)
	if len(shared) != 2 || shared[0].Chunk.ID != "tr1" || shared[1].Chunk.ID != "tx1" {
		t.Fatalf("ShareByType failed to give text its fair share: %+v", shared)
	}

	cands := []entities.Candidate{
		{SessionID: "s1", SourceMessageIndex: 0, Role: entities.RoleUser, Passage: "How to check password strength in Python?"},
		{SessionID: "s1", SourceMessageIndex: 1, Role: entities.RoleAssistant, Passage: "1. Use zxcvbn 2. Check entropy..."},
	}
	debiased := services.EchoDebiasAdjacentQA(cands)
	if debiased[0].Role != entities.RoleAssistant || debiased[0].SourceMessageIndex != 1 {
		t.Fatalf("expected assistant reply promoted before echoed user prompt, got %+v", debiased)
	}
}

func TestSessionQuotaBoundedPooling(t *testing.T) {
	fusion := services.NewFusionEngine(60.0, services.NewExchangeFrameResolver())
	var chunks []entities.ScoredChunk
	// 5 turns from noisy session s1 at top ranks, followed by 3 turns from s2 and s3
	for seq := 0; seq < 5; seq++ {
		id, _ := entities.NewChunkID("s1", "t", seq, 0)
		chunks = append(chunks, entities.ScoredChunk{
			Chunk: entities.Chunk{ID: id, SessionID: "s1", Seq: seq, Role: entities.RoleAssistant, BlockType: entities.BlockTypeText, Text: "s1"},
		})
	}
	for _, sid := range []string{"s2", "s3"} {
		for seq := 0; seq < 2; seq++ {
			id, _ := entities.NewChunkID(sid, "t", seq, 0)
			chunks = append(chunks, entities.ScoredChunk{
				Chunk: entities.Chunk{ID: id, SessionID: sid, Seq: seq, Role: entities.RoleAssistant, BlockType: entities.BlockTypeText, Text: sid},
			})
		}
	}
	lanes := []services.RankedLane{{Weight: 1.0, Chunks: chunks}}
	// Without quota, top-5 is 100% s1.
	noQuota := fusion.FuseAndPromoteCandidatesWithQuota(lanes, nil, false, 5, 0)
	s1Count := 0
	for _, c := range noQuota {
		if c.SessionID == "s1" {
			s1Count++
		}
	}
	if s1Count != 5 {
		t.Fatalf("expected 5 s1 turns without quota, got %d", s1Count)
	}
	// With quota C_s=2 and M=5, s1 is capped at 2, allowing s2 and s3 to enter!
	withQuota := fusion.FuseAndPromoteCandidatesWithQuota(lanes, nil, false, 5, 2)
	counts := map[string]int{}
	for _, c := range withQuota {
		counts[c.SessionID]++
	}
	if len(withQuota) != 5 || counts["s1"] != 2 || counts["s2"] != 2 || counts["s3"] != 1 {
		t.Fatalf("unexpected quota-bounded pool counts: %+v", counts)
	}
}

func TestIncrementalBackfillFrameDedup(t *testing.T) {
	now := time.Now().UTC()
	turns := []entities.Turn{
		{SessionID: "s1", TurnUUID: "t0", Seq: 0, SourceMessageIndex: 0, Timestamp: now, Role: entities.RoleUser,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Why did it fail?"}}},
		{SessionID: "s1", TurnUUID: "t1", Seq: 1, SourceMessageIndex: 1, Timestamp: now, Role: entities.RoleAssistant,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Because replace=true."}}},
	}
	idx := services.BuildSessionTurnIndex("s1", turns)
	indices := map[string]*services.SessionTurnIndex{"s1": idx}
	resolver := services.NewExchangeFrameResolver()

	// Candidate list of 3 hits: s1:0 (echo), s1:1 (answer in s1:0's frame), s2:0 (backfill hit).
	hits := []entities.RecallHit{
		{SessionID: "s1", Seq: 0, SourceMessageIndex: 0},
		{SessionID: "s1", Seq: 1, SourceMessageIndex: 1},
		{SessionID: "s2", Seq: 0, SourceMessageIndex: 0},
	}
	// Standard incremental (truncated to topK=2) drops s1:1 and returns only 1 hit.
	inc := resolver.AttachFramesWithModeLimit(hits, indices, "incremental", 2)
	if len(inc) != 1 || len(inc[0].Exchange) != 1 || inc[0].Exchange[0].Seq != 1 {
		t.Fatalf("expected unbackfilled incremental to return 1 hit with seq=1 attached, got %+v", inc)
	}
	// Backfilled incremental scans past topK=2 and fills slot #2 with s2:0.
	bf := resolver.AttachFramesWithModeLimit(hits, indices, "incremental-backfill", 2)
	if len(bf) != 2 || bf[0].SessionID != "s1" || bf[1].SessionID != "s2" {
		t.Fatalf("expected incremental-backfill to return 2 hits [s1, s2], got %+v", bf)
	}
}

func TestCausalContextTurnsSuppliesProposalToUserRuling(t *testing.T) {
	now := time.Now().UTC()
	turns := []entities.Turn{
		{SessionID: "s1", TurnUUID: "t0", Seq: 0, SourceMessageIndex: 0, Timestamp: now, Role: entities.RoleUser,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Opening prompt"}}},
		{SessionID: "s1", TurnUUID: "t1", Seq: 1, SourceMessageIndex: 1, Timestamp: now, Role: entities.RoleAssistant,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Option A: auto-assign port?"}}},
		{SessionID: "s1", TurnUUID: "t2", Seq: 2, SourceMessageIndex: 2, Timestamp: now, Role: entities.RoleUser,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Auto-assign port (recommended)"}}},
		{SessionID: "s1", TurnUUID: "t3", Seq: 3, SourceMessageIndex: 3, Timestamp: now, Role: entities.RoleAssistant,
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Done implementing auto-assign."}}},
	}
	idx := services.BuildSessionTurnIndex("s1", turns)
	resolver := services.NewExchangeFrameResolver()

	if got := resolver.CausalContextTurns(idx, 0); len(got) != 0 {
		t.Fatalf("expected empty causal context for opening user prompt, got %+v", got)
	}
	if got := resolver.CausalContextTurns(idx, 1); len(got) != 1 || got[0].Seq != 0 {
		t.Fatalf("expected seq=0 for assistant seq=1, got %+v", got)
	}
	if got := resolver.CausalContextTurns(idx, 2); len(got) != 1 || got[0].Seq != 1 {
		t.Fatalf("expected preceding assistant proposal seq=1 for user ruling seq=2, got %+v", got)
	}
	if got := resolver.CausalContextTurns(idx, 3); len(got) != 1 || got[0].Seq != 2 {
		t.Fatalf("expected seq=2 for assistant seq=3, got %+v", got)
	}
}
