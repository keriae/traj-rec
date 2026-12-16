package sqlite_test

import (
	"context"
	"testing"
	"time"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/services"
	"github.com/keriae/traj-rec/internal/infrastructure/db/sqlite"
)

func TestTokenizerCJKAndIdentifiers(t *testing.T) {
	toks := sqlite.Tokenize("listen_port 自动分配端口 FtzDazGuard")
	joined := " " + sqlite.TokenizeForIndex("listen_port 自动分配端口 FtzDazGuard") + " "
	for _, want := range []string{" listen_port ", " listen ", " port ", " 自动 ", " 动分 ", " 分配 ", " ftzdazguard "} {
		if !contains(joined, want) {
			t.Fatalf("expected token %q in %q (all=%v)", want, joined, toks)
		}
	}
}

func contains(s, sub string) bool {
	return len(sub) == 0 || (len(s) >= len(sub) && indexString(s, sub) >= 0)
}

func indexString(s, sub string) int {
	for i := 0; i <= len(s)-len(sub); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func TestSQLiteRepositoryLifecycleAndSearch(t *testing.T) {
	ctx := context.Background()
	db, err := sqlite.Open(ctx, ":memory:")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	now := time.Now().UTC()
	turns := []entities.Turn{
		{
			SessionID: "sess-a", TurnUUID: "sess-a-0", Seq: 0, SourceMessageIndex: 0,
			Timestamp: now, Role: entities.RoleUser, Harness: "claude_code", Repo: "org/flvx",
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "ny 导入格式怎么处理缺省端口？"}},
		},
		{
			SessionID: "sess-a", TurnUUID: "sess-a-1", Seq: 1, SourceMessageIndex: 1,
			Timestamp: now.Add(time.Second), Role: entities.RoleAssistant, Harness: "claude_code", Repo: "org/flvx",
			Blocks: []entities.Block{
				{BlockType: entities.BlockTypeText, Text: "listen_port 为 null 时自动分配端口。"},
				{BlockType: entities.BlockTypeToolResult, ToolName: "read", Text: "big raw file output"},
			},
		},
	}

	sess := entities.NewSession("sess-a", "claude_code", "org/flvx", "-repo", turns)
	chunks, err := services.DefaultChunker().ChunkSession(sess)
	if err != nil {
		t.Fatalf("ChunkSession: %v", err)
	}
	sess.AttachChunks(chunks)
	vs, err := entities.NewValidatedSession(sess)
	if err != nil {
		t.Fatalf("NewValidatedSession: %v", err)
	}

	inserted, err := repo.SaveSession(ctx, vs)
	if err != nil || inserted != 3 {
		t.Fatalf("SaveSession = (%d, %v), want 3", inserted, err)
	}
	// Re-saving must be idempotent (0 new chunks).
	again, err := repo.SaveSession(ctx, vs)
	if err != nil || again != 0 {
		t.Fatalf("idempotent SaveSession = (%d, %v), want 0", again, err)
	}

	// BM25 search with claude dual-spelling facet (`claude` must match `claude_code`).
	bm25Hits, err := repo.SearchBM25(ctx, "自动分配端口 listen_port", entities.RecallFilter{Harness: "claude"}, 5)
	if err != nil || len(bm25Hits) == 0 || bm25Hits[0].Chunk.Seq != 1 {
		t.Fatalf("SearchBM25 failed: hits=%+v err=%v", bm25Hits, err)
	}

	// Tier-Selective pending list (maxTier = L1 Text must skip L3 ToolResult).
	pendingL1, err := repo.ListUnembeddedChunks(ctx, entities.TierText, 10)
	if err != nil || len(pendingL1) != 2 {
		t.Fatalf("ListUnembeddedChunks(L1) = %d, %v, want 2", len(pendingL1), err)
	}

	// SaveEmbeddings + Exact Vector Search.
	vecs := map[entities.ChunkID][]float32{
		pendingL1[0].ID: {1, 0, 0, 0},
		pendingL1[1].ID: {0, 1, 0, 0},
	}
	if err := repo.SaveEmbeddings(ctx, "test-emb@4d", vecs); err != nil {
		t.Fatalf("SaveEmbeddings: %v", err)
	}
	vecHits, err := repo.SearchVector(ctx, []float32{0.1, 0.99, 0, 0}, entities.RecallFilter{}, 2)
	if err != nil || len(vecHits) != 2 || vecHits[0].Chunk.ID != pendingL1[1].ID {
		t.Fatalf("SearchVector failed: hits=%+v err=%v", vecHits, err)
	}

	// ScanLiteral & Stats.
	matches, err := repo.ScanLiteral(ctx, "sess-a", "listen_port", false, nil, nil, 40)
	if err != nil || len(matches) != 1 {
		t.Fatalf("ScanLiteral = %d, %v", len(matches), err)
	}
	stats, err := repo.Stats(ctx)
	if err != nil || stats.SessionCount != 1 || stats.ChunkCount != 3 || stats.EmbeddedChunkCount != 2 {
		t.Fatalf("unexpected stats: %+v, %v", stats, err)
	}
}
