package services_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/keriae/traj-rec/internal/application/command"
	"github.com/keriae/traj-rec/internal/application/query"
	appservices "github.com/keriae/traj-rec/internal/application/services"
	"github.com/keriae/traj-rec/internal/domain/entities"
	domainservices "github.com/keriae/traj-rec/internal/domain/services"
	"github.com/keriae/traj-rec/internal/infrastructure/db/sqlite"
	"github.com/keriae/traj-rec/internal/infrastructure/retrieval"
	"github.com/keriae/traj-rec/internal/interface/api/rest"
	"github.com/keriae/traj-rec/internal/interface/mcp"
)

func TestEndToEndIngestRecallMCPAndREST(t *testing.T) {
	ctx := context.Background()
	db, err := sqlite.Open(ctx, ":memory:")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	ingestSvc := appservices.NewIngestionService(repo, retrieval.NewNoopEmbedder(), domainservices.DefaultChunker(), nil)
	recallSvc := appservices.NewRecallService(repo, retrieval.NewNoopEmbedder(), retrieval.NewNoopExpander(), retrieval.NewEchoDebiasReranker(), nil)

	now := time.Now().UTC()
	res, err := ingestSvc.IngestSession(ctx, &command.IngestSessionCommand{
		SessionID: "sess-demo",
		Harness:   "codex",
		Repo:      "huggingface/funes",
		Workdir:   "-dev-funes",
		Turns: []entities.Turn{
			{
				SessionID: "sess-demo", TurnUUID: "d-0", Seq: 0, SourceMessageIndex: 0,
				Timestamp: now, Role: entities.RoleUser, Harness: "codex", Repo: "huggingface/funes",
				Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "How much did PR #148 speed up the blas backend on Intel?"}},
			},
			{
				SessionID: "sess-demo", TurnUUID: "d-1", Seq: 1, SourceMessageIndex: 1,
				Timestamp: now.Add(time.Second), Role: entities.RoleAssistant, Harness: "codex", Repo: "huggingface/funes",
				Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "PR #148 FtzDazGuard achieved 5.11x embed speedup and 4.41x rerank speedup on Intel."}},
			},
		},
	})
	if err != nil || res.NewChunks != 2 {
		t.Fatalf("IngestSession = %+v, %v", res, err)
	}

	qRes, err := recallSvc.Recall(ctx, &query.RecallQuery{
		Question: "PR #148 blas backend speedup on Intel",
		Policy:   entities.DefaultRetrievalPolicy(),
	})
	if err != nil || len(qRes.Hits) == 0 {
		t.Fatalf("Recall failed: %+v, %v", qRes, err)
	}
	// EchoDebiasReranker must put the assistant answer (seq=1) at Rank 1!
	if qRes.Hits[0].Seq != 1 || !strings.Contains(qRes.Rendered, "5.11x") {
		t.Fatalf("expected assistant answer at rank 1, got %+v", qRes.Hits[0])
	}

	// Verify MCP JSON-RPC stdio server.
	mcpSrv := mcp.NewServer(recallSvc, entities.DefaultRetrievalPolicy())
	input := `{"jsonrpc":"2.0","id":1,"method":"initialize"}` + "\n" +
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}` + "\n" +
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"recall","arguments":{"query":"FtzDazGuard speedup"}}}` + "\n"
	var mcpOut bytes.Buffer
	if err := mcpSrv.ServeStdio(ctx, strings.NewReader(input), &mcpOut); err != nil {
		t.Fatalf("MCP ServeStdio: %v", err)
	}
	if !strings.Contains(mcpOut.String(), "5.11x") {
		t.Fatalf("expected MCP recall output to contain 5.11x, got %s", mcpOut.String())
	}

	// Verify REST API endpoint & 404 mapping.
	restSrv := rest.NewServer(recallSvc, entities.DefaultRetrievalPolicy())
	ts := httptest.NewServer(restSrv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/recall", "application/json", strings.NewReader(`{"query":"FtzDazGuard"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/recall failed: %v", err)
	}
	var restBody query.RecallQueryResult
	_ = json.NewDecoder(resp.Body).Decode(&restBody)
	_ = resp.Body.Close()
	if len(restBody.Hits) == 0 {
		t.Fatalf("expected hits from REST /v1/recall")
	}

	resp404, err := http.Get(ts.URL + "/v1/sessions/nonexistent/turns")
	if err != nil || resp404.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 for missing session, got %v / %d", err, resp404.StatusCode)
	}
	_ = resp404.Body.Close()
}

type stubConfReranker struct {
	name      string
	confident bool
	calls     int
}

func (s *stubConfReranker) Name() string { return s.name }
func (s *stubConfReranker) Rerank(_ context.Context, _ string, c []entities.Candidate, k int) ([]entities.Candidate, error) {
	s.calls++
	if len(c) > k {
		return c[:k], nil
	}
	return c, nil
}
func (s *stubConfReranker) RerankWithConfidence(ctx context.Context, q string, c []entities.Candidate, k int) ([]entities.Candidate, bool, error) {
	out, err := s.Rerank(ctx, q, c, k)
	return out, s.confident, err
}

type stubGradedReranker struct {
	stubConfReranker
	score float64
}

func (s *stubGradedReranker) RerankWithGradedConfidence(ctx context.Context, q string, c []entities.Candidate, k int) ([]entities.Candidate, bool, float64, error) {
	out, err := s.Rerank(ctx, q, c, k)
	return out, s.confident, s.score, err
}

func TestAdaptiveRecallServiceEscalation(t *testing.T) {
	ctx := context.Background()
	db, err := sqlite.Open(ctx, ":memory:")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	ingestSvc := appservices.NewIngestionService(repo, retrieval.NewNoopEmbedder(), domainservices.DefaultChunker(), nil)
	_, err = ingestSvc.IngestSession(ctx, &command.IngestSessionCommand{
		SessionID: "s1", Harness: "codex",
		Turns: []entities.Turn{{
			SessionID: "s1", TurnUUID: "s1-0", Seq: 0, SourceMessageIndex: 0,
			Timestamp: time.Now().UTC(), Role: entities.RoleAssistant, Harness: "codex",
			Blocks: []entities.Block{{BlockType: entities.BlockTypeText, Text: "Adaptive escalation test passage"}},
		}},
	})
	if err != nil {
		t.Fatalf("IngestSession: %v", err)
	}

	fastRR := &stubConfReranker{name: "fast", confident: true}
	deepRR := &stubConfReranker{name: "deep", confident: true}
	fastSvc := appservices.NewRecallService(repo, retrieval.NewNoopEmbedder(), retrieval.NewNoopExpander(), fastRR, nil)
	deepSvc := appservices.NewRecallService(repo, retrieval.NewNoopEmbedder(), retrieval.NewNoopExpander(), deepRR, nil)
	adaptive := appservices.NewAdaptiveRecallService(fastSvc, deepSvc, 50)

	// Confident fast path should NOT escalate.
	res1, err := adaptive.Recall(ctx, &query.RecallQuery{Question: "Adaptive escalation", Policy: entities.DefaultRetrievalPolicy()})
	if err != nil || res1.Escalated || deepRR.calls != 0 {
		t.Fatalf("expected no escalation when confident=true, got escalated=%v deepCalls=%d err=%v", res1.Escalated, deepRR.calls, err)
	}

	// Non-confident fast path MUST escalate to deep path.
	fastRR.confident = false
	res2, err := adaptive.Recall(ctx, &query.RecallQuery{Question: "Adaptive escalation", Policy: entities.DefaultRetrievalPolicy()})
	if err != nil || !res2.Escalated || deepRR.calls != 1 {
		t.Fatalf("expected escalation when confident=false, got escalated=%v deepCalls=%d err=%v", res2.Escalated, deepRR.calls, err)
	}

	// Graded confidence threshold tau_c=0.82 (Algorithm 2):
	// c_grade=0.88 > 0.82 keeps fast path; c_grade=0.82 <= 0.82 escalates even if binary confident=true.
	gradedFastRR := &stubGradedReranker{stubConfReranker: stubConfReranker{name: "graded-fast", confident: true}, score: 0.88}
	gradedDeepRR := &stubConfReranker{name: "graded-deep", confident: true}
	gFastSvc := appservices.NewRecallService(repo, retrieval.NewNoopEmbedder(), retrieval.NewNoopExpander(), gradedFastRR, nil)
	gDeepSvc := appservices.NewRecallService(repo, retrieval.NewNoopEmbedder(), retrieval.NewNoopExpander(), gradedDeepRR, nil)
	gradedAdaptive := appservices.NewAdaptiveRecallServiceWithThreshold(gFastSvc, gDeepSvc, 50, 0.82)

	res3, err := gradedAdaptive.Recall(ctx, &query.RecallQuery{Question: "Adaptive escalation", Policy: entities.DefaultRetrievalPolicy()})
	if err != nil || res3.Escalated || gradedDeepRR.calls != 0 {
		t.Fatalf("expected no escalation when c_grade=0.88 > 0.82, got escalated=%v deepCalls=%d err=%v", res3.Escalated, gradedDeepRR.calls, err)
	}
	gradedFastRR.score = 0.82
	res4, err := gradedAdaptive.Recall(ctx, &query.RecallQuery{Question: "Adaptive escalation", Policy: entities.DefaultRetrievalPolicy()})
	if err != nil || !res4.Escalated || gradedDeepRR.calls != 1 {
		t.Fatalf("expected escalation when c_grade=0.82 <= 0.82, got escalated=%v deepCalls=%d err=%v", res4.Escalated, gradedDeepRR.calls, err)
	}
}
