package retrieval_test

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/infrastructure/retrieval"
)

func TestQwenHTTPRerankerTemplateAndScoring(t *testing.T) {
	var seenQuery string
	var seenDocs []string
	var seenSource string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenSource = r.Header.Get("X-Source")
		var body struct {
			Query     string   `json:"query"`
			Documents []string `json:"documents"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		seenQuery = body.Query
		seenDocs = body.Documents
		_ = json.NewEncoder(w).Encode(map[string]any{
			"results": []map[string]any{
				{"index": 1, "relevance_score": 0.98},
				{"index": 0, "relevance_score": 0.42},
			},
		})
	}))
	defer srv.Close()

	client := retrieval.NewOpenAIClient(srv.URL, "test-key", "TEST_TENANT", 5*time.Second)
	rr := retrieval.NewQwenHTTPReranker(client, "qwen3-rerank", true, true)
	cands := []entities.Candidate{
		{SessionID: "s1", Seq: 0, Role: entities.RoleUser, BlockType: entities.BlockTypeText, Passage: "How to fix?"},
		{SessionID: "s1", Seq: 1, Role: entities.RoleAssistant, BlockType: entities.BlockTypeText, Passage: "Set FtzDazGuard."},
	}

	out, err := rr.Rerank(context.Background(), "What fixed the denormal stall?", cands, 2)
	if err != nil {
		t.Fatalf("Rerank: %v", err)
	}
	if seenSource != "TEST_TENANT" {
		t.Fatalf("expected X-Source=TEST_TENANT, got %q", seenSource)
	}
	if !strings.Contains(seenQuery, "<|im_start|>system") || !strings.Contains(seenQuery, "<Instruct>:") {
		t.Fatalf("expected Qwen3-Reranker Chat Template in query, got %q", seenQuery)
	}
	if len(seenDocs) != 2 || !strings.Contains(seenDocs[0], "<Document>:") || !strings.Contains(seenDocs[0], "<think>") {
		t.Fatalf("expected Qwen3-Reranker document wrapper, got %v", seenDocs)
	}
	if out[0].Seq != 1 || out[0].FusedScore != 0.98 {
		t.Fatalf("expected candidate 1 ranked first, got %+v", out[0])
	}
}

func TestListwiseLLMRerankerThinkingDisabledAndJSONParse(t *testing.T) {
	var seenPayload map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&seenPayload)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"finish_reason": "stop",
				"message":       map[string]any{"content": "```json\n{\"ranking\": [2, 1]}\n```"},
			}},
		})
	}))
	defer srv.Close()

	client := retrieval.NewOpenAIClient(srv.URL, "test-key", "test-tenant", 5*time.Second)
	rr := retrieval.NewListwiseLLMReranker(client, "deepseek-v4.1-flash", "disabled")
	cands := []entities.Candidate{
		{SessionID: "s1", Seq: 0, Role: entities.RoleUser, BlockType: entities.BlockTypeText, Passage: "question echo"},
		{SessionID: "s1", Seq: 1, Role: entities.RoleAssistant, BlockType: entities.BlockTypeText, Passage: "actual answer"},
	}

	out, err := rr.Rerank(context.Background(), "What was the answer?", cands, 2)
	if err != nil {
		t.Fatalf("Rerank: %v", err)
	}
	thinking, ok := seenPayload["thinking"].(map[string]any)
	if !ok || thinking["type"] != "disabled" {
		t.Fatalf("expected thinking.type=disabled, got %+v", seenPayload["thinking"])
	}
	if out[0].Seq != 1 {
		t.Fatalf("expected candidate 2 (seq=1) ranked #1, got seq=%d", out[0].Seq)
	}
}

func TestHTTPEmbedderMatryoshkaNormalization(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []map[string]any{{
				"index":     0,
				"embedding": []float32{3, 4, 0, 0, 99, 99},
			}},
		})
	}))
	defer srv.Close()

	client := retrieval.NewOpenAIClient(srv.URL, "test-key", "test-embed-tenant", 5*time.Second)
	emb := retrieval.NewHTTPEmbedder(client, "qwen3-emb", 4)
	vecs, err := emb.EmbedPassages(context.Background(), []string{"hello"})
	if err != nil || len(vecs) != 1 || len(vecs[0]) != 4 {
		t.Fatalf("unexpected embedding: %v, %v", vecs, err)
	}
	norm := math.Sqrt(float64(vecs[0][0]*vecs[0][0] + vecs[0][1]*vecs[0][1]))
	if math.Abs(norm-1.0) > 1e-4 {
		t.Fatalf("expected unit-normalized Matryoshka vector, got norm=%f", norm)
	}
}

func TestListwiseLLMRerankerOptionsAndGradedConfidence(t *testing.T) {
	var lastPrompt string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		msgs := body["messages"].([]any)
		lastPrompt = msgs[1].(map[string]any)["content"].(string)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"finish_reason": "stop",
				"message":       map[string]any{"content": `{"ranking": [2, 1], "confident": true, "confidence": 72}`},
			}},
		})
	}))
	defer srv.Close()

	client := retrieval.NewOpenAIClient(srv.URL, "k", "t", 5*time.Second)
	cands := []entities.Candidate{
		{SessionID: "s1", Seq: 0, Role: entities.RoleUser, BlockType: entities.BlockTypeText, Passage: "q",
			ContextTurns: []entities.ExchangeTurn{{Seq: 1, Role: entities.RoleAssistant, Text: "ctx-body"}}},
		{SessionID: "s1", Seq: 1, Role: entities.RoleAssistant, BlockType: entities.BlockTypeText, Passage: "ans"},
	}

	// Answer-oriented without [ctx] + graded confidence
	rrNoCtx := retrieval.NewListwiseLLMRerankerWithOptions(client, "deepseek-v4.1-flash", "disabled", false, false, true)
	gcr, ok := rrNoCtx.(interface {
		RerankWithGradedConfidence(context.Context, string, []entities.Candidate, int) ([]entities.Candidate, bool, float64, error)
	})
	if !ok {
		t.Fatalf("expected GradedConfidenceReranker implementation")
	}
	out, conf, score, err := gcr.RerankWithGradedConfidence(context.Background(), "what?", cands, 2)
	if err != nil || !conf || math.Abs(score-0.72) > 1e-6 || out[0].Seq != 1 {
		t.Fatalf("unexpected graded result: conf=%v score=%f seq0=%d err=%v", conf, score, out[0].Seq, err)
	}
	if strings.Contains(lastPrompt, "[ctx ") {
		t.Fatalf("expected no [ctx] when includeCtx=false")
	}

	// Generic RankGPT WITH [ctx]
	rrGenCtx := retrieval.NewListwiseLLMRerankerWithOptions(client, "deepseek-v4.1-flash", "disabled", true, true, false)
	_, err = rrGenCtx.Rerank(context.Background(), "what?", cands, 2)
	if err != nil {
		t.Fatalf("Rerank generic+ctx: %v", err)
	}
	if !strings.Contains(lastPrompt, "[ctx ") {
		t.Fatalf("expected [ctx] when genericPrompt=true and includeCtx=true")
	}

	// Verify integer 1% confidence ("confidence": 1) normalizes to 0.01 rather than 1.00.
	srvOne := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"finish_reason": "stop",
				"message":       map[string]any{"content": `{"ranking": [2, 1], "confident": false, "confidence": 1}`},
			}},
		})
	}))
	defer srvOne.Close()
	rrOne := retrieval.NewListwiseLLMRerankerWithOptions(retrieval.NewOpenAIClient(srvOne.URL, "k", "t", 5*time.Second), "deepseek-v4.1-flash", "disabled", false, true, true)
	gcrOne := rrOne.(interface {
		RerankWithGradedConfidence(context.Context, string, []entities.Candidate, int) ([]entities.Candidate, bool, float64, error)
	})
	_, confOne, scoreOne, err := gcrOne.RerankWithGradedConfidence(context.Background(), "what?", cands, 2)
	if err != nil || confOne || math.Abs(scoreOne-0.01) > 1e-6 {
		t.Fatalf("expected confidence=1 -> 0.01, got conf=%v score=%f err=%v", confOne, scoreOne, err)
	}

	// In graded mode, an omitted "confidence" field must conservatively default to 0.0 even when confident=true.
	srvOmit := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"finish_reason": "stop",
				"message":       map[string]any{"content": `{"ranking": [2, 1], "confident": true}`},
			}},
		})
	}))
	defer srvOmit.Close()
	rrOmit := retrieval.NewListwiseLLMRerankerWithOptions(retrieval.NewOpenAIClient(srvOmit.URL, "k", "t", 5*time.Second), "deepseek-v4.1-flash", "disabled", false, true, true)
	gcrOmit := rrOmit.(interface {
		RerankWithGradedConfidence(context.Context, string, []entities.Candidate, int) ([]entities.Candidate, bool, float64, error)
	})
	_, confOmit, scoreOmit, err := gcrOmit.RerankWithGradedConfidence(context.Background(), "what?", cands, 2)
	if err != nil || !confOmit || scoreOmit != 0.0 {
		t.Fatalf("expected omitted confidence in graded mode -> 0.0, got conf=%v score=%f err=%v", confOmit, scoreOmit, err)
	}
}

func TestLLMQueryExpanderPropagatesErrorsForFallbackTelemetry(t *testing.T) {
	srvErr := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer srvErr.Close()

	exp := retrieval.NewLLMQueryExpander(retrieval.NewOpenAIClient(srvErr.URL, "k", "t", 5*time.Second), "gpt-6.2-sol", "low")
	qs, err := exp.Expand(context.Background(), "how was retry handled?")
	if err == nil {
		t.Fatalf("expected error from LLMQueryExpander on HTTP 400")
	}
	if len(qs) != 1 || qs[0] != "how was retry handled?" {
		t.Fatalf("expected graceful fallback to original question, got %v", qs)
	}
}

func TestQwenHTTPRerankerAsymmetricContextAndReasoningUsage(t *testing.T) {
	var seenDocs []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/v1/rerank") {
			var body struct {
				Documents []string `json:"documents"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			seenDocs = body.Documents
			_ = json.NewEncoder(w).Encode(map[string]any{
				"results": []map[string]any{
					{"index": 1, "relevance_score": 0.95},
					{"index": 0, "relevance_score": 0.20},
				},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"finish_reason": "stop", "message": map[string]any{"content": "ok"}}},
			"usage": map[string]any{
				"prompt_tokens":     100,
				"completion_tokens": 20,
				"total_tokens":      270,
				"completion_tokens_details": map[string]any{
					"reasoning_tokens": 150,
				},
			},
		})
	}))
	defer srv.Close()

	client := retrieval.NewOpenAIClient(srv.URL, "k", "t", 5*time.Second)
	rr := retrieval.NewQwenHTTPRerankerWithMode(client, "qwen3-rerank", true, "asym")
	cands := []entities.Candidate{
		{
			SessionID: "s1", Seq: 0, Role: entities.RoleUser, BlockType: entities.BlockTypeText,
			Passage: "Why did rebuild happen?",
			ContextTurns: []entities.ExchangeTurn{
				{Seq: 5, Role: entities.RoleAssistant, Text: "SECRET_ANSWER_SHOULD_NOT_LEAK"},
			},
		},
		{
			SessionID: "s1", Seq: 5, Role: entities.RoleAssistant, BlockType: entities.BlockTypeText,
			Passage: "Because replace=true.",
			ContextTurns: []entities.ExchangeTurn{
				{Seq: 0, Role: entities.RoleUser, Text: "Why did rebuild happen?"},
			},
		},
	}
	if _, err := rr.Rerank(context.Background(), "why rebuild?", cands, 2); err != nil {
		t.Fatalf("Rerank asym: %v", err)
	}
	if len(seenDocs) != 2 {
		t.Fatalf("expected 2 docs, got %d", len(seenDocs))
	}
	if strings.Contains(seenDocs[0], "SECRET_ANSWER_SHOULD_NOT_LEAK") {
		t.Fatalf("asymmetric ctx leaked following assistant answer into echoed user prompt: %q", seenDocs[0])
	}
	if !strings.Contains(seenDocs[1], "Why did rebuild happen?") {
		t.Fatalf("asymmetric ctx omitted preceding user prompt from assistant turn: %q", seenDocs[1])
	}
	// Verify asym-causal supplies preceding assistant proposal a_prev to follow-up user rulings
	// while never leaking the following assistant answer.
	rrCausal := retrieval.NewQwenHTTPRerankerWithMode(client, "qwen3-rerank", true, "asym-causal")
	cands2 := []entities.Candidate{{
		SessionID: "s1", Seq: 3, Role: entities.RoleUser, BlockType: entities.BlockTypeText,
		Passage:            "Auto-assign port (recommended)",
		ContextTurns:       []entities.ExchangeTurn{{Seq: 4, Role: entities.RoleAssistant, Text: "FOLLOWING_ANSWER"}},
		CausalContextTurns: []entities.ExchangeTurn{{Seq: 2, Role: entities.RoleAssistant, Text: "PROPOSAL_LISTEN_PORT"}},
	}}
	if _, err := rrCausal.Rerank(context.Background(), "listen_port?", cands2, 1); err != nil {
		t.Fatalf("Rerank asym-causal user ruling: %v", err)
	}
	if !strings.Contains(seenDocs[0], "PROPOSAL_LISTEN_PORT") || strings.Contains(seenDocs[0], "FOLLOWING_ANSWER") {
		t.Fatalf("user ruling causal context mismatch: %q", seenDocs[0])
	}
	rrPlain := retrieval.NewQwenHTTPRerankerWithMode(client, "qwen3-rerank", true, "asym-asst-plain")
	if _, err := rrPlain.Rerank(context.Background(), "why rebuild?", cands, 2); err != nil {
		t.Fatalf("Rerank asym-asst-plain: %v", err)
	}
	if strings.Contains(seenDocs[1], "Target Turn to Judge") || !strings.Contains(seenDocs[1], "Preceding Context:") {
		t.Fatalf("expected plain wrapper with Preceding Context on assistant turn, got %q", seenDocs[1])
	}

	if _, err := client.ChatCompletion(context.Background(), "gpt-6.2-sol", []retrieval.ChatMessage{{Role: "user", Content: "hi"}}, 64, "low"); err != nil {
		t.Fatalf("ChatCompletion: %v", err)
	}
	u := client.Usage()
	if u.PromptTokens != 100 || u.CompletionTokens != 20 || u.ReasoningTokens != 150 || u.TotalTokens != 270 {
		t.Fatalf("unexpected token accounting: %+v", u)
	}
}
