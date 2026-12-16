package retrieval

import (
	"context"
	"strings"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/repositories"
	domainservices "github.com/keriae/traj-rec/internal/domain/services"
)

// NoopExpander returns the original question verbatim without any LLM call.
type NoopExpander struct{}

func NewNoopExpander() repositories.QueryExpander { return &NoopExpander{} }
func (e *NoopExpander) Name() string              { return "noop" }
func (e *NoopExpander) Expand(_ context.Context, question string) ([]string, error) {
	return []string{strings.TrimSpace(question)}, nil
}

// NoopReranker keeps candidates in their fused RRF order (zero latency, zero LLM).
type NoopReranker struct{}

func NewNoopReranker() repositories.Reranker { return &NoopReranker{} }
func (r *NoopReranker) Name() string         { return "noop" }
func (r *NoopReranker) Rerank(_ context.Context, _ string, cands []entities.Candidate, topK int) ([]entities.Candidate, error) {
	if len(cands) > topK {
		return cands[:topK], nil
	}
	return cands, nil
}

// EchoDebiasReranker applies the zero-LLM adjacent QA-Swap rule to eliminate
// Query-Question Echo Bias on conversational Q&A pairs in O(K) time.
type EchoDebiasReranker struct{}

func NewEchoDebiasReranker() repositories.Reranker { return &EchoDebiasReranker{} }
func (r *EchoDebiasReranker) Name() string         { return "echo-debias" }
func (r *EchoDebiasReranker) Rerank(_ context.Context, _ string, cands []entities.Candidate, topK int) ([]entities.Candidate, error) {
	out := domainservices.EchoDebiasAdjacentQA(cands)
	if len(out) > topK {
		out = out[:topK]
	}
	return out, nil
}

// NoopEmbedder disables dense vector search for pure lexical BM25 operation.
type NoopEmbedder struct{}

func NewNoopEmbedder() repositories.Embedder { return &NoopEmbedder{} }
func (e *NoopEmbedder) ModelID() string      { return "noop" }
func (e *NoopEmbedder) EmbedPassages(_ context.Context, _ []string) ([][]float32, error) {
	return nil, nil
}
func (e *NoopEmbedder) EmbedQuery(_ context.Context, _ string) ([]float32, error) { return nil, nil }
