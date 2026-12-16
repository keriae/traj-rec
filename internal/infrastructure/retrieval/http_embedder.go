package retrieval

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/keriae/traj-rec/internal/domain/repositories"
)

// HTTPEmbedder calls an OpenAI-compatible POST /v1/embeddings endpoint (e.g. qwen3-emb)
// with optional Matryoshka dimension truncation (e.g. 4096 -> 512) and L2 normalization.
type HTTPEmbedder struct {
	client    *OpenAIClient
	model     string
	targetDim int // 0 keeps full model dimension; >0 truncates & re-normalizes (MRL)
}

// NewHTTPEmbedder creates an HTTP-backed Embedder Strategy.
func NewHTTPEmbedder(client *OpenAIClient, model string, targetDim int) repositories.Embedder {
	return &HTTPEmbedder{
		client:    client,
		model:     model,
		targetDim: targetDim,
	}
}

func (e *HTTPEmbedder) ModelID() string {
	if e.targetDim > 0 {
		return fmt.Sprintf("%s@%dd", e.model, e.targetDim)
	}
	return e.model
}

func (e *HTTPEmbedder) EmbedPassages(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	inputs := make([]string, len(texts))
	for i, t := range texts {
		// Guard against oversized chunks exceeding model token cap.
		inputs[i] = ClipHeadTail(t, 3200)
		if inputs[i] == "" {
			inputs[i] = " "
		}
	}
	return e.callEmbeddings(ctx, inputs)
}

func (e *HTTPEmbedder) EmbedQuery(ctx context.Context, query string) ([]float32, error) {
	q := strings.TrimSpace(query)
	if q == "" {
		return nil, nil
	}
	// Qwen3-Embedding uses an instruction prefix for asymmetric query retrieval.
	if strings.Contains(strings.ToLower(e.model), "qwen3") {
		q = "Instruct: Given a question about a past coding-agent session, retrieve relevant passages that answer the query\nQuery: " + q
	}
	vecs, err := e.callEmbeddings(ctx, []string{q})
	if err != nil || len(vecs) == 0 {
		return nil, err
	}
	return vecs[0], nil
}

func (e *HTTPEmbedder) callEmbeddings(ctx context.Context, inputs []string) ([][]float32, error) {
	payload := map[string]any{
		"model": e.model,
		"input": inputs,
	}
	raw, err := e.client.postJSON(ctx, "/v1/embeddings", payload)
	if err != nil {
		return nil, err
	}
	var resp struct {
		Data []struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, fmt.Errorf("decoding /v1/embeddings response: %w", err)
	}
	out := make([][]float32, len(inputs))
	for _, item := range resp.Data {
		if item.Index < 0 || item.Index >= len(inputs) {
			continue
		}
		out[item.Index] = truncateAndNormalize(item.Embedding, e.targetDim)
	}
	return out, nil
}

func truncateAndNormalize(v []float32, dim int) []float32 {
	n := len(v)
	if dim > 0 && dim < n {
		n = dim
	}
	if n == 0 {
		return nil
	}
	var sum float64
	for i := 0; i < n; i++ {
		x := float64(v[i])
		sum += x * x
	}
	if sum == 0 {
		return v[:n]
	}
	inv := float32(1.0 / math.Sqrt(sum))
	res := make([]float32, n)
	for i := 0; i < n; i++ {
		res[i] = v[i] * inv
	}
	return res
}
