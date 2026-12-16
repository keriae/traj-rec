package retrieval

import (
	"context"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/repositories"
)

const pointwiseSystemPrompt = `You are an Answer-Oriented pointwise relevance judge for coding-agent session recall.
Score a SINGLE candidate turn on a 0-100 scale for how directly it CONTAINS THE ANSWER (the settled decision, root cause, benchmark verdict, explanation, fix, or code) to the retrospective question.
CRITICAL RULES:
- Give LOW scores (0-25) to turns that merely ASK or REPEAT the question, or discuss an unrelated project/PR/tool.
- Give HIGH scores (75-100) ONLY if the target turn itself directly states the answer (the user's settled ruling for decision questions, or the assistant's diagnosis/verdict/result for investigation/verdict questions).
- Output ONLY a single integer from 0 to 100 and nothing else.`

var firstIntRe = regexp.MustCompile(`\b(100|[1-9]?[0-9])\b`)

// PointwiseLLMReranker scores each candidate independently with an LLM to cleanly decouple
// model capacity from joint listwise comparison on identical candidate pools.
type PointwiseLLMReranker struct {
	client      *OpenAIClient
	model       string
	thinking    string
	ctxMode     string // "none" | "full" | "asym-asst" | "asym"
	concurrency int
}

// NewPointwiseLLMReranker constructs a controlled pointwise LLM reranker.
func NewPointwiseLLMReranker(client *OpenAIClient, model, thinking, ctxMode string) repositories.Reranker {
	mode := strings.ToLower(strings.TrimSpace(ctxMode))
	switch mode {
	case "none", "full", "asym-asst", "asym":
	default:
		mode = "none"
	}
	return &PointwiseLLMReranker{
		client:      client,
		model:       model,
		thinking:    thinking,
		ctxMode:     mode,
		concurrency: 16,
	}
}

func (r *PointwiseLLMReranker) Name() string {
	return fmt.Sprintf("llm-pointwise(%s,think=%s,ctx=%s)", r.model, r.thinking, r.ctxMode)
}

func (r *PointwiseLLMReranker) Rerank(
	ctx context.Context,
	question string,
	candidates []entities.Candidate,
	topK int,
) ([]entities.Candidate, error) {
	if len(candidates) == 0 {
		return nil, nil
	}
	if topK <= 0 || topK > len(candidates) {
		topK = len(candidates)
	}

	// Reuse QwenHTTPReranker's exact candidate document formatting for strict parity.
	fmtHelper := NewQwenHTTPRerankerWithMode(nil, "", false, r.ctxMode).(*QwenHTTPReranker)

	scores := make([]float64, len(candidates))
	errs := make([]error, len(candidates))

	sem := make(chan struct{}, r.concurrency)
	var wg sync.WaitGroup
	for i, c := range candidates {
		wg.Add(1)
		go func(idx int, cand entities.Candidate) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			doc := fmtHelper.formatCandidateDoc(cand)
			msgs := []ChatMessage{
				{Role: "system", Content: pointwiseSystemPrompt},
				{Role: "user", Content: fmt.Sprintf("Question: %s\n\nCandidate Turn:\n%s\n\nScore (0-100):", question, doc)},
			}
			raw, err := r.client.ChatCompletion(ctx, r.model, msgs, 16, r.thinking)
			if err != nil {
				errs[idx] = err
				scores[idx] = -1.0
				return
			}
			m := firstIntRe.FindString(strings.TrimSpace(raw))
			if m == "" {
				scores[idx] = 0.0
				return
			}
			v, perr := strconv.Atoi(m)
			if perr != nil {
				scores[idx] = 0.0
				return
			}
			scores[idx] = float64(v) / 100.0
		}(i, c)
	}
	wg.Wait()

	// If every candidate errored, propagate error so caller counts fallback.
	okCount := 0
	var firstErr error
	for _, err := range errs {
		if err == nil {
			okCount++
		} else if firstErr == nil {
			firstErr = err
		}
	}
	if okCount == 0 && firstErr != nil {
		return candidates, firstErr
	}

	type scoredIdx struct {
		idx   int
		score float64
	}
	order := make([]scoredIdx, len(candidates))
	for i := range candidates {
		order[i] = scoredIdx{idx: i, score: scores[i]}
	}
	sort.SliceStable(order, func(i, j int) bool {
		return order[i].score > order[j].score
	})

	out := make([]entities.Candidate, 0, topK)
	for i := 0; i < topK && i < len(order); i++ {
		c := candidates[order[i].idx]
		c.FusedScore = order[i].score
		out = append(out, c)
	}
	return out, nil
}
