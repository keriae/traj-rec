package retrieval

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/repositories"
)

const defaultAnswerInstruct = "Given a question about a past coding-agent session, judge whether the Document DIRECTLY CONTAINS THE ANSWER (the settled decision, root cause, benchmark verdict, or solution), rather than merely asking or repeating the question."

// QwenHTTPReranker invokes POST /v1/rerank (e.g. Qwen/Qwen3-Reranker-4B) and
// optionally wraps inputs with Qwen3-Reranker's official Chat Template + Answer-Oriented <Instruct>.
// Without the official Chat Template on raw vLLM deployments, yes/no logits collapse severely.
type QwenHTTPReranker struct {
	client       *OpenAIClient
	model        string
	useTemplate  bool
	withContext  bool
	ctxMode      string // "none" | "full" | "asym"
	instructText string
}

// NewQwenHTTPReranker creates a dedicated HTTP Reranker Strategy.
func NewQwenHTTPReranker(client *OpenAIClient, model string, useTemplate, withContext bool) repositories.Reranker {
	mode := "none"
	if withContext {
		mode = "full"
	}
	return NewQwenHTTPRerankerWithMode(client, model, useTemplate, mode)
}

// NewQwenHTTPRerankerWithMode creates an HTTP Reranker Strategy with explicit context mode:
//   - "none": score candidate body alone with plain header.
//   - "none-delim": score candidate body alone with uniform "Target Turn to Judge" header (wrapper ablation).
//   - "full": attach full Exchange Frame [p, a, n] context with plain header (symmetric).
//   - "full-delim": attach full Exchange Frame [p, a, n] with delimited "do not score" wrapper (wrapper ablation).
//   - "asym": assistant-only preceding-prompt context (c_i = {p(s,i)} for non-user turns, empty for user turns)
//             with delimited background wrapper (prevents both backward and forward-to-user prose leakage).
//   - "asym-asst-plain": assistant-only preceding-prompt context (c_i = {p(s,i)} for non-user, empty for user) with plain header.
//   - "asym-causal": preceding causal context for both roles (p for assistant/tool, a_prev for user) with uniform delimited wrapper.
//   - "asym-plain": preceding causal context (p for assistant/tool, a_prev for user) with plain header (wrapper ablation).
func NewQwenHTTPRerankerWithMode(client *OpenAIClient, model string, useTemplate bool, ctxMode string) repositories.Reranker {
	mode := strings.ToLower(strings.TrimSpace(ctxMode))
	switch mode {
	case "none", "none-delim", "full", "full-delim", "asym", "asym-asst-plain", "asym-causal", "asym-plain", "asym-asst":
	default:
		mode = "none"
	}
	if mode == "asym-asst" {
		mode = "asym"
	}
	usesCtx := mode != "none" && mode != "none-delim"
	return &QwenHTTPReranker{
		client:       client,
		model:        model,
		useTemplate:  useTemplate,
		withContext:  usesCtx,
		ctxMode:      mode,
		instructText: defaultAnswerInstruct,
	}
}

func (r *QwenHTTPReranker) Name() string {
	if r.ctxMode != "none" && r.ctxMode != "full" {
		return fmt.Sprintf("http-rerank(%s,tpl=%v,ctx=%s)", r.model, r.useTemplate, r.ctxMode)
	}
	return fmt.Sprintf("http-rerank(%s,tpl=%v,ctx=%v)", r.model, r.useTemplate, r.withContext)
}

func (r *QwenHTTPReranker) Rerank(
	ctx context.Context,
	question string,
	candidates []entities.Candidate,
	topK int,
) ([]entities.Candidate, error) {
	if len(candidates) == 0 {
		return nil, nil
	}

	docs := make([]string, len(candidates))
	for i, c := range candidates {
		docs[i] = r.formatCandidateDoc(c)
	}

	wireQuery := question
	wireDocs := docs
	if r.useTemplate {
		wireQuery = fmt.Sprintf(
			"<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: %s\n<Query>: %s\n",
			r.instructText, question,
		)
		wireDocs = make([]string, len(docs))
		for i, d := range docs {
			wireDocs[i] = fmt.Sprintf("<Document>: %s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", d)
		}
	}

	payload := map[string]any{
		"model":     r.model,
		"query":     wireQuery,
		"documents": wireDocs,
		"top_n":     topK,
	}
	raw, err := r.client.postJSON(ctx, "/v1/rerank", payload)
	if err != nil {
		return candidates, err
	}

	var resp struct {
		Results []struct {
			Index          int     `json:"index"`
			RelevanceScore float64 `json:"relevance_score"`
		} `json:"results"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return candidates, fmt.Errorf("decoding /v1/rerank response: %w", err)
	}

	sort.SliceStable(resp.Results, func(i, j int) bool {
		return resp.Results[i].RelevanceScore > resp.Results[j].RelevanceScore
	})

	picked := make([]entities.Candidate, 0, topK)
	seen := make(map[int]struct{}, topK)
	for _, res := range resp.Results {
		if res.Index < 0 || res.Index >= len(candidates) {
			continue
		}
		if _, ok := seen[res.Index]; ok {
			continue
		}
		seen[res.Index] = struct{}{}
		c := candidates[res.Index]
		c.FusedScore = res.RelevanceScore
		picked = append(picked, c)
		if len(picked) >= topK {
			break
		}
	}
	for i, c := range candidates {
		if len(picked) >= topK {
			break
		}
		if _, ok := seen[i]; ok {
			continue
		}
		picked = append(picked, c)
	}
	return picked, nil
}

func (r *QwenHTTPReranker) formatCandidateDoc(c entities.Candidate) string {
	body := c.FullTurnText
	if body == "" || len([]rune(body)) > 2200 {
		if c.Passage != "" {
			body = c.Passage
		}
	}
	body = ClipHeadTail(body, 1100)
	delimited := r.ctxMode == "asym" || r.ctxMode == "asym-causal" || r.ctxMode == "full-delim" || r.ctxMode == "none-delim"

	if !r.withContext {
		if delimited {
			return fmt.Sprintf("Target Turn to Judge [%s %s]:\n%s", c.Role, c.BlockType, body)
		}
		return fmt.Sprintf("[%s %s]\n%s", c.Role, c.BlockType, body)
	}

	var srcTurns []entities.ExchangeTurn
	switch r.ctxMode {
	case "asym-causal", "asym-plain":
		srcTurns = c.CausalContextTurns
		if len(srcTurns) == 0 && len(c.ContextTurns) > 0 {
			for _, ct := range c.ContextTurns {
				if ct.Seq < c.Seq {
					srcTurns = append(srcTurns, ct)
				}
			}
		}
	case "asym", "asym-asst-plain":
		for _, ct := range c.ContextTurns {
			if ct.Seq < c.Seq && (c.Role != entities.RoleAssistant || ct.Role == entities.RoleUser) {
				srcTurns = append(srcTurns, ct)
			}
		}
	default: // "full", "full-delim"
		srcTurns = c.ContextTurns
	}

	var ctxLines []string
	isCausal := r.ctxMode == "asym" || r.ctxMode == "asym-asst-plain" || r.ctxMode == "asym-causal" || r.ctxMode == "asym-plain"
	for _, ct := range srcTurns {
		if strings.TrimSpace(ct.Text) == "" {
			continue
		}
		if isCausal {
			ctxLines = append(ctxLines, fmt.Sprintf("[preceding %s seq%d]: %s", ct.Role, ct.Seq, ClipHeadTail(ct.Text, 260)))
		} else {
			ctxLines = append(ctxLines, fmt.Sprintf("[%s seq%d]: %s", ct.Role, ct.Seq, ClipHeadTail(ct.Text, 260)))
		}
	}
	if len(ctxLines) == 0 {
		if delimited && r.ctxMode != "asym" {
			return fmt.Sprintf("Target Turn to Judge [%s %s]:\n%s", c.Role, c.BlockType, body)
		}
		return fmt.Sprintf("[%s %s]\n%s", c.Role, c.BlockType, body)
	}
	if delimited {
		header := "Context (background only, do not score):"
		if isCausal {
			header = "Preceding Context (background only, do not score):"
		}
		return fmt.Sprintf("%s\n%s\n\nTarget Turn to Judge [%s %s]:\n%s", header, strings.Join(ctxLines, "\n"), c.Role, c.BlockType, body)
	}
	if isCausal {
		return fmt.Sprintf("[%s %s]\n%s\nPreceding Context:\n%s", c.Role, c.BlockType, body, strings.Join(ctxLines, "\n"))
	}
	return fmt.Sprintf("[%s %s]\n%s\nContext:\n%s", c.Role, c.BlockType, body, strings.Join(ctxLines, "\n"))
}
