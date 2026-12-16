package retrieval

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/repositories"
)

// ListwiseLLMReranker performs Answer-Oriented, Frame-Aware Listwise Reranking
// using an OpenAI-compatible LLM (e.g. deepseek-v4.1-flash with thinking.disabled/low
// or gpt-6.2-sol). It eliminates Query-Question Echo Bias by contrasting all candidates
// alongside their compact Exchange Frame [ctx] snippets in one listwise pass.
type ListwiseLLMReranker struct {
	client        *OpenAIClient
	model         string
	thinkingMode  string
	genericPrompt bool // When true, runs a standard RankGPT-style prompt without Answer-Oriented rules.
	includeCtx    bool // Whether to attach compact [ctx] Exchange Frame snippets to each candidate.
	gradedConf    bool // When true, also requests a calibrated 0-100 confidence score.
}

// NewListwiseLLMReranker creates an Answer-Oriented, Frame-Aware ListwiseLLMReranker Strategy.
func NewListwiseLLMReranker(client *OpenAIClient, model, thinkingMode string) repositories.Reranker {
	return &ListwiseLLMReranker{
		client:       client,
		model:        model,
		thinkingMode: thinkingMode,
		includeCtx:   true,
	}
}

// NewGenericListwiseLLMReranker creates a standard RankGPT-style listwise baseline
// (no Answer-Oriented rules, no [ctx] Exchange Frame context) for controlled prompt ablation.
func NewGenericListwiseLLMReranker(client *OpenAIClient, model, thinkingMode string) repositories.Reranker {
	return &ListwiseLLMReranker{
		client:        client,
		model:         model,
		thinkingMode:  thinkingMode,
		genericPrompt: true,
		includeCtx:    false,
	}
}

// NewListwiseLLMRerankerWithOptions constructs a configurable ListwiseLLMReranker enabling
// 2x2 factorial Prompt x [ctx] ablations and continuous graded confidence scoring (0-100).
func NewListwiseLLMRerankerWithOptions(
	client *OpenAIClient,
	model, thinkingMode string,
	genericPrompt, includeCtx, gradedConf bool,
) repositories.Reranker {
	return &ListwiseLLMReranker{
		client:        client,
		model:         model,
		thinkingMode:  thinkingMode,
		genericPrompt: genericPrompt,
		includeCtx:    includeCtx,
		gradedConf:    gradedConf,
	}
}

func (r *ListwiseLLMReranker) Name() string {
	base := "listwise-llm"
	if r.genericPrompt {
		base = "rankgpt-generic"
	}
	suffix := ""
	if r.genericPrompt && r.includeCtx {
		suffix += "+ctx"
	} else if !r.genericPrompt && !r.includeCtx {
		suffix += "-noctx"
	}
	if r.gradedConf {
		suffix += "+graded"
	}
	return fmt.Sprintf("%s%s(%s,%s)", base, suffix, r.model, r.thinkingMode)
}

func (r *ListwiseLLMReranker) Rerank(
	ctx context.Context,
	question string,
	candidates []entities.Candidate,
	topK int,
) ([]entities.Candidate, error) {
	picked, _, _, err := r.RerankWithGradedConfidence(ctx, question, candidates, topK)
	return picked, err
}

// RerankWithConfidence performs Answer-Oriented Listwise Reranking and returns a
// self-assessed binary confidence flag indicating whether candidate #1 directly
// and unambiguously answers the question (used for Adaptive Selective Escalation).
func (r *ListwiseLLMReranker) RerankWithConfidence(
	ctx context.Context,
	question string,
	candidates []entities.Candidate,
	topK int,
) ([]entities.Candidate, bool, error) {
	picked, conf, _, err := r.RerankWithGradedConfidence(ctx, question, candidates, topK)
	return picked, conf, err
}

// RerankWithGradedConfidence returns the reranked Top-K candidates, binary confidence flag,
// and a continuous confidence score in [0, 1].
func (r *ListwiseLLMReranker) RerankWithGradedConfidence(
	ctx context.Context,
	question string,
	candidates []entities.Candidate,
	topK int,
) ([]entities.Candidate, bool, float64, error) {
	if len(candidates) == 0 {
		return nil, false, 0.0, nil
	}

	var blocks []string
	for i, c := range candidates {
		shortSID := c.SessionID
		if len(shortSID) > 12 {
			shortSID = shortSID[:12]
		}
		mainBody := c.FullTurnText
		if mainBody == "" || len([]rune(mainBody)) > 2200 {
			if c.Passage != "" {
				mainBody = c.Passage
			}
		}
		mainBody = ClipHeadTail(mainBody, 950)

		var ctxParts []string
		if r.includeCtx {
			for _, ct := range c.ContextTurns {
				if strings.TrimSpace(ct.Text) == "" {
					continue
				}
				ctxParts = append(ctxParts, fmt.Sprintf("  [ctx %s seq%d]: %s", ct.Role, ct.Seq, ClipHeadTail(ct.Text, 280)))
			}
		}
		ctxBlock := ""
		if len(ctxParts) > 0 {
			ctxBlock = "\n" + strings.Join(ctxParts, "\n")
		}
		blocks = append(blocks, fmt.Sprintf("[%d] session=%s role=%s type=%s seq=%d\n%s%s",
			i+1, shortSID, c.Role, c.BlockType, c.Seq, mainBody, ctxBlock))
	}

	var system, user string
	if r.genericPrompt {
		system = "You are RankGPT, an intelligent assistant that can rank passages based on their relevancy to the query."
		user = fmt.Sprintf(
			"Query: %s\n\n"+
				"Rank the %d most relevant passages below from most relevant to least relevant.\n"+
				"Output ONLY valid JSON: {\"ranking\": [best_id, second_id, ...]}\n\n"+
				"Passages:\n%s",
			question, topK, strings.Join(blocks, "\n\n---\n\n"),
		)
	} else {
		system = "You are an expert retrieval reranker for coding-agent session memory (traj-rec). " +
			"Your job is to rank candidate turns so that the turn that DIRECTLY CONTAINS THE ANSWER " +
			"comes FIRST (rank 1), followed by the next best supporting/answering turns up to topK total."

		confRule := "4. Set \"confident\": true ONLY if your #1 ranked candidate clearly and directly contains the exact answer " +
			"for the exact subject/PR/project in the question; set \"confident\": false if the true answer may be missing " +
			"from these candidates or ambiguous among multiple similar turns.\n" +
			"Output ONLY valid JSON: {\"ranking\": [best_id, second_id, ...], \"confident\": true}\n\n"
		if r.gradedConf {
			confRule = "4. Set \"confident\": true ONLY if your #1 ranked candidate clearly and directly contains the exact answer " +
				"for the exact subject/PR/project in the question; set \"confident\": false if the true answer may be missing " +
				"from these candidates or ambiguous among multiple similar turns.\n" +
				"5. Also output an integer \"confidence\" (0 to 100) estimating the calibrated probability (%) that your #1 " +
				"candidate is the exact gold answering turn (use 90-100 only for unambiguous exact matches, 50-80 when " +
				"competing turns exist or indirect inference is needed, and 0-45 when the answer may be missing or wrong).\n" +
				"Output ONLY valid JSON: {\"ranking\": [best_id, second_id, ...], \"confident\": true, \"confidence\": 85}\n\n"
		}
		user = fmt.Sprintf(
			"Question: %s\n\n"+
				"CRITICAL RANKING RULES:\n"+
				"1. Prefer the message that ACTUALLY ANSWERS the question (states the decision, conclusion, "+
				"benchmark result, explanation, fix, or code), NOT a message that merely ASKS or repeats the question.\n"+
				"   - For questions asking what was decided/chosen: prefer the user's ruling/selection turn (even if short, "+
				"check its [ctx] to confirm what it answers!) or the turn explicitly stating the settled decision.\n"+
				"   - For questions asking what an investigation/review/test/benchmark found or what an assistant replied: "+
				"prefer the ASSISTANT turn reporting the answer/result, NOT the user's prompt asking for it.\n"+
				"2. Check exact subjects (project name, PR/issue number, tool/library name, scenario) carefully to avoid "+
				"confusing similar topics from other sessions.\n"+
				"3. Return up to %d distinct candidate numbers (1-indexed), ordered strictly from BEST (rank 1) to last.\n"+
				"%s"+
				"Candidates:\n%s",
			question, topK, confRule, strings.Join(blocks, "\n\n---\n\n"),
		)
	}

	maxTok := 2048
	if r.thinkingMode != "" && r.thinkingMode != "disabled" && r.thinkingMode != "none" && r.thinkingMode != "off" {
		maxTok = 8192
	}
	raw, err := r.client.ChatCompletion(ctx, r.model, []ChatMessage{
		{Role: "system", Content: system},
		{Role: "user", Content: user},
	}, maxTok, r.thinkingMode)
	if err != nil {
		// Graceful degradation to fused RRF order.
		return candidates, false, 0.0, err
	}

	order, confident, confScore := parseRankingAndGradedConfidence(raw, r.gradedConf)
	picked := make([]entities.Candidate, 0, topK)
	seen := make(map[int]struct{}, topK)
	for rankPos, oneBased := range order {
		idx := oneBased - 1
		if idx < 0 || idx >= len(candidates) {
			continue
		}
		if _, ok := seen[idx]; ok {
			continue
		}
		seen[idx] = struct{}{}
		c := candidates[idx]
		// Assign monotonically decreasing listwise confidence scores in (0, 1].
		c.FusedScore = 1.0 - float64(rankPos)*0.05
		picked = append(picked, c)
		if len(picked) >= topK {
			break
		}
	}
	for idx, c := range candidates {
		if len(picked) >= topK {
			break
		}
		if _, ok := seen[idx]; ok {
			continue
		}
		picked = append(picked, c)
	}
	return picked, confident, confScore, nil
}

func parseRankingAndConfidence(raw string) ([]int, bool) {
	order, conf, _ := parseRankingAndGradedConfidence(raw, false)
	return order, conf
}

func parseRankingAndGradedConfidence(raw string, gradedMode bool) ([]int, bool, float64) {
	payload := ExtractJSONPayload(raw)
	if payload == nil {
		return nil, false, 0.0
	}
	var obj struct {
		Ranking    []int           `json:"ranking"`
		Confident  *bool           `json:"confident"`
		Confidence json.RawMessage `json:"confidence"`
	}
	if err := json.Unmarshal(payload, &obj); err == nil && len(obj.Ranking) > 0 {
		// Conservative default: if the model omitted the explicit confidence field, treat as uncertain.
		conf := false
		if obj.Confident != nil {
			conf = *obj.Confident
		}
		score := 0.0
		rawConf := strings.TrimSpace(string(obj.Confidence))
		if rawConf != "" && rawConf != "null" {
			var v float64
			if err := json.Unmarshal(obj.Confidence, &v); err == nil {
				// Prompt requests an integer percentage in [0, 100]. Normalize integers (including 1 -> 0.01)
				// and any value > 1.0 by /100 while still accepting fractional probabilities in (0, 1] such as 0.85 or 1.0.
				isIntToken := !strings.ContainsAny(rawConf, ".eE")
				if v > 1.0 || (isIntToken && v > 0.0) {
					v = v / 100.0
				}
				if v < 0.0 {
					v = 0.0
				}
				if v > 1.0 {
					v = 1.0
				}
				score = v
			}
		} else if !gradedMode && conf {
			// In binary-only mode, map explicit confident=true to 1.0.
			// In graded mode, an omitted/null "confidence" conservatively remains 0.0 so escalation is not suppressed.
			score = 1.0
		}
		return obj.Ranking, conf, score
	}
	var arr []int
	if err := json.Unmarshal(payload, &arr); err == nil && len(arr) > 0 {
		return arr, false, 0.0
	}
	return nil, false, 0.0
}
