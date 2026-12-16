package retrieval

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/keriae/traj-rec/internal/domain/repositories"
)

// LLMQueryExpander generates 3 complementary retrieval queries (keywords/identifiers,
// answer-oriented phrasing, and conceptual paraphrase) to overcome lexical divergence.
type LLMQueryExpander struct {
	client       *OpenAIClient
	model        string
	thinkingMode string
}

// NewLLMQueryExpander creates an LLM-backed QueryExpander.
func NewLLMQueryExpander(client *OpenAIClient, model, thinkingMode string) repositories.QueryExpander {
	return &LLMQueryExpander{
		client:       client,
		model:        model,
		thinkingMode: thinkingMode,
	}
}

func (e *LLMQueryExpander) Name() string {
	return fmt.Sprintf("llm-expand(%s,%s)", e.model, e.thinkingMode)
}

func (e *LLMQueryExpander) Expand(ctx context.Context, question string) ([]string, error) {
	q := strings.TrimSpace(question)
	prompt := "You are an expert search query generator for retrieving past coding-agent session logs " +
		"(chats, code reviews, architectural decisions, benchmarks, debugging traces).\n" +
		"The question often avoids copying exact wording from the original answer.\n" +
		"Given the question below, output a JSON object with key \"queries\" containing 3 concise, " +
		"complementary search queries in the same language as the question (preserving all code/project/PR identifiers):\n" +
		"1. A keyword-focused query with exact project names, code symbols, flags, PR/issue numbers, and core nouns.\n" +
		"2. An answer-oriented query phrased as words likely to appear in the ANSWER or DECISION itself " +
		"(conclusions, verdicts, root causes, technical synonyms).\n" +
		"3. A broader conceptual paraphrase covering alternative technical wording.\n" +
		"Return ONLY valid JSON: {\"queries\": [\"...\", \"...\", \"...\"]}\n\n" +
		"Question: " + q

	raw, err := e.client.ChatCompletion(ctx, e.model, []ChatMessage{{Role: "user", Content: prompt}}, 1024, e.thinkingMode)
	if err != nil {
		// Return the original query alongside the error so RecallService can record fallback telemetry
		// while still degrading gracefully to single-query retrieval.
		return []string{q}, err
	}

	var parsed struct {
		Queries []string `json:"queries"`
	}
	if payload := ExtractJSONPayload(raw); payload != nil {
		if uerr := json.Unmarshal(payload, &parsed); uerr != nil {
			return []string{q}, fmt.Errorf("llm query expander invalid json: %w", uerr)
		}
	} else {
		return []string{q}, fmt.Errorf("llm query expander returned no json payload")
	}

	out := []string{q}
	seen := map[string]struct{}{q: {}}
	for _, extra := range parsed.Queries {
		extra = strings.TrimSpace(extra)
		if extra == "" {
			continue
		}
		if _, ok := seen[extra]; ok {
			continue
		}
		seen[extra] = struct{}{}
		out = append(out, extra)
		if len(out) >= 4 {
			break
		}
	}
	return out, nil
}
