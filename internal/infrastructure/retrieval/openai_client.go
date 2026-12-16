package retrieval

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"time"
)

// ChatMessage represents one OpenAI-compatible chat turn.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// TokenUsage summarizes cumulative LLM token usage across an OpenAIClient.
type TokenUsage struct {
	ChatCalls        int64 `json:"chat_calls"`
	PromptTokens     int64 `json:"prompt_tokens"`
	CompletionTokens int64 `json:"completion_tokens"`
	ReasoningTokens  int64 `json:"reasoning_tokens"`
	TotalTokens      int64 `json:"total_tokens"`
}

// OpenAIClient is a resilient HTTP client for OpenAI-compatible /v1/chat/completions,
// /v1/embeddings, and /v1/rerank endpoints (supporting X-Source tenant routing,
// thinking mode controls, deterministic temperature=0, and token accounting).
type OpenAIClient struct {
	baseURL          string
	apiKey           string
	tenant           string
	httpClient       *http.Client
	chatCalls        atomic.Int64
	promptTokens     atomic.Int64
	completionTokens atomic.Int64
	reasoningTokens  atomic.Int64
	totalTokens      atomic.Int64
}

// Usage returns cumulative token and call counters observed by this client.
func (c *OpenAIClient) Usage() TokenUsage {
	return TokenUsage{
		ChatCalls:        c.chatCalls.Load(),
		PromptTokens:     c.promptTokens.Load(),
		CompletionTokens: c.completionTokens.Load(),
		ReasoningTokens:  c.reasoningTokens.Load(),
		TotalTokens:      c.totalTokens.Load(),
	}
}

// NewOpenAIClient constructs a configured OpenAIClient.
func NewOpenAIClient(baseURL, apiKey, tenant string, timeout time.Duration) *OpenAIClient {
	if timeout <= 0 {
		timeout = 120 * time.Second
	}
	return &OpenAIClient{
		baseURL: strings.TrimRight(baseURL, "/"),
		apiKey:  apiKey,
		tenant:  tenant,
		httpClient: &http.Client{
			Timeout: timeout,
		},
	}
}

// ChatCompletion executes POST /v1/chat/completions with bounded exponential backoff retries.
// thinkingMode supports: "disabled" (thinking:{type:disabled}), "low" (reasoning_effort:low), or "default".
func (c *OpenAIClient) ChatCompletion(
	ctx context.Context,
	model string,
	messages []ChatMessage,
	maxTokens int,
	thinkingMode string,
) (string, error) {
	payload := map[string]any{
		"model":      model,
		"messages":   messages,
		"max_tokens": maxTokens,
	}
	switch strings.ToLower(strings.TrimSpace(thinkingMode)) {
	case "disabled", "none", "off":
		payload["thinking"] = map[string]string{"type": "disabled"}
		payload["temperature"] = 0
	case "low":
		payload["reasoning_effort"] = "low"
	case "medium":
		payload["reasoning_effort"] = "medium"
	}

	raw, err := c.postJSON(ctx, "/v1/chat/completions", payload)
	if err != nil {
		return "", err
	}
	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int64 `json:"prompt_tokens"`
			CompletionTokens int64 `json:"completion_tokens"`
			ReasoningTokens  int64 `json:"reasoning_tokens"`
			TotalTokens      int64 `json:"total_tokens"`
			CompletionDetails struct {
				ReasoningTokens int64 `json:"reasoning_tokens"`
			} `json:"completion_tokens_details"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return "", fmt.Errorf("decoding chat completion response: %w", err)
	}
	c.chatCalls.Add(1)
	c.promptTokens.Add(resp.Usage.PromptTokens)
	c.completionTokens.Add(resp.Usage.CompletionTokens)
	rtok := resp.Usage.CompletionDetails.ReasoningTokens
	if rtok == 0 {
		rtok = resp.Usage.ReasoningTokens
	}
	c.reasoningTokens.Add(rtok)
	ttok := resp.Usage.TotalTokens
	if ttok == 0 {
		ttok = resp.Usage.PromptTokens + resp.Usage.CompletionTokens + rtok
	}
	c.totalTokens.Add(ttok)
	if len(resp.Choices) == 0 || strings.TrimSpace(resp.Choices[0].Message.Content) == "" {
		return "", fmt.Errorf("empty chat completion content")
	}
	return resp.Choices[0].Message.Content, nil
}

func (c *OpenAIClient) postJSON(ctx context.Context, path string, payload any) ([]byte, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("marshaling request for %s: %w", path, err)
	}
	url := c.baseURL + path

	var lastErr error
	for attempt := 0; attempt < 8; attempt++ {
		if attempt > 0 {
			backoff := time.Duration(1<<uint(attempt-1)) * time.Second
			if backoff > 20*time.Second {
				backoff = 20 * time.Second
			}
			if lastErr != nil && strings.Contains(lastErr.Error(), "HTTP 429") {
				// QPM rate-limit windows reset on 60s boundaries; back off gracefully.
				backoff = time.Duration(10*attempt) * time.Second
				if backoff > 35*time.Second {
					backoff = 35 * time.Second
				}
			}
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(backoff):
			}
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		if c.apiKey != "" {
			req.Header.Set("Authorization", "Bearer "+c.apiKey)
		}
		if c.tenant != "" {
			req.Header.Set("X-Source", c.tenant)
		}

		resp, err := c.httpClient.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		respBytes, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if readErr != nil {
			lastErr = readErr
			continue
		}
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			return respBytes, nil
		}
		snippet := string(respBytes)
		if len(snippet) > 300 {
			snippet = snippet[:300]
		}
		lastErr = fmt.Errorf("HTTP %d from %s: %s", resp.StatusCode, path, snippet)
		// Do not retry hard client auth/permission errors.
		if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden || resp.StatusCode == http.StatusBadRequest {
			return nil, lastErr
		}
	}
	return nil, fmt.Errorf("request to %s failed after retries: %w", path, lastErr)
}

// ExtractJSONPayload strips optional markdown code fences and extracts the outermost JSON object or array.
func ExtractJSONPayload(raw string) []byte {
	s := strings.TrimSpace(raw)
	if idx := strings.Index(s, "```"); idx >= 0 {
		rest := s[idx+3:]
		if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
			rest = rest[nl+1:]
		}
		if end := strings.Index(rest, "```"); end >= 0 {
			s = strings.TrimSpace(rest[:end])
		}
	}
	if json.Valid([]byte(s)) {
		return []byte(s)
	}
	for _, pair := range [][2]byte{{'{', '}'}, {'[', ']'}} {
		i := strings.IndexByte(s, pair[0])
		j := strings.LastIndexByte(s, pair[1])
		if i >= 0 && j > i {
			cand := []byte(s[i : j+1])
			if json.Valid(cand) {
				return cand
			}
		}
	}
	return nil
}

// ClipHeadTail keeps 72% head and 28% tail in Unicode runes so verdicts/conclusions
// at the end of long coding-agent messages are preserved without exceeding token budgets.
func ClipHeadTail(s string, maxRunes int) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	if len(runes) <= maxRunes || maxRunes <= 20 {
		return s
	}
	head := int(float64(maxRunes) * 0.72)
	tail := maxRunes - head - 10
	if tail < 10 {
		tail = 10
	}
	return string(runes[:head]) + "\n...[...]\n" + string(runes[len(runes)-tail:])
}
