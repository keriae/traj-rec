package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

// Config holds runtime settings loaded from environment variables and optional
// local Codex CLI configuration (~/.codex/auth.json, ~/.codex/config.toml).
// Credentials are never persisted in the repository.
type Config struct {
	DBPath       string
	BaseURL      string
	APIKey       string
	Tenant       string // X-Source header for LLM chat/completions
	RerankTenant string // X-Source header for /v1/rerank (may differ from LLM tenant)
	EmbedTenant  string // X-Source header for /v1/embeddings
	LLMModel     string
	RerankModel  string
	EmbedModel   string
	EmbedDim     int    // Matryoshka truncation dim (0 = full model dim; 512 recommended for qwen3-emb)
	ThinkingMode string // "disabled" | "low" | "default"
	HTTPAddr     string
}

// DefaultConfig returns sensible production defaults and hydrates credentials
// from environment variables or ~/.codex if present.
func DefaultConfig() Config {
	cfg := Config{
		DBPath:       envOr("TRAJ_REC_DB", "./traj-rec.db"),
		BaseURL:      envOr("TRAJ_REC_BASE_URL", "https://api.openai.com"),
		APIKey:       firstEnv("TRAJ_REC_API_KEY", "OPENAI_API_KEY"),
		Tenant:       envOr("TRAJ_REC_TENANT", ""),
		RerankTenant: envOr("TRAJ_REC_RERANK_TENANT", ""),
		EmbedTenant:  envOr("TRAJ_REC_EMBED_TENANT", ""),
		LLMModel:     envOr("TRAJ_REC_LLM_MODEL", "deepseek-v4.1-flash"),
		RerankModel:  envOr("TRAJ_REC_RERANK_MODEL", "qwen3-rerank"),
		EmbedModel:   envOr("TRAJ_REC_EMBED_MODEL", "qwen3-emb"),
		EmbedDim:     512,
		ThinkingMode: envOr("TRAJ_REC_THINKING", "disabled"),
		HTTPAddr:     envOr("TRAJ_REC_HTTP_ADDR", ":8090"),
	}

	// Hydrate missing API key / base_url / tenant from ~/.codex when available.
	home, err := os.UserHomeDir()
	if err == nil && home != "" {
		if cfg.APIKey == "" {
			if sk := readCodexAuthKey(filepath.Join(home, ".codex", "auth.json")); sk != "" {
				cfg.APIKey = sk
			}
		}
		if os.Getenv("TRAJ_REC_BASE_URL") == "" {
			if baseURL, tenant := readCodexProvider(filepath.Join(home, ".codex", "config.toml")); baseURL != "" {
				cfg.BaseURL = strings.TrimRight(baseURL, "/")
				if cfg.Tenant == "" && tenant != "" {
					cfg.Tenant = tenant
				}
			}
		}
	}
	if cfg.RerankTenant == "" {
		cfg.RerankTenant = cfg.Tenant
	}
	if cfg.EmbedTenant == "" {
		cfg.EmbedTenant = cfg.Tenant
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	return cfg
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func firstEnv(keys ...string) string {
	for _, k := range keys {
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			return v
		}
	}
	return ""
}

func readCodexAuthKey(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		return ""
	}
	if v, ok := m["OPENAI_API_KEY"].(string); ok {
		return strings.TrimSpace(v)
	}
	return ""
}

// readCodexProvider extracts base_url and x-source from ~/.codex/config.toml
// without requiring an external TOML parser dependency.
func readCodexProvider(path string) (baseURL, tenant string) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", ""
	}
	for _, line := range strings.Split(string(data), "\n") {
		trimmed := strings.TrimSpace(line)
		if baseURL == "" && strings.HasPrefix(trimmed, "base_url") && strings.Contains(trimmed, "=") {
			parts := strings.SplitN(trimmed, "=", 2)
			v := strings.Trim(strings.TrimSpace(parts[1]), `"'`)
			if strings.HasPrefix(v, "http://") || strings.HasPrefix(v, "https://") {
				baseURL = strings.TrimSuffix(strings.TrimRight(v, "/"), "/v1")
			}
		}
		if tenant == "" && strings.Contains(trimmed, "x-source") {
			// Handles: http_headers = { "x-source" = "my-tenant" }
			idx := strings.Index(trimmed, "x-source")
			rest := trimmed[idx+len("x-source"):]
			if eq := strings.Index(rest, "="); eq >= 0 {
				val := strings.TrimSpace(rest[eq+1:])
				val = strings.TrimLeft(val, `"'`)
				if end := strings.IndexAny(val, `"'}`); end > 0 {
					tenant = strings.TrimSpace(val[:end])
				}
			}
		}
	}
	return baseURL, tenant
}
