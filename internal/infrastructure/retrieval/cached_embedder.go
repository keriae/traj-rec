package retrieval

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/keriae/traj-rec/internal/domain/repositories"
)

// CachedEmbedder wraps an Embedder with a persistent JSONL query-vector cache keyed by
// (modelID, trimmedQuery). This eliminates remote FP16 batch nondeterminism across controlled
// ablations and avoids repeated /v1/embeddings calls for identical benchmark queries.
type CachedEmbedder struct {
	inner repositories.Embedder
	path  string
	mu    sync.RWMutex
	cache map[string][]float32
}

type embedCacheEntry struct {
	Key string    `json:"k"`
	Vec []float32 `json:"v"`
}

// NewCachedEmbedder loads any existing cache entries from path and wraps inner.
func NewCachedEmbedder(inner repositories.Embedder, path string) *CachedEmbedder {
	c := &CachedEmbedder{
		inner: inner,
		path:  path,
		cache: make(map[string][]float32),
	}
	if f, err := os.Open(path); err == nil {
		defer func() { _ = f.Close() }()
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
		for sc.Scan() {
			var e embedCacheEntry
			if json.Unmarshal(sc.Bytes(), &e) == nil && e.Key != "" && len(e.Vec) > 0 {
				c.cache[e.Key] = e.Vec
			}
		}
	}
	return c
}

func (c *CachedEmbedder) ModelID() string {
	return c.inner.ModelID()
}

func (c *CachedEmbedder) EmbedPassages(ctx context.Context, texts []string) ([][]float32, error) {
	return c.inner.EmbedPassages(ctx, texts)
}

func (c *CachedEmbedder) EmbedQuery(ctx context.Context, query string) ([]float32, error) {
	q := strings.TrimSpace(query)
	if q == "" {
		return nil, nil
	}
	key := c.inner.ModelID() + "\x00" + q
	c.mu.RLock()
	if v, ok := c.cache[key]; ok {
		c.mu.RUnlock()
		return v, nil
	}
	c.mu.RUnlock()

	v, err := c.inner.EmbedQuery(ctx, q)
	if err != nil || len(v) == 0 {
		return v, err
	}

	c.mu.Lock()
	if _, exists := c.cache[key]; !exists {
		c.cache[key] = v
		if dir := filepath.Dir(c.path); dir != "" && dir != "." {
			_ = os.MkdirAll(dir, 0o755)
		}
		if f, oerr := os.OpenFile(c.path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); oerr == nil {
			if b, merr := json.Marshal(embedCacheEntry{Key: key, Vec: v}); merr == nil {
				_, _ = f.Write(b)
				_, _ = f.WriteString("\n")
			}
			_ = f.Close()
		}
	}
	c.mu.Unlock()
	return v, nil
}
