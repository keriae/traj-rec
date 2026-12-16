package sqlite

import (
	"container/heap"
	"encoding/binary"
	"math"
	"runtime"
	"sort"
	"sync"
	"time"

	"github.com/keriae/traj-rec/internal/domain/entities"
)

type vecEntry struct {
	chunkID   entities.ChunkID
	blockType entities.BlockType
	role      entities.Role
	harness   string
	repo      string
	ts        time.Time
	vec       []float32 // L2-normalized
}

type scoredEntry struct {
	id    entities.ChunkID
	score float64
}

// minScoreHeap maintains a fixed-size Top-K candidate set in O(N log K) time
// with deterministic chunkID tie-breaking (lowest score or highest ID at root).
type minScoreHeap []scoredEntry

func (h minScoreHeap) Len() int { return len(h) }
func (h minScoreHeap) Less(i, j int) bool {
	if h[i].score != h[j].score {
		return h[i].score < h[j].score
	}
	return h[i].id > h[j].id
}
func (h minScoreHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *minScoreHeap) Push(x any)   { *h = append(*h, x.(scoredEntry)) }
func (h *minScoreHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}

// vectorCache holds an in-memory exact cosine index over all embedded chunks.
// Uses O(N log K) per-worker bounded min-heaps and block-type presence masks so
// unembedded tiers (e.g. L2 tool_use, L3 tool_result) short-circuit in O(1).
type vectorCache struct {
	mu           sync.RWMutex
	loaded       bool
	dim          int
	entries      []vecEntry
	hasBlockType map[entities.BlockType]bool
}

func (vc *vectorCache) invalidate() {
	vc.mu.Lock()
	vc.loaded = false
	vc.entries = nil
	vc.hasBlockType = nil
	vc.dim = 0
	vc.mu.Unlock()
}

func (vc *vectorCache) search(queryVec []float32, filter entities.RecallFilter, limit int) []struct {
	id    entities.ChunkID
	score float64
} {
	vc.mu.RLock()
	entries := vc.entries
	dim := vc.dim
	hasBT := vc.hasBlockType
	vc.mu.RUnlock()

	if len(entries) == 0 || len(queryVec) == 0 || limit <= 0 {
		return nil
	}
	// Short-circuit O(1) when the requested BlockType has zero embedded chunks (e.g., L2/L3).
	if filter.BlockType != nil && hasBT != nil && !hasBT[*filter.BlockType] {
		return nil
	}
	effDim := dim
	if filter.VectorDim > 0 && filter.VectorDim < effDim {
		effDim = filter.VectorDim
	}
	q := normalizeCopy(queryVec, effDim)
	if len(q) == 0 {
		return nil
	}
	reNormDoc := effDim < dim

	workers := runtime.GOMAXPROCS(0)
	if workers > 8 {
		workers = 8
	}
	if len(entries) < 2048 || workers < 2 {
		workers = 1
	}

	chunkSize := (len(entries) + workers - 1) / workers
	partials := make([][]scoredEntry, workers)
	var wg sync.WaitGroup

	for w := 0; w < workers; w++ {
		start := w * chunkSize
		if start >= len(entries) {
			break
		}
		end := start + chunkSize
		if end > len(entries) {
			end = len(entries)
		}
		wg.Add(1)
		go func(slot, lo, hi int) {
			defer wg.Done()
			h := make(minScoreHeap, 0, limit+1)
			for i := lo; i < hi; i++ {
				e := &entries[i]
				if !matchesFilter(e, filter) {
					continue
				}
				var s float32
				if reNormDoc {
					s = cosinePrefix(q, e.vec, effDim)
				} else {
					s = dotProduct(q, e.vec)
				}
				cand := scoredEntry{id: e.chunkID, score: float64(s)}
				if len(h) < limit {
					heap.Push(&h, cand)
				} else if cand.score > h[0].score || (cand.score == h[0].score && cand.id < h[0].id) {
					h[0] = cand
					heap.Fix(&h, 0)
				}
			}
			partials[slot] = []scoredEntry(h)
		}(w, start, end)
	}
	wg.Wait()

	merged := make([]scoredEntry, 0, limit*workers)
	for _, p := range partials {
		merged = append(merged, p...)
	}
	sort.Slice(merged, func(i, j int) bool {
		if merged[i].score != merged[j].score {
			return merged[i].score > merged[j].score
		}
		return merged[i].id < merged[j].id
	})
	if len(merged) > limit {
		merged = merged[:limit]
	}

	out := make([]struct {
		id    entities.ChunkID
		score float64
	}, len(merged))
	for i, m := range merged {
		out[i].id = m.id
		out[i].score = m.score
	}
	return out
}

func matchesFilter(e *vecEntry, f entities.RecallFilter) bool {
	if f.BlockType != nil && e.blockType != *f.BlockType {
		return false
	}
	if f.Role != nil && e.role != *f.Role {
		return false
	}
	if f.Harness != "" && !harnessMatches(e.harness, f.Harness) {
		return false
	}
	if f.Repo != "" && e.repo != f.Repo {
		return false
	}
	if f.Since != nil && e.ts.Before(*f.Since) {
		return false
	}
	if f.Until != nil && e.ts.After(*f.Until) {
		return false
	}
	return true
}

func harnessMatches(actual, wanted string) bool {
	if actual == wanted {
		return true
	}
	// Match funes's hardened decision: `claude` matches older `claude_code` rows and vice versa.
	if (wanted == "claude" || wanted == "claude_code") && (actual == "claude" || actual == "claude_code") {
		return true
	}
	return false
}

func cosinePrefix(unitQ, rawDoc []float32, dim int) float32 {
	n := dim
	if len(rawDoc) < n {
		n = len(rawDoc)
	}
	if len(unitQ) < n {
		n = len(unitQ)
	}
	var dot, norm2 float32
	for i := 0; i < n; i++ {
		d := rawDoc[i]
		dot += unitQ[i] * d
		norm2 += d * d
	}
	if norm2 == 0 {
		return 0
	}
	return dot / float32(math.Sqrt(float64(norm2)))
}

func dotProduct(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var sum0, sum1, sum2, sum3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		sum0 += a[i] * b[i]
		sum1 += a[i+1] * b[i+1]
		sum2 += a[i+2] * b[i+2]
		sum3 += a[i+3] * b[i+3]
	}
	sum := (sum0 + sum1) + (sum2 + sum3)
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func normalizeCopy(v []float32, targetDim int) []float32 {
	n := len(v)
	if targetDim > 0 && targetDim < n {
		n = targetDim
	}
	if n == 0 {
		return nil
	}
	var norm2 float64
	for i := 0; i < n; i++ {
		x := float64(v[i])
		norm2 += x * x
	}
	if norm2 == 0 {
		return nil
	}
	inv := float32(1.0 / math.Sqrt(norm2))
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = v[i] * inv
	}
	return out
}

func encodeFloat32s(v []float32) []byte {
	buf := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(f))
	}
	return buf
}

func decodeFloat32s(b []byte) []float32 {
	if len(b) == 0 || len(b)%4 != 0 {
		return nil
	}
	n := len(b) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}
