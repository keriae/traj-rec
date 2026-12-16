package sqlite

import (
	"container/list"
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/repositories"
)

const defaultMaxCachedSessions = 256

type turnCacheEntry struct {
	sid   string
	turns []entities.Turn
}

// TrajectoryRepositoryImpl is the SQLite FTS5 + Exact Cosine Vector implementation
// of the domain TrajectoryRepository port.
type TrajectoryRepositoryImpl struct {
	db             *sql.DB
	vecs           vectorCache
	hasVecMu       sync.RWMutex
	hasVecKnown    bool
	hasVecVal      bool
	turnsMu        sync.Mutex
	turns          map[string]*list.Element // bounded LRU cache invalidated on SaveSession
	turnsOrder     *list.List
	maxCachedSessi int
}

// NewTrajectoryRepository constructs a SQLite-backed TrajectoryRepository.
func NewTrajectoryRepository(db *sql.DB) repositories.TrajectoryRepository {
	return &TrajectoryRepositoryImpl{
		db:             db,
		turns:          make(map[string]*list.Element),
		turnsOrder:     list.New(),
		maxCachedSessi: defaultMaxCachedSessions,
	}
}

// SaveSession persists a ValidatedSession, its Turns, and its ValidatedChunks idempotently.
func (r *TrajectoryRepositoryImpl) SaveSession(ctx context.Context, vs *entities.ValidatedSession) (int, error) {
	if vs == nil || !vs.IsValid() {
		return 0, fmt.Errorf("%w: session must be validated before persistence", entities.ErrValidation)
	}

	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, fmt.Errorf("beginning save session tx: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	_, err = tx.ExecContext(ctx, `
		INSERT INTO sessions (session_id, harness, repo, workdir, started_at, last_at, turn_count, chunk_count, first_prompt)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(session_id) DO UPDATE SET
			harness = excluded.harness,
			repo = excluded.repo,
			workdir = excluded.workdir,
			started_at = MIN(sessions.started_at, excluded.started_at),
			last_at = MAX(sessions.last_at, excluded.last_at),
			turn_count = MAX(sessions.turn_count, excluded.turn_count),
			chunk_count = MAX(sessions.chunk_count, excluded.chunk_count),
			first_prompt = CASE WHEN sessions.first_prompt = '' THEN excluded.first_prompt ELSE sessions.first_prompt END
	`, vs.ID, vs.Harness, vs.Repo, vs.Workdir,
		vs.StartedAt.UTC().Format(time.RFC3339Nano),
		vs.LastAt.UTC().Format(time.RFC3339Nano),
		len(vs.Turns), len(vs.Chunks), vs.FirstPrompt)
	if err != nil {
		return 0, fmt.Errorf("upserting session %s: %w", vs.ID, err)
	}

	turnStmt, err := tx.PrepareContext(ctx, `
		INSERT OR IGNORE INTO turns
			(session_id, seq, source_message_index, turn_uuid, parent_uuid, ts, role, harness, repo, workdir, model, blocks_json)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`)
	if err != nil {
		return 0, fmt.Errorf("preparing turn insert: %w", err)
	}
	defer func() { _ = turnStmt.Close() }()

	for _, t := range vs.Turns {
		bjson, err := json.Marshal(t.Blocks)
		if err != nil {
			return 0, fmt.Errorf("marshaling blocks for %s seq %d: %w", vs.ID, t.Seq, err)
		}
		if _, err := turnStmt.ExecContext(ctx,
			t.SessionID, t.Seq, t.SourceMessageIndex, t.TurnUUID, t.ParentUUID,
			t.Timestamp.UTC().Format(time.RFC3339Nano), string(t.Role),
			t.Harness, t.Repo, t.Workdir, t.Model, string(bjson),
		); err != nil {
			return 0, fmt.Errorf("inserting turn %s seq %d: %w", vs.ID, t.Seq, err)
		}
	}

	chunkStmt, err := tx.PrepareContext(ctx, `
		INSERT OR IGNORE INTO chunks
			(id, session_id, turn_uuid, parent_uuid, seq, source_message_index, block_idx, split_idx,
			 ts, role, block_type, tier, tool_name, tool_use_id, harness, repo, workdir, model, is_error, text, vector)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`)
	if err != nil {
		return 0, fmt.Errorf("preparing chunk insert: %w", err)
	}
	defer func() { _ = chunkStmt.Close() }()

	ftsStmt, err := tx.PrepareContext(ctx, `INSERT INTO chunks_fts (tokens, chunk_id) VALUES (?, ?)`)
	if err != nil {
		return 0, fmt.Errorf("preparing fts insert: %w", err)
	}
	defer func() { _ = ftsStmt.Close() }()

	inserted := 0
	for _, vc := range vs.Chunks {
		var vecBlob []byte
		if len(vc.Vector) > 0 {
			vecBlob = encodeFloat32s(normalizeCopy(vc.Vector, 0))
		}
		isErr := 0
		if vc.IsError {
			isErr = 1
		}
		res, err := chunkStmt.ExecContext(ctx,
			vc.ID.String(), vc.SessionID, vc.TurnUUID, vc.ParentUUID,
			vc.Seq, vc.SourceMessageIndex, vc.BlockIdx, vc.SplitIdx,
			vc.Timestamp.UTC().Format(time.RFC3339Nano), string(vc.Role),
			string(vc.BlockType), int(vc.Tier), vc.ToolName, vc.ToolUseID,
			vc.Harness, vc.Repo, vc.Workdir, vc.Model, isErr, vc.Text, vecBlob,
		)
		if err != nil {
			return 0, fmt.Errorf("inserting chunk %s: %w", vc.ID, err)
		}
		affected, _ := res.RowsAffected()
		if affected > 0 {
			inserted++
			if _, err := ftsStmt.ExecContext(ctx, TokenizeForIndex(vc.Text), vc.ID.String()); err != nil {
				return 0, fmt.Errorf("indexing fts chunk %s: %w", vc.ID, err)
			}
		}
	}

	if err := tx.Commit(); err != nil {
		return 0, fmt.Errorf("committing session %s: %w", vs.ID, err)
	}
	if inserted > 0 {
		r.vecs.invalidate()
		r.hasVecMu.Lock()
		r.hasVecKnown = false
		r.hasVecMu.Unlock()
		r.turnsMu.Lock()
		if elem, ok := r.turns[vs.ID]; ok {
			r.turnsOrder.Remove(elem)
			delete(r.turns, vs.ID)
		}
		r.turnsMu.Unlock()
	}
	return inserted, nil
}

// ListUnembeddedChunks returns pending chunks ordered by strict tier priority (L1 -> L2 -> L3).
func (r *TrajectoryRepositoryImpl) ListUnembeddedChunks(ctx context.Context, maxTier entities.Tier, limit int) ([]entities.Chunk, error) {
	if limit <= 0 {
		limit = 256
	}
	rows, err := r.db.QueryContext(ctx, `
		SELECT id, session_id, turn_uuid, parent_uuid, seq, source_message_index, block_idx, split_idx,
		       ts, role, block_type, tier, tool_name, tool_use_id, harness, repo, workdir, model, is_error, text
		FROM chunks
		WHERE vector IS NULL AND tier <= ?
		ORDER BY tier ASC, session_id ASC, seq ASC, block_idx ASC, split_idx ASC
		LIMIT ?
	`, int(maxTier), limit)
	if err != nil {
		return nil, fmt.Errorf("querying unembedded chunks: %w", err)
	}
	defer func() { _ = rows.Close() }()

	var out []entities.Chunk
	for rows.Next() {
		ch, err := scanChunkRow(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, ch)
	}
	return out, rows.Err()
}

// SaveEmbeddings writes L2-normalized float32 vectors back to chunks in a single transaction.
func (r *TrajectoryRepositoryImpl) SaveEmbeddings(ctx context.Context, model string, vectors map[entities.ChunkID][]float32) error {
	if len(vectors) == 0 {
		return nil
	}
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("beginning save embeddings tx: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	stmt, err := tx.PrepareContext(ctx, `UPDATE chunks SET vector = ? WHERE id = ?`)
	if err != nil {
		return fmt.Errorf("preparing vector update: %w", err)
	}
	defer func() { _ = stmt.Close() }()

	dim := 0
	for id, v := range vectors {
		norm := normalizeCopy(v, 0)
		if len(norm) == 0 {
			continue
		}
		if dim == 0 {
			dim = len(norm)
		}
		if _, err := stmt.ExecContext(ctx, encodeFloat32s(norm), id.String()); err != nil {
			return fmt.Errorf("updating vector for %s: %w", id, err)
		}
	}

	if model != "" {
		_, _ = tx.ExecContext(ctx, `INSERT INTO schema_meta(key, value) VALUES('embedding_model', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value`, model)
	}
	if dim > 0 {
		_, _ = tx.ExecContext(ctx, `INSERT INTO schema_meta(key, value) VALUES('embedding_dim', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value`, fmt.Sprintf("%d", dim))
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("committing embeddings: %w", err)
	}
	r.vecs.invalidate()
	r.hasVecMu.Lock()
	r.hasVecKnown = true
	r.hasVecVal = true
	r.hasVecMu.Unlock()
	return nil
}

// SearchBM25 runs SQLite FTS5 Okapi BM25 lexical retrieval with facet filters.
func (r *TrajectoryRepositoryImpl) SearchBM25(
	ctx context.Context,
	query string,
	filter entities.RecallFilter,
	limit int,
) ([]entities.ScoredChunk, error) {
	var ftsQuery string
	if filter.DisableStopwordFilter {
		ftsQuery = BuildFTSQueryRaw(query)
	} else {
		ftsQuery = BuildFTSQuery(query)
	}
	if ftsQuery == "" || limit <= 0 {
		return nil, nil
	}

	whereSQL, args := buildChunkFilterSQL("c", filter)
	// Bound the FTS5 scan with a top-N subquery BEFORE joining chunks so SQLite
	// uses FTS5's internal BM25 top-N heap instead of joining tens of thousands of rows.
	ftsLimit := limit
	if whereSQL != "" {
		ftsLimit = limit * 16
		if ftsLimit < 512 {
			ftsLimit = 512
		}
		if ftsLimit > 2048 {
			ftsLimit = 2048
		}
	}
	allArgs := append([]any{ftsQuery, ftsLimit}, args...)
	allArgs = append(allArgs, limit)

	sqlStr := fmt.Sprintf(`
		WITH fts AS (
			SELECT chunk_id, -bm25(chunks_fts) AS score
			FROM chunks_fts
			WHERE chunks_fts MATCH ?
			ORDER BY bm25(chunks_fts) ASC
			LIMIT ?
		)
		SELECT c.id, c.session_id, c.turn_uuid, c.parent_uuid, c.seq, c.source_message_index,
		       c.block_idx, c.split_idx, c.ts, c.role, c.block_type, c.tier, c.tool_name,
		       c.tool_use_id, c.harness, c.repo, c.workdir, c.model, c.is_error, c.text,
		       fts.score
		FROM fts
		JOIN chunks c ON c.id = fts.chunk_id
		WHERE 1=1 %s
		ORDER BY fts.score DESC
		LIMIT ?
	`, whereSQL)

	rows, err := r.db.QueryContext(ctx, sqlStr, allArgs...)
	if err != nil {
		return nil, fmt.Errorf("executing bm25 search: %w", err)
	}
	defer func() { _ = rows.Close() }()

	var out []entities.ScoredChunk
	for rows.Next() {
		ch, score, err := scanScoredChunkRow(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, entities.ScoredChunk{Chunk: ch, Score: score})
	}
	return out, rows.Err()
}

// SearchVector runs parallel exact cosine similarity over all embedded chunks.
func (r *TrajectoryRepositoryImpl) SearchVector(
	ctx context.Context,
	queryVec []float32,
	filter entities.RecallFilter,
	limit int,
) ([]entities.ScoredChunk, error) {
	if len(queryVec) == 0 || limit <= 0 {
		return nil, nil
	}
	if err := r.ensureVectorsLoaded(ctx); err != nil {
		return nil, err
	}
	hits := r.vecs.search(queryVec, filter, limit)
	if len(hits) == 0 {
		return nil, nil
	}

	ids := make([]any, len(hits))
	placeholders := make([]string, len(hits))
	scoreByID := make(map[entities.ChunkID]float64, len(hits))
	for i, h := range hits {
		ids[i] = h.id.String()
		placeholders[i] = "?"
		scoreByID[h.id] = h.score
	}

	sqlStr := fmt.Sprintf(`
		SELECT id, session_id, turn_uuid, parent_uuid, seq, source_message_index, block_idx, split_idx,
		       ts, role, block_type, tier, tool_name, tool_use_id, harness, repo, workdir, model, is_error, text
		FROM chunks
		WHERE id IN (%s)
	`, strings.Join(placeholders, ","))

	rows, err := r.db.QueryContext(ctx, sqlStr, ids...)
	if err != nil {
		return nil, fmt.Errorf("hydrating vector hits: %w", err)
	}
	defer func() { _ = rows.Close() }()

	byID := make(map[entities.ChunkID]entities.Chunk, len(hits))
	for rows.Next() {
		ch, err := scanChunkRow(rows)
		if err != nil {
			return nil, err
		}
		byID[ch.ID] = ch
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	out := make([]entities.ScoredChunk, 0, len(hits))
	for _, h := range hits {
		if ch, ok := byID[h.id]; ok {
			out = append(out, entities.ScoredChunk{Chunk: ch, Score: scoreByID[h.id]})
		}
	}
	return out, nil
}

func (r *TrajectoryRepositoryImpl) ensureVectorsLoaded(ctx context.Context) error {
	r.vecs.mu.RLock()
	if r.vecs.loaded {
		r.vecs.mu.RUnlock()
		return nil
	}
	r.vecs.mu.RUnlock()

	r.vecs.mu.Lock()
	defer r.vecs.mu.Unlock()
	if r.vecs.loaded {
		return nil
	}

	rows, err := r.db.QueryContext(ctx, `
		SELECT id, block_type, role, harness, repo, ts, vector
		FROM chunks
		WHERE vector IS NOT NULL
	`)
	if err != nil {
		return fmt.Errorf("loading vectors into cache: %w", err)
	}
	defer func() { _ = rows.Close() }()

	var entries []vecEntry
	hasBT := make(map[entities.BlockType]bool, 4)
	dim := 0
	for rows.Next() {
		var (
			id, bt, role, harness, repo, tsStr string
			blob                               []byte
		)
		if err := rows.Scan(&id, &bt, &role, &harness, &repo, &tsStr, &blob); err != nil {
			return err
		}
		vec := decodeFloat32s(blob)
		if len(vec) == 0 {
			continue
		}
		if dim == 0 {
			dim = len(vec)
		}
		ts, _ := time.Parse(time.RFC3339Nano, tsStr)
		btype := entities.BlockType(bt)
		hasBT[btype] = true
		entries = append(entries, vecEntry{
			chunkID:   entities.ChunkID(id),
			blockType: btype,
			role:      entities.Role(role),
			harness:   harness,
			repo:      repo,
			ts:        ts,
			vec:       vec,
		})
	}
	if err := rows.Err(); err != nil {
		return err
	}
	r.vecs.entries = entries
	r.vecs.hasBlockType = hasBT
	r.vecs.dim = dim
	r.vecs.loaded = true
	return nil
}

// HasVectors checks cheaply (O(1) cached after first lookup) whether any chunk has a vector,
// avoiding expensive full-table Stats() scans on every recall query.
func (r *TrajectoryRepositoryImpl) HasVectors(ctx context.Context) (bool, error) {
	r.hasVecMu.RLock()
	if r.hasVecKnown {
		v := r.hasVecVal
		r.hasVecMu.RUnlock()
		return v, nil
	}
	r.hasVecMu.RUnlock()

	var exists int
	err := r.db.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM chunks WHERE vector IS NOT NULL LIMIT 1)`).Scan(&exists)
	if err != nil {
		return false, err
	}
	val := exists != 0
	r.hasVecMu.Lock()
	r.hasVecKnown = true
	r.hasVecVal = val
	r.hasVecMu.Unlock()
	return val, nil
}

// GetSessionTurns loads turns for one session within optional [fromSeq, toSeq] bounds.
func (r *TrajectoryRepositoryImpl) GetSessionTurns(
	ctx context.Context,
	sessionID string,
	fromSeq, toSeq *int,
) ([]entities.Turn, int, error) {
	var total int
	err := r.db.QueryRowContext(ctx, `SELECT turn_count FROM sessions WHERE session_id = ?`, sessionID).Scan(&total)
	if err == sql.ErrNoRows {
		return nil, 0, fmt.Errorf("%w: %s", entities.ErrSessionNotFound, sessionID)
	}
	if err != nil {
		return nil, 0, err
	}

	var conds []string
	args := []any{sessionID}
	if fromSeq != nil {
		conds = append(conds, "seq >= ?")
		args = append(args, *fromSeq)
	}
	if toSeq != nil {
		conds = append(conds, "seq <= ?")
		args = append(args, *toSeq)
	}
	extra := ""
	if len(conds) > 0 {
		extra = " AND " + strings.Join(conds, " AND ")
	}

	rows, err := r.db.QueryContext(ctx, fmt.Sprintf(`
		SELECT session_id, seq, source_message_index, turn_uuid, parent_uuid, ts, role, harness, repo, workdir, model, blocks_json
		FROM turns
		WHERE session_id = ? %s
		ORDER BY seq ASC
	`, extra), args...)
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = rows.Close() }()

	var out []entities.Turn
	for rows.Next() {
		t, err := scanTurnRow(rows)
		if err != nil {
			return nil, 0, err
		}
		out = append(out, t)
	}
	return out, total, rows.Err()
}

// GetTurnsBySessions batch-loads turns for a set of session IDs using a bounded LRU cache.
func (r *TrajectoryRepositoryImpl) GetTurnsBySessions(ctx context.Context, sessionIDs []string) (map[string][]entities.Turn, error) {
	out := make(map[string][]entities.Turn, len(sessionIDs))
	if len(sessionIDs) == 0 {
		return out, nil
	}

	var missing []string
	r.turnsMu.Lock()
	for _, sid := range sessionIDs {
		if elem, ok := r.turns[sid]; ok {
			r.turnsOrder.MoveToFront(elem)
			out[sid] = elem.Value.(turnCacheEntry).turns
		} else {
			missing = append(missing, sid)
		}
	}
	r.turnsMu.Unlock()

	if len(missing) == 0 {
		return out, nil
	}

	loaded := make(map[string][]entities.Turn, len(missing))
	for start := 0; start < len(missing); start += 200 {
		end := start + 200
		if end > len(missing) {
			end = len(missing)
		}
		batch := missing[start:end]
		placeholders := make([]string, len(batch))
		args := make([]any, len(batch))
		for i, sid := range batch {
			placeholders[i] = "?"
			args[i] = sid
		}
		rows, err := r.db.QueryContext(ctx, fmt.Sprintf(`
			SELECT session_id, seq, source_message_index, turn_uuid, parent_uuid, ts, role, harness, repo, workdir, model, blocks_json
			FROM turns
			WHERE session_id IN (%s)
			ORDER BY session_id ASC, seq ASC
		`, strings.Join(placeholders, ",")), args...)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			t, err := scanTurnRow(rows)
			if err != nil {
				_ = rows.Close()
				return nil, err
			}
			// Trim oversized non-prose tool_result payloads in the in-memory frame cache
			// at a valid UTF-8 rune boundary to keep RSS strictly bounded without splitting multi-byte chars.
			for bi := range t.Blocks {
				if t.Blocks[bi].BlockType == entities.BlockTypeToolResult && len(t.Blocks[bi].Text) > 2048 {
					t.Blocks[bi].Text = truncateUTF8Bytes(t.Blocks[bi].Text, 2048)
				}
			}
			loaded[t.SessionID] = append(loaded[t.SessionID], t)
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return nil, err
		}
		_ = rows.Close()
	}

	r.turnsMu.Lock()
	for _, sid := range missing {
		ts := loaded[sid]
		if existing, ok := r.turns[sid]; ok {
			r.turnsOrder.MoveToFront(existing)
			existing.Value = turnCacheEntry{sid: sid, turns: ts}
		} else {
			elem := r.turnsOrder.PushFront(turnCacheEntry{sid: sid, turns: ts})
			r.turns[sid] = elem
			for r.turnsOrder.Len() > r.maxCachedSessi {
				back := r.turnsOrder.Back()
				if back == nil {
					break
				}
				r.turnsOrder.Remove(back)
				delete(r.turns, back.Value.(turnCacheEntry).sid)
			}
		}
		out[sid] = ts
	}
	r.turnsMu.Unlock()
	return out, nil
}

// ListSessions returns session summaries ordered by started_at ascending.
func (r *TrajectoryRepositoryImpl) ListSessions(
	ctx context.Context,
	filter entities.RecallFilter,
	limit, offset int,
) ([]entities.SessionSummary, int, error) {
	var conds []string
	var args []any
	if filter.Harness != "" {
		if filter.Harness == "claude" || filter.Harness == "claude_code" {
			conds = append(conds, "harness IN ('claude', 'claude_code')")
		} else {
			conds = append(conds, "harness = ?")
			args = append(args, filter.Harness)
		}
	}
	if filter.Repo != "" {
		conds = append(conds, "repo = ?")
		args = append(args, filter.Repo)
	}
	if filter.Since != nil {
		conds = append(conds, "started_at >= ?")
		args = append(args, filter.Since.UTC().Format(time.RFC3339Nano))
	}
	if filter.Until != nil {
		conds = append(conds, "started_at <= ?")
		args = append(args, filter.Until.UTC().Format(time.RFC3339Nano))
	}
	where := ""
	if len(conds) > 0 {
		where = "WHERE " + strings.Join(conds, " AND ")
	}

	var total int
	if err := r.db.QueryRowContext(ctx, fmt.Sprintf(`SELECT COUNT(*) FROM sessions %s`, where), args...).Scan(&total); err != nil {
		return nil, 0, err
	}

	qArgs := append(append([]any{}, args...), limit, offset)
	rows, err := r.db.QueryContext(ctx, fmt.Sprintf(`
		SELECT session_id, harness, repo, workdir, started_at, last_at, turn_count, chunk_count, first_prompt
		FROM sessions %s
		ORDER BY started_at DESC
		LIMIT ? OFFSET ?
	`, where), qArgs...)
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = rows.Close() }()

	var out []entities.SessionSummary
	for rows.Next() {
		var (
			s                 entities.SessionSummary
			startStr, lastStr string
		)
		if err := rows.Scan(&s.SessionID, &s.Harness, &s.Repo, &s.Workdir, &startStr, &lastStr, &s.TurnCount, &s.ChunkCount, &s.FirstPrompt); err != nil {
			return nil, 0, err
		}
		s.StartedAt, _ = time.Parse(time.RFC3339Nano, startStr)
		s.LastAt, _ = time.Parse(time.RFC3339Nano, lastStr)
		out = append(out, s)
	}
	return out, total, rows.Err()
}

// ScanLiteral scans every block of sessionID for an exact literal substring (never regex).
func (r *TrajectoryRepositoryImpl) ScanLiteral(
	ctx context.Context,
	sessionID, needle string,
	ignoreCase bool,
	fromSeq, toSeq *int,
	contextChars int,
) ([]entities.ScanMatch, error) {
	turns, _, err := r.GetSessionTurns(ctx, sessionID, fromSeq, toSeq)
	if err != nil {
		return nil, err
	}
	searchNeedle := needle
	if ignoreCase {
		searchNeedle = strings.ToLower(needle)
	}
	var matches []entities.ScanMatch
	for _, t := range turns {
		for _, b := range t.Blocks {
			haystack := b.Text
			cmp := haystack
			if ignoreCase {
				cmp = strings.ToLower(haystack)
			}
			idx := strings.Index(cmp, searchNeedle)
			if idx < 0 {
				continue
			}
			runes := []rune(haystack)
			runeOff := len([]rune(haystack[:idx]))
			lo := runeOff - contextChars
			if lo < 0 {
				lo = 0
			}
			hi := runeOff + len([]rune(needle)) + contextChars
			if hi > len(runes) {
				hi = len(runes)
			}
			matches = append(matches, entities.ScanMatch{
				SessionID:          sessionID,
				Seq:                t.Seq,
				SourceMessageIndex: t.SourceMessageIndex,
				TurnUUID:           t.TurnUUID,
				Timestamp:          t.Timestamp,
				BlockType:          b.BlockType,
				Offset:             idx,
				Excerpt:            string(runes[lo:hi]),
			})
			if len(matches) >= 200 {
				return matches, nil
			}
		}
	}
	return matches, nil
}

// Stats returns aggregate counts for sessions, turns, chunks, and embeddings.
func (r *TrajectoryRepositoryImpl) Stats(ctx context.Context) (repositories.CorpusStats, error) {
	stats := repositories.CorpusStats{
		TierCounts: make(map[entities.Tier]int),
	}
	_ = r.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM sessions`).Scan(&stats.SessionCount)
	_ = r.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM turns`).Scan(&stats.TurnCount)
	_ = r.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM chunks`).Scan(&stats.ChunkCount)
	_ = r.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM chunks WHERE vector IS NOT NULL`).Scan(&stats.EmbeddedChunkCount)
	_ = r.db.QueryRowContext(ctx, `SELECT value FROM schema_meta WHERE key = 'embedding_model'`).Scan(&stats.EmbeddingModel)
	var dimStr string
	if err := r.db.QueryRowContext(ctx, `SELECT value FROM schema_meta WHERE key = 'embedding_dim'`).Scan(&dimStr); err == nil {
		_, _ = fmt.Sscanf(dimStr, "%d", &stats.EmbeddingDim)
	}

	rows, err := r.db.QueryContext(ctx, `SELECT tier, COUNT(*) FROM chunks GROUP BY tier`)
	if err == nil {
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var tier, cnt int
			if rows.Scan(&tier, &cnt) == nil {
				stats.TierCounts[entities.Tier(tier)] = cnt
			}
		}
	}
	return stats, nil
}

func buildChunkFilterSQL(alias string, f entities.RecallFilter) (string, []any) {
	var conds []string
	var args []any
	if f.BlockType != nil {
		conds = append(conds, alias+".block_type = ?")
		args = append(args, string(*f.BlockType))
	}
	if f.Role != nil {
		conds = append(conds, alias+".role = ?")
		args = append(args, string(*f.Role))
	}
	if f.Harness != "" {
		if f.Harness == "claude" || f.Harness == "claude_code" {
			conds = append(conds, alias+".harness IN ('claude', 'claude_code')")
		} else {
			conds = append(conds, alias+".harness = ?")
			args = append(args, f.Harness)
		}
	}
	if f.Repo != "" {
		conds = append(conds, alias+".repo = ?")
		args = append(args, f.Repo)
	}
	if f.Since != nil {
		conds = append(conds, alias+".ts >= ?")
		args = append(args, f.Since.UTC().Format(time.RFC3339Nano))
	}
	if f.Until != nil {
		conds = append(conds, alias+".ts <= ?")
		args = append(args, f.Until.UTC().Format(time.RFC3339Nano))
	}
	if len(conds) == 0 {
		return "", nil
	}
	return " AND " + strings.Join(conds, " AND "), args
}

func scanChunkRow(rows *sql.Rows) (entities.Chunk, error) {
	var (
		ch                  entities.Chunk
		id, tsStr, role, bt string
		tier, isErr         int
	)
	err := rows.Scan(
		&id, &ch.SessionID, &ch.TurnUUID, &ch.ParentUUID,
		&ch.Seq, &ch.SourceMessageIndex, &ch.BlockIdx, &ch.SplitIdx,
		&tsStr, &role, &bt, &tier, &ch.ToolName, &ch.ToolUseID,
		&ch.Harness, &ch.Repo, &ch.Workdir, &ch.Model, &isErr, &ch.Text,
	)
	if err != nil {
		return ch, err
	}
	ch.ID = entities.ChunkID(id)
	ch.Timestamp, _ = time.Parse(time.RFC3339Nano, tsStr)
	ch.Role = entities.Role(role)
	ch.BlockType = entities.BlockType(bt)
	ch.Tier = entities.Tier(tier)
	ch.IsError = isErr != 0
	return ch, nil
}

func scanScoredChunkRow(rows *sql.Rows) (entities.Chunk, float64, error) {
	var (
		ch                  entities.Chunk
		id, tsStr, role, bt string
		tier, isErr         int
		score               float64
	)
	err := rows.Scan(
		&id, &ch.SessionID, &ch.TurnUUID, &ch.ParentUUID,
		&ch.Seq, &ch.SourceMessageIndex, &ch.BlockIdx, &ch.SplitIdx,
		&tsStr, &role, &bt, &tier, &ch.ToolName, &ch.ToolUseID,
		&ch.Harness, &ch.Repo, &ch.Workdir, &ch.Model, &isErr, &ch.Text,
		&score,
	)
	if err != nil {
		return ch, 0, err
	}
	ch.ID = entities.ChunkID(id)
	ch.Timestamp, _ = time.Parse(time.RFC3339Nano, tsStr)
	ch.Role = entities.Role(role)
	ch.BlockType = entities.BlockType(bt)
	ch.Tier = entities.Tier(tier)
	ch.IsError = isErr != 0
	return ch, score, nil
}

func scanTurnRow(rows *sql.Rows) (entities.Turn, error) {
	var (
		t                  entities.Turn
		tsStr, role, bjson string
	)
	err := rows.Scan(
		&t.SessionID, &t.Seq, &t.SourceMessageIndex, &t.TurnUUID, &t.ParentUUID,
		&tsStr, &role, &t.Harness, &t.Repo, &t.Workdir, &t.Model, &bjson,
	)
	if err != nil {
		return t, err
	}
	t.Timestamp, _ = time.Parse(time.RFC3339Nano, tsStr)
	t.Role = entities.Role(role)
	_ = json.Unmarshal([]byte(bjson), &t.Blocks)
	return t, nil
}

// truncateUTF8Bytes trims s to at most maxBytes without splitting a multi-byte UTF-8 rune.
func truncateUTF8Bytes(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}
