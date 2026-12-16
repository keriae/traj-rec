package sqlite

import (
	"context"
	"database/sql"
	"fmt"
	"os"
	"path/filepath"

	_ "modernc.org/sqlite" // SQLite driver with FTS5 support.
)

const schemaSQL = `
CREATE TABLE IF NOT EXISTS schema_meta (
	key   TEXT PRIMARY KEY,
	value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
	session_id   TEXT PRIMARY KEY,
	harness      TEXT NOT NULL,
	repo         TEXT NOT NULL DEFAULT '',
	workdir      TEXT NOT NULL DEFAULT '',
	started_at   TEXT NOT NULL,
	last_at      TEXT NOT NULL,
	turn_count   INTEGER NOT NULL DEFAULT 0,
	chunk_count  INTEGER NOT NULL DEFAULT 0,
	first_prompt TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS turns (
	session_id           TEXT NOT NULL,
	seq                  INTEGER NOT NULL,
	source_message_index INTEGER NOT NULL,
	turn_uuid            TEXT NOT NULL,
	parent_uuid          TEXT NOT NULL DEFAULT '',
	ts                   TEXT NOT NULL,
	role                 TEXT NOT NULL,
	harness              TEXT NOT NULL,
	repo                 TEXT NOT NULL DEFAULT '',
	workdir              TEXT NOT NULL DEFAULT '',
	model                TEXT NOT NULL DEFAULT '',
	blocks_json          TEXT NOT NULL,
	PRIMARY KEY (session_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, seq);

CREATE TABLE IF NOT EXISTS chunks (
	id                   TEXT PRIMARY KEY,
	session_id           TEXT NOT NULL,
	turn_uuid            TEXT NOT NULL,
	parent_uuid          TEXT NOT NULL DEFAULT '',
	seq                  INTEGER NOT NULL,
	source_message_index INTEGER NOT NULL,
	block_idx            INTEGER NOT NULL,
	split_idx            INTEGER NOT NULL,
	ts                   TEXT NOT NULL,
	role                 TEXT NOT NULL,
	block_type           TEXT NOT NULL,
	tier                 INTEGER NOT NULL,
	tool_name            TEXT NOT NULL DEFAULT '',
	tool_use_id          TEXT NOT NULL DEFAULT '',
	harness              TEXT NOT NULL,
	repo                 TEXT NOT NULL DEFAULT '',
	workdir              TEXT NOT NULL DEFAULT '',
	model                TEXT NOT NULL DEFAULT '',
	is_error             INTEGER NOT NULL DEFAULT 0,
	text                 TEXT NOT NULL,
	vector               BLOB
);

CREATE INDEX IF NOT EXISTS idx_chunks_session_seq ON chunks(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_chunks_tier_vec ON chunks(tier) WHERE vector IS NULL;
CREATE INDEX IF NOT EXISTS idx_chunks_facets ON chunks(block_type, role, harness, repo, ts);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
	tokens,
	chunk_id UNINDEXED
);
`

// Open initializes a pure-Go SQLite database in WAL mode and runs idempotent schema migrations.
func Open(ctx context.Context, dbPath string) (*sql.DB, error) {
	if dbPath != ":memory:" {
		dir := filepath.Dir(dbPath)
		if dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return nil, fmt.Errorf("creating db directory %s: %w", dir, err)
			}
		}
	}

	dsn := dbPath
	if dbPath != ":memory:" {
		dsn = fmt.Sprintf("file:%s?_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)&_pragma=busy_timeout(15000)&_pragma=cache_size(-65536)", dbPath)
	}
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("opening sqlite db %s: %w", dbPath, err)
	}
	// SQLite handles concurrent reads well in WAL mode, while serializing writes cleanly.
	db.SetMaxOpenConns(8)
	db.SetMaxIdleConns(4)

	if err := db.PingContext(ctx); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("pinging sqlite db: %w", err)
	}
	if _, err := db.ExecContext(ctx, schemaSQL); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("applying sqlite schema migrations: %w", err)
	}
	return db, nil
}
