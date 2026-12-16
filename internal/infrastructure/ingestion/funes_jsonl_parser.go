package ingestion

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/keriae/traj-rec/internal/application/command"
	"github.com/keriae/traj-rec/internal/domain/entities"
)

type rawBlock struct {
	BlockType string `json:"block_type"`
	Text      string `json:"text"`
	ToolName  string `json:"tool_name"`
	ToolUseID string `json:"tool_use_id"`
	IsError   bool   `json:"is_error"`
}

type rawTurn struct {
	Format             int        `json:"format"`
	SessionID          string     `json:"session_id"`
	TurnUUID           string     `json:"turn_uuid"`
	ParentUUID         string     `json:"parent_uuid"`
	Seq                int        `json:"seq"`
	SourceMessageIndex *int       `json:"source_message_index"`
	Timestamp          string     `json:"ts"`
	Role               string     `json:"role"`
	Harness            string     `json:"harness"`
	Repo               string     `json:"repo"`
	Cwd                string     `json:"cwd"`
	Model              string     `json:"model"`
	Blocks             []rawBlock `json:"blocks"`
}

// ParseFunesJSONLFile reads one `.funes.jsonl` file and groups turns by session_id into
// deterministic IngestSessionCommands.
func ParseFunesJSONLFile(path string) ([]*command.IngestSessionCommand, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("opening %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	return ParseFunesJSONL(f, path)
}

// ParseFunesJSONL parses `.funes.jsonl` turns from any io.Reader.
func ParseFunesJSONL(r io.Reader, sourceName string) ([]*command.IngestSessionCommand, error) {
	scanner := bufio.NewScanner(r)
	// Support very large single-line tool outputs up to 32 MiB.
	scanner.Buffer(make([]byte, 64*1024), 32*1024*1024)

	bySession := make(map[string]*command.IngestSessionCommand)
	var sessionOrder []string

	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var rt rawTurn
		if err := json.Unmarshal([]byte(line), &rt); err != nil {
			return nil, fmt.Errorf("%s:%d: invalid json: %w", sourceName, lineNo, err)
		}
		role, err := entities.ParseRole(rt.Role)
		if err != nil {
			return nil, fmt.Errorf("%s:%d: %w", sourceName, lineNo, err)
		}
		ts, err := parseTimestamp(rt.Timestamp)
		if err != nil {
			ts = time.Unix(0, 0).UTC()
		}

		blocks := make([]entities.Block, 0, len(rt.Blocks))
		for _, rb := range rt.Blocks {
			bt, err := entities.ParseBlockType(rb.BlockType)
			if err != nil {
				return nil, fmt.Errorf("%s:%d: %w", sourceName, lineNo, err)
			}
			blocks = append(blocks, entities.Block{
				BlockType: bt,
				Text:      rb.Text,
				ToolName:  rb.ToolName,
				ToolUseID: rb.ToolUseID,
				IsError:   rb.IsError,
			})
		}
		if len(blocks) == 0 {
			continue
		}

		srcIdx := rt.Seq
		if rt.SourceMessageIndex != nil {
			srcIdx = *rt.SourceMessageIndex
		}
		workdir := mungeWorkdir(rt.Cwd)
		turn := entities.Turn{
			SessionID:          rt.SessionID,
			TurnUUID:           rt.TurnUUID,
			ParentUUID:         rt.ParentUUID,
			Seq:                rt.Seq,
			SourceMessageIndex: srcIdx,
			Timestamp:          ts,
			Role:               role,
			Harness:            rt.Harness,
			Repo:               rt.Repo,
			Workdir:            workdir,
			Model:              rt.Model,
			Blocks:             blocks,
		}

		cmd, ok := bySession[rt.SessionID]
		if !ok {
			cmd = &command.IngestSessionCommand{
				SessionID: rt.SessionID,
				Harness:   rt.Harness,
				Repo:      rt.Repo,
				Workdir:   workdir,
			}
			bySession[rt.SessionID] = cmd
			sessionOrder = append(sessionOrder, rt.SessionID)
		}
		cmd.Turns = append(cmd.Turns, turn)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("reading %s: %w", sourceName, err)
	}

	out := make([]*command.IngestSessionCommand, 0, len(sessionOrder))
	for _, sid := range sessionOrder {
		cmd := bySession[sid]
		sort.SliceStable(cmd.Turns, func(i, j int) bool {
			return cmd.Turns[i].Seq < cmd.Turns[j].Seq
		})
		out = append(out, cmd)
	}
	return out, nil
}

// DiscoverTurnsFiles walks a path (single file or directory) and returns all `.funes.jsonl` files in sorted order.
func DiscoverTurnsFiles(root string) ([]string, error) {
	info, err := os.Stat(root)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return []string{root}, nil
	}
	var files []string
	err = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.IsDir() && strings.HasSuffix(d.Name(), ".funes.jsonl") {
			files = append(files, p)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(files)
	return files, nil
}

func parseTimestamp(raw string) (time.Time, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return time.Unix(0, 0).UTC(), nil
	}
	if t, err := time.Parse(time.RFC3339Nano, raw); err == nil {
		return t.UTC(), nil
	}
	return time.Parse(time.RFC3339, raw)
}

func mungeWorkdir(cwd string) string {
	cwd = strings.TrimSpace(cwd)
	if cwd == "" {
		return ""
	}
	return strings.ReplaceAll(cwd, "/", "-")
}
