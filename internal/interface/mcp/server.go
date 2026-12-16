package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/keriae/traj-rec/internal/application/interfaces"
	"github.com/keriae/traj-rec/internal/application/query"
	"github.com/keriae/traj-rec/internal/domain/entities"
)

// Server exposes traj-rec read operations over the Model Context Protocol (JSON-RPC 2.0 stdio).
// Logs must go to stderr; stdout carries only framed JSON-RPC messages.
type Server struct {
	recallSvc interfaces.RecallService
	policy    entities.RetrievalPolicy
}

// NewServer creates an MCP stdio Server backed by the application RecallService.
func NewServer(recallSvc interfaces.RecallService, policy entities.RetrievalPolicy) *Server {
	return &Server{recallSvc: recallSvc, policy: policy}
}

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      any             `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcResponse struct {
	JSONRPC string    `json:"jsonrpc"`
	ID      any       `json:"id,omitempty"`
	Result  any       `json:"result,omitempty"`
	Error   *rpcError `json:"error,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// ServeStdio reads newline-delimited JSON-RPC 2.0 requests from r and writes responses to w.
func (s *Server) ServeStdio(ctx context.Context, r io.Reader, w io.Writer) error {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	enc := json.NewEncoder(w)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var req rpcRequest
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			_ = enc.Encode(rpcResponse{
				JSONRPC: "2.0",
				Error:   &rpcError{Code: -32700, Message: "parse error: " + err.Error()},
			})
			continue
		}
		// Notifications carry no ID and require no response.
		if req.ID == nil && strings.HasPrefix(req.Method, "notifications/") {
			continue
		}
		resp := s.handle(ctx, req)
		if err := enc.Encode(resp); err != nil {
			return err
		}
	}
	return scanner.Err()
}

func (s *Server) handle(ctx context.Context, req rpcRequest) rpcResponse {
	switch req.Method {
	case "initialize":
		return rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result: map[string]any{
				"protocolVersion": "2024-11-05",
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]any{"name": "traj-rec", "version": "1.0.0"},
			},
		}
	case "tools/list":
		return rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result:  map[string]any{"tools": toolSchemas()},
		}
	case "tools/call":
		return s.handleToolCall(ctx, req)
	default:
		return rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Error:   &rpcError{Code: -32601, Message: fmt.Sprintf("method not found: %s", req.Method)},
		}
	}
}

func (s *Server) handleToolCall(ctx context.Context, req rpcRequest) rpcResponse {
	var params struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(req.Params, &params); err != nil {
		return rpcResponse{JSONRPC: "2.0", ID: req.ID, Error: &rpcError{Code: -32602, Message: err.Error()}}
	}

	text, err := s.dispatchTool(ctx, params.Name, params.Arguments)
	if err != nil {
		return rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result: map[string]any{
				"isError": true,
				"content": []map[string]string{{"type": "text", "text": err.Error()}},
			},
		}
	}
	return rpcResponse{
		JSONRPC: "2.0",
		ID:      req.ID,
		Result: map[string]any{
			"content": []map[string]string{{"type": "text", "text": text}},
		},
	}
}

func (s *Server) dispatchTool(ctx context.Context, name string, rawArgs json.RawMessage) (string, error) {
	if len(rawArgs) == 0 {
		rawArgs = []byte("{}")
	}
	switch name {
	case "recall":
		var args struct {
			Query     string `json:"query"`
			K         int    `json:"k"`
			Oneline   bool   `json:"oneline"`
			BlockType string `json:"block_type"`
			Role      string `json:"role"`
			Harness   string `json:"harness"`
			Repo      string `json:"repo"`
		}
		if err := decodeStrict(rawArgs, &args); err != nil {
			return "", err
		}
		pol := s.policy
		if args.K > 0 {
			pol.TopK = args.K
		}
		var filter entities.RecallFilter
		if args.BlockType != "" {
			bt, err := entities.ParseBlockType(args.BlockType)
			if err != nil {
				return "", err
			}
			filter.BlockType = &bt
		}
		if args.Role != "" {
			role, err := entities.ParseRole(args.Role)
			if err != nil {
				return "", err
			}
			filter.Role = &role
		}
		filter.Harness = args.Harness
		filter.Repo = args.Repo

		res, err := s.recallSvc.Recall(ctx, &query.RecallQuery{
			Question: args.Query,
			Filter:   filter,
			Policy:   pol,
			Oneline:  args.Oneline,
		})
		if err != nil {
			return "", err
		}
		return res.Rendered, nil

	case "get":
		var args struct {
			SessionID string `json:"session_id"`
			From      *int   `json:"from"`
			To        *int   `json:"to"`
			MaxChars  int    `json:"max_chars"`
		}
		if err := decodeStrict(rawArgs, &args); err != nil {
			return "", err
		}
		res, err := s.recallSvc.GetTurns(ctx, &query.GetTurnsQuery{
			SessionID: args.SessionID,
			From:      args.From,
			To:        args.To,
			MaxChars:  args.MaxChars,
		})
		if err != nil {
			return "", err
		}
		return res.Rendered, nil

	case "sessions":
		var args struct {
			Harness string `json:"harness"`
			Repo    string `json:"repo"`
			Limit   int    `json:"limit"`
			Offset  int    `json:"offset"`
		}
		if err := decodeStrict(rawArgs, &args); err != nil {
			return "", err
		}
		res, err := s.recallSvc.ListSessions(ctx, &query.ListSessionsQuery{
			Filter: entities.RecallFilter{Harness: args.Harness, Repo: args.Repo},
			Limit:  args.Limit,
			Offset: args.Offset,
		})
		if err != nil {
			return "", err
		}
		b, _ := json.MarshalIndent(res, "", "  ")
		return string(b), nil

	case "scan":
		var args struct {
			SessionID    string `json:"session_id"`
			Needle       string `json:"needle"`
			IgnoreCase   bool   `json:"ignore_case"`
			From         *int   `json:"from"`
			To           *int   `json:"to"`
			ContextChars int    `json:"context"`
		}
		if err := decodeStrict(rawArgs, &args); err != nil {
			return "", err
		}
		res, err := s.recallSvc.ScanSession(ctx, &query.ScanSessionQuery{
			SessionID:    args.SessionID,
			Needle:       args.Needle,
			IgnoreCase:   args.IgnoreCase,
			From:         args.From,
			To:           args.To,
			ContextChars: args.ContextChars,
		})
		if err != nil {
			return "", err
		}
		b, _ := json.MarshalIndent(res, "", "  ")
		return string(b), nil

	case "status":
		st, err := s.recallSvc.Status(ctx)
		if err != nil {
			return "", err
		}
		b, _ := json.MarshalIndent(st, "", "  ")
		return string(b), nil

	default:
		return "", fmt.Errorf("unknown tool: %s", name)
	}
}

func decodeStrict(raw json.RawMessage, dst any) error {
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.DisallowUnknownFields()
	return dec.Decode(dst)
}

func toolSchemas() []map[string]any {
	return []map[string]any{
		{
			"name":        "recall",
			"description": "Retrieve verbatim passages and Exchange Frames from past coding-agent sessions answering a natural-language question.",
			"inputSchema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"query"},
				"properties": map[string]any{
					"query":      map[string]any{"type": "string", "description": "Natural-language description of what to recall."},
					"k":          map[string]any{"type": "integer", "description": "Number of hits to return (default 8)."},
					"oneline":    map[string]any{"type": "boolean", "description": "Return compact one-line previews."},
					"block_type": map[string]any{"type": "string", "enum": []string{"text", "thinking", "tool_use", "tool_result"}},
					"role":       map[string]any{"type": "string", "enum": []string{"user", "assistant", "tool", "system"}},
					"harness":    map[string]any{"type": "string"},
					"repo":       map[string]any{"type": "string"},
				},
			},
		},
		{
			"name":        "get",
			"description": "Read verbatim turns from a specific session in a [from, to] sequence range.",
			"inputSchema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"session_id"},
				"properties": map[string]any{
					"session_id": map[string]any{"type": "string"},
					"from":       map[string]any{"type": "integer"},
					"to":         map[string]any{"type": "integer"},
					"max_chars":  map[string]any{"type": "integer"},
				},
			},
		},
		{
			"name":        "sessions",
			"description": "List indexed coding-agent sessions with timestamps, harness, repo, and opening prompt.",
			"inputSchema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"harness": map[string]any{"type": "string"},
					"repo":    map[string]any{"type": "string"},
					"limit":   map[string]any{"type": "integer"},
					"offset":  map[string]any{"type": "integer"},
				},
			},
		},
		{
			"name":        "scan",
			"description": "Find exact literal substring matches across all blocks of a session.",
			"inputSchema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"session_id", "needle"},
				"properties": map[string]any{
					"session_id":  map[string]any{"type": "string"},
					"needle":      map[string]any{"type": "string"},
					"ignore_case": map[string]any{"type": "boolean"},
					"from":        map[string]any{"type": "integer"},
					"to":          map[string]any{"type": "integer"},
					"context":     map[string]any{"type": "integer"},
				},
			},
		},
		{
			"name":        "status",
			"description": "Report corpus statistics: session count, chunk count, tier breakdown, and embedding coverage.",
			"inputSchema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties":           map[string]any{},
			},
		},
	}
}
