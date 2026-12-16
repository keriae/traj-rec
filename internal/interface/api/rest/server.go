package rest

import (
	"encoding/json"
	"errors"
	"net/http"
	"strconv"

	"github.com/keriae/traj-rec/internal/application/interfaces"
	"github.com/keriae/traj-rec/internal/application/query"
	"github.com/keriae/traj-rec/internal/domain/entities"
)

// Server exposes traj-rec queries over a clean JSON REST API.
type Server struct {
	recallSvc interfaces.RecallService
	policy    entities.RetrievalPolicy
}

// NewServer constructs a REST API handler.
func NewServer(recallSvc interfaces.RecallService, policy entities.RetrievalPolicy) *Server {
	return &Server{recallSvc: recallSvc, policy: policy}
}

// Handler returns the configured http.Handler with all routes mounted.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("GET /v1/status", s.handleStatus)
	mux.HandleFunc("GET /v1/sessions", s.handleSessions)
	mux.HandleFunc("GET /v1/sessions/{session_id}/turns", s.handleGetTurns)
	mux.HandleFunc("POST /v1/recall", s.handleRecall)
	return mux
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	st, err := s.recallSvc.Status(r.Context())
	if err != nil {
		writeDomainError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (s *Server) handleSessions(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	limit, _ := strconv.Atoi(q.Get("limit"))
	offset, _ := strconv.Atoi(q.Get("offset"))
	res, err := s.recallSvc.ListSessions(r.Context(), &query.ListSessionsQuery{
		Filter: entities.RecallFilter{
			Harness: q.Get("harness"),
			Repo:    q.Get("repo"),
		},
		Limit:  limit,
		Offset: offset,
	})
	if err != nil {
		writeDomainError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleGetTurns(w http.ResponseWriter, r *http.Request) {
	sid := r.PathValue("session_id")
	q := r.URL.Query()
	var fromPtr, toPtr *int
	if v := q.Get("from"); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			fromPtr = &n
		}
	}
	if v := q.Get("to"); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			toPtr = &n
		}
	}
	maxChars, _ := strconv.Atoi(q.Get("max_chars"))
	res, err := s.recallSvc.GetTurns(r.Context(), &query.GetTurnsQuery{
		SessionID: sid,
		From:      fromPtr,
		To:        toPtr,
		MaxChars:  maxChars,
	})
	if err != nil {
		writeDomainError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleRecall(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Query     string `json:"query"`
		TopK      int    `json:"k"`
		Oneline   bool   `json:"oneline"`
		BlockType string `json:"block_type"`
		Role      string `json:"role"`
		Harness   string `json:"harness"`
		Repo      string `json:"repo"`
	}
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	pol := s.policy
	if req.TopK > 0 {
		pol.TopK = req.TopK
	}
	var filter entities.RecallFilter
	if req.BlockType != "" {
		bt, err := entities.ParseBlockType(req.BlockType)
		if err != nil {
			writeDomainError(w, err)
			return
		}
		filter.BlockType = &bt
	}
	if req.Role != "" {
		role, err := entities.ParseRole(req.Role)
		if err != nil {
			writeDomainError(w, err)
			return
		}
		filter.Role = &role
	}
	filter.Harness = req.Harness
	filter.Repo = req.Repo

	res, err := s.recallSvc.Recall(r.Context(), &query.RecallQuery{
		Question: req.Query,
		Filter:   filter,
		Policy:   pol,
		Oneline:  req.Oneline,
	})
	if err != nil {
		writeDomainError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func writeDomainError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, entities.ErrSessionNotFound):
		writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
	case errors.Is(err, entities.ErrValidation),
		errors.Is(err, entities.ErrInvalidBlockType),
		errors.Is(err, entities.ErrInvalidRole),
		errors.Is(err, entities.ErrInvalidTurnRange),
		errors.Is(err, entities.ErrEmptyQuery):
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
	default:
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
