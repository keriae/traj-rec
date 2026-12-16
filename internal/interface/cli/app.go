package cli

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/keriae/traj-rec/internal/application/command"
	"github.com/keriae/traj-rec/internal/application/common"
	appinterfaces "github.com/keriae/traj-rec/internal/application/interfaces"
	"github.com/keriae/traj-rec/internal/application/query"
	appservices "github.com/keriae/traj-rec/internal/application/services"
	"github.com/keriae/traj-rec/internal/domain/entities"
	"github.com/keriae/traj-rec/internal/domain/repositories"
	domainservices "github.com/keriae/traj-rec/internal/domain/services"
	"github.com/keriae/traj-rec/internal/infrastructure/config"
	"github.com/keriae/traj-rec/internal/infrastructure/db/sqlite"
	infraevents "github.com/keriae/traj-rec/internal/infrastructure/events"
	"github.com/keriae/traj-rec/internal/infrastructure/ingestion"
	"github.com/keriae/traj-rec/internal/infrastructure/retrieval"
	"github.com/keriae/traj-rec/internal/interface/api/rest"
	"github.com/keriae/traj-rec/internal/interface/mcp"
)

const Version = "1.0.0"

// App is the top-level CLI dispatcher wiring configuration, DI container, and delivery commands.
type App struct {
	stdout io.Writer
	stderr io.Writer
}

// NewApp creates a CLI App writing normal output to stdout and diagnostics to stderr.
func NewApp(stdout, stderr io.Writer) *App {
	return &App{stdout: stdout, stderr: stderr}
}

// Run parses top-level subcommands and executes the selected workflow.
func (a *App) Run(ctx context.Context, args []string) error {
	if len(args) == 0 {
		a.printUsage()
		return nil
	}
	switch args[0] {
	case "-v", "--version", "version":
		_, _ = fmt.Fprintf(a.stdout, "traj-rec %s\n", Version)
		return nil
	case "-h", "--help", "help":
		a.printUsage()
		return nil
	case "index":
		return a.runIndex(ctx, args[1:])
	case "embed":
		return a.runEmbed(ctx, args[1:])
	case "recall":
		return a.runRecall(ctx, args[1:])
	case "eval":
		return a.runEval(ctx, args[1:])
	case "get":
		return a.runGet(ctx, args[1:])
	case "sessions":
		return a.runSessions(ctx, args[1:])
	case "scan":
		return a.runScan(ctx, args[1:])
	case "status":
		return a.runStatus(ctx, args[1:])
	case "mcp":
		return a.runMCP(ctx, args[1:])
	case "serve":
		return a.runServe(ctx, args[1:])
	default:
		return fmt.Errorf("unknown subcommand %q (run `traj-rec help`)", args[0])
	}
}

func (a *App) printUsage() {
	_, _ = fmt.Fprint(a.stdout, `traj-rec — Verbatim Coding-Agent Trajectory Recall Engine

Usage:
  traj-rec index   [flags] <file-or-dir>        Index .funes.jsonl trajectory turns into SQLite FTS5
  traj-rec embed   [flags]                      Run Tier-Selective dense embedding (L1 -> L2 -> L3)
  traj-rec recall  [flags] <question>           Retrieve ranked verbatim passages + Exchange Frames
  traj-rec eval    [flags] <questions> <out>    Run concurrent recall-eval benchmark & write hits JSONL
  traj-rec get     [flags] <session_id>         Read verbatim turns in a [from, to] sequence window
  traj-rec sessions [flags]                     List indexed sessions with opening prompts
  traj-rec scan    [flags] <needle> <session>   Exact literal substring scan within one session
  traj-rec status  [flags]                      Show corpus counts, tier breakdown, and embedding coverage
  traj-rec mcp     [flags]                      Run JSON-RPC 2.0 MCP stdio server
  traj-rec serve   [flags]                      Run JSON REST API server
  traj-rec version                              Print version
`)
}

type retrievalFlags struct {
	dbPath        string
	expander      string
	reranker      string
	llmModel      string
	thinking      string
	rerankModel   string
	rerankTenant  string
	rerankCtx     bool
	rerankCtxMode string
	rerankRaw     bool
	embedModel    string
	embedTenant   string
	embedCache    string
	embedDim      int
	baseURL       string
	tenant        string
	topK          int
	pool          int
	maxCandidates int
	maxPerSession int
	candOrder     string
	llmCtx        string
	gradedConf    bool
	queryVecDim   int
	proseBoost    bool
	framePromo    bool
	frameDedup    string
	frameFwd      float64
	frameBwd      float64
	noFrame       bool
	noVector      bool
	noStopwords   bool
	adaptive      bool
	deepModel     string
	deepThinking  string
	deepMaxCands  int
	confThreshold float64
	fastClient    *retrieval.OpenAIClient
	deepClient    *retrieval.OpenAIClient
	deepExpClient *retrieval.OpenAIClient
}

func bindRetrievalFlags(fs *flag.FlagSet, cfg config.Config) *retrievalFlags {
	f := &retrievalFlags{}
	fs.StringVar(&f.dbPath, "db", cfg.DBPath, "SQLite trajectory store path")
	fs.StringVar(&f.expander, "expander", "noop", "query expander: noop | llm")
	fs.StringVar(&f.reranker, "reranker", "noop", "reranker: noop | echo-debias | qwen-http | llm | llm-generic | llm-pointwise")
	fs.StringVar(&f.llmModel, "model", cfg.LLMModel, "LLM model for expander / listwise reranker")
	fs.StringVar(&f.thinking, "thinking", cfg.ThinkingMode, "LLM thinking mode: disabled | low | medium | default")
	fs.StringVar(&f.rerankModel, "rerank-model", cfg.RerankModel, "HTTP /v1/rerank model")
	fs.StringVar(&f.rerankTenant, "rerank-tenant", cfg.RerankTenant, "X-Source tenant for /v1/rerank")
	fs.BoolVar(&f.rerankCtx, "rerank-ctx", false, "include compact exchange context in HTTP pointwise rerank docs (default false to prevent Proposition 3 leakage)")
	fs.StringVar(&f.rerankCtxMode, "rerank-ctx-mode", "", "explicit HTTP pointwise rerank context mode: none | none-delim | full | full-delim | asym | asym-asst-plain | asym-causal | asym-plain")
	fs.BoolVar(&f.rerankRaw, "rerank-raw", false, "disable Qwen3-Reranker Chat Template (ablation)")
	fs.StringVar(&f.embedModel, "embed-model", cfg.EmbedModel, "HTTP /v1/embeddings model (or 'noop')")
	fs.StringVar(&f.embedTenant, "embed-tenant", cfg.EmbedTenant, "X-Source tenant for /v1/embeddings")
	fs.StringVar(&f.embedCache, "embed-cache", "", "optional JSONL query-embedding cache file for deterministic ablations")
	fs.IntVar(&f.embedDim, "embed-dim", cfg.EmbedDim, "Matryoshka target dimension (0 = full)")
	fs.IntVar(&f.queryVecDim, "query-vec-dim", 0, "optional query-time Matryoshka prefix dimension (0 = stored dim)")
	fs.StringVar(&f.baseURL, "base-url", cfg.BaseURL, "OpenAI-compatible API base URL")
	fs.StringVar(&f.tenant, "tenant", cfg.Tenant, "X-Source tenant header for LLM calls")
	fs.IntVar(&f.topK, "k", 8, "final hits returned")
	fs.IntVar(&f.pool, "pool", 32, "retrieval depth per lane")
	fs.IntVar(&f.maxCandidates, "max-candidates", 40, "max fused candidates sent to reranker")
	fs.IntVar(&f.maxPerSession, "max-per-session", 0, "optional per-session candidate quota in Top-M pool (0 = unlimited)")
	fs.StringVar(&f.candOrder, "cand-order", "rrf", "candidate order sent to reranker: rrf | reverse | shuffle:<seed>")
	fs.StringVar(&f.llmCtx, "llm-ctx", "auto", "include [ctx] frame context in listwise LLM prompt: auto | true | false")
	fs.BoolVar(&f.gradedConf, "graded-conf", false, "request calibrated 0-100 confidence score in listwise LLM reranker")
	fs.BoolVar(&f.proseBoost, "prose-boost", true, "enable dedicated --type text Prose-Boost lane")
	fs.BoolVar(&f.framePromo, "frame-promo", true, "enable Exchange-Frame Candidate Promotion")
	fs.StringVar(&f.frameDedup, "frame-dedup", "pre", "Exchange-Frame deduplication mode: pre | incremental | incremental-backfill")
	fs.Float64Var(&f.frameFwd, "frame-fwd", 0.65, "forward Exchange-Frame promotion weight")
	fs.Float64Var(&f.frameBwd, "frame-bwd", 0.35, "backward Exchange-Frame promotion weight")
	fs.BoolVar(&f.noFrame, "no-frame", false, "disable Exchange Frame attachment on final output")
	fs.BoolVar(&f.noVector, "no-vector", false, "disable dense vector search (BM25 only)")
	fs.BoolVar(&f.noStopwords, "no-stopword-filter", false, "disable FTS5 query-time stopword filtering (ablation)")
	fs.BoolVar(&f.adaptive, "adaptive", false, "enable Confidence-Gated Adaptive Selective Escalation")
	fs.StringVar(&f.deepModel, "deep-model", "gpt-6.2-sol", "escalation LLM model when --adaptive triggers")
	fs.StringVar(&f.deepThinking, "deep-thinking", "low", "escalation LLM thinking mode when --adaptive triggers")
	fs.IntVar(&f.deepMaxCands, "deep-max-candidates", 50, "candidate pool depth on escalation")
	fs.Float64Var(&f.confThreshold, "conf-threshold", 0.0, "graded confidence escalation threshold tau_c in (0,1] (0 = binary gate)")
	return f
}

func (f *retrievalFlags) policy() entities.RetrievalPolicy {
	return entities.RetrievalPolicy{
		TopK:             f.topK,
		PoolPerLane:      f.pool,
		MaxCandidates:    f.maxCandidates,
		MaxPerSession:    f.maxPerSession,
		CandidateOrder:   f.candOrder,
		VectorDim:        f.queryVecDim,
		EnableProseBoost: f.proseBoost,
		EnableFramePromo: f.framePromo,
		EnableFrameOut:   !f.noFrame,
		FrameDedupMode:   f.frameDedup,
		FrameFwdWeight:   f.frameFwd,
		FrameBwdWeight:   f.frameBwd,
		EnableVector:          !f.noVector,
		DisableStopwordFilter: f.noStopwords,
		RRFK:                  60.0,
	}
}

func (f *retrievalFlags) buildRecallService(
	cfg config.Config,
	repo repositories.TrajectoryRepository,
	pub repositories.EventPublisher,
) (appinterfaces.RecallService, repositories.Embedder, repositories.QueryExpander, repositories.Reranker, error) {
	emb, exp, rr, err := f.buildAdapters(cfg)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	fastSvc := appservices.NewRecallService(repo, emb, exp, rr, pub)
	if !f.adaptive {
		return fastSvc, emb, exp, rr, nil
	}
	if cfg.APIKey == "" {
		return nil, nil, nil, nil, fmt.Errorf("--adaptive escalation requires API key")
	}
	deepExpClient := retrieval.NewOpenAIClient(f.baseURL, cfg.APIKey, f.tenant, 120*time.Second)
	deepClient := retrieval.NewOpenAIClient(f.baseURL, cfg.APIKey, f.tenant, 120*time.Second)
	f.deepExpClient = deepExpClient
	f.deepClient = deepClient
	deepExp := retrieval.NewLLMQueryExpander(deepExpClient, f.deepModel, f.deepThinking)
	deepRR := retrieval.NewListwiseLLMReranker(deepClient, f.deepModel, f.deepThinking)
	deepSvc := appservices.NewRecallService(repo, emb, deepExp, deepRR, pub)
	return appservices.NewAdaptiveRecallServiceWithThreshold(fastSvc, deepSvc, f.deepMaxCands, f.confThreshold), emb, exp, rr, nil
}

func (f *retrievalFlags) buildAdapters(cfg config.Config) (repositories.Embedder, repositories.QueryExpander, repositories.Reranker, error) {
	var emb repositories.Embedder = retrieval.NewNoopEmbedder()
	if !f.noVector && f.embedModel != "" && f.embedModel != "noop" && cfg.APIKey != "" {
		embClient := retrieval.NewOpenAIClient(f.baseURL, cfg.APIKey, f.embedTenant, 90*time.Second)
		emb = retrieval.NewHTTPEmbedder(embClient, f.embedModel, f.embedDim)
		if strings.TrimSpace(f.embedCache) != "" {
			emb = retrieval.NewCachedEmbedder(emb, strings.TrimSpace(f.embedCache))
		}
	}

	var sharedLLMClient *retrieval.OpenAIClient
	getLLMClient := func() *retrieval.OpenAIClient {
		if sharedLLMClient == nil {
			sharedLLMClient = retrieval.NewOpenAIClient(f.baseURL, cfg.APIKey, f.tenant, 120*time.Second)
			f.fastClient = sharedLLMClient
		}
		return sharedLLMClient
	}

	var exp repositories.QueryExpander = retrieval.NewNoopExpander()
	switch strings.ToLower(f.expander) {
	case "noop", "":
	case "llm":
		if cfg.APIKey == "" {
			return nil, nil, nil, fmt.Errorf("LLM expander requires API key (TRAJ_REC_API_KEY or ~/.codex/auth.json)")
		}
		exp = retrieval.NewLLMQueryExpander(getLLMClient(), f.llmModel, f.thinking)
	default:
		return nil, nil, nil, fmt.Errorf("unknown expander %q", f.expander)
	}

	var rr repositories.Reranker = retrieval.NewNoopReranker()
	switch strings.ToLower(f.reranker) {
	case "noop", "":
	case "echo-debias":
		rr = retrieval.NewEchoDebiasReranker()
	case "qwen-http", "http":
		if cfg.APIKey == "" {
			return nil, nil, nil, fmt.Errorf("HTTP reranker requires API key")
		}
		client := retrieval.NewOpenAIClient(f.baseURL, cfg.APIKey, f.rerankTenant, 90*time.Second)
		mode := strings.TrimSpace(f.rerankCtxMode)
		if mode == "" {
			if f.rerankCtx {
				mode = "full"
			} else {
				mode = "none"
			}
		}
		rr = retrieval.NewQwenHTTPRerankerWithMode(client, f.rerankModel, !f.rerankRaw, mode)
	case "llm", "listwise":
		if cfg.APIKey == "" {
			return nil, nil, nil, fmt.Errorf("LLM listwise reranker requires API key")
		}
		incCtx := true
		if strings.EqualFold(f.llmCtx, "false") {
			incCtx = false
		}
		graded := f.gradedConf || f.confThreshold > 0
		rr = retrieval.NewListwiseLLMRerankerWithOptions(getLLMClient(), f.llmModel, f.thinking, false, incCtx, graded)
	case "llm-generic", "rankgpt":
		if cfg.APIKey == "" {
			return nil, nil, nil, fmt.Errorf("LLM generic reranker requires API key")
		}
		incCtx := false
		if strings.EqualFold(f.llmCtx, "true") {
			incCtx = true
		}
		graded := f.gradedConf || f.confThreshold > 0
		rr = retrieval.NewListwiseLLMRerankerWithOptions(getLLMClient(), f.llmModel, f.thinking, true, incCtx, graded)
	case "llm-pointwise", "pointwise":
		if cfg.APIKey == "" {
			return nil, nil, nil, fmt.Errorf("LLM pointwise reranker requires API key")
		}
		mode := strings.TrimSpace(f.rerankCtxMode)
		if mode == "" {
			if f.rerankCtx {
				mode = "full"
			} else {
				mode = "none"
			}
		}
		rr = retrieval.NewPointwiseLLMReranker(getLLMClient(), f.llmModel, f.thinking, mode)
	default:
		return nil, nil, nil, fmt.Errorf("unknown reranker %q", f.reranker)
	}
	return emb, exp, rr, nil
}

func (a *App) runIndex(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("index", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	dbPath := fs.String("db", cfg.DBPath, "SQLite trajectory store path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: traj-rec index [--db PATH] <turns-file-or-dir>")
	}

	db, err := sqlite.Open(ctx, *dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	pub := infraevents.NewSlogPublisher(slog.New(slog.NewTextHandler(a.stderr, &slog.HandlerOptions{Level: slog.LevelWarn})))
	svc := appservices.NewIngestionService(repo, retrieval.NewNoopEmbedder(), domainservices.DefaultChunker(), pub)

	files, err := ingestion.DiscoverTurnsFiles(fs.Arg(0))
	if err != nil {
		return err
	}
	start := time.Now()
	totalSessions, totalTurns, totalChunks, newChunks := 0, 0, 0, 0
	for _, fpath := range files {
		cmds, err := ingestion.ParseFunesJSONLFile(fpath)
		if err != nil {
			return err
		}
		for _, cmd := range cmds {
			res, err := svc.IngestSession(ctx, cmd)
			if err != nil {
				return err
			}
			totalSessions++
			totalTurns += res.TotalTurns
			totalChunks += res.TotalChunks
			newChunks += res.NewChunks
		}
	}
	_, _ = fmt.Fprintf(a.stdout, "indexed sessions=%d turns=%d chunks=%d new=%d skipped=%d elapsed=%s db=%s\n",
		totalSessions, totalTurns, totalChunks, newChunks, totalChunks-newChunks, time.Since(start).Round(time.Millisecond), *dbPath)
	return nil
}

func (a *App) runEmbed(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("embed", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	dbPath := fs.String("db", cfg.DBPath, "SQLite trajectory store path")
	maxTierStr := fs.String("max-tier", "text", "max tier to embed: text (L1) | tool_use (L2) | tool_result (L3)")
	batch := fs.Int("batch", 64, "texts per embedding HTTP batch")
	workers := fs.Int("workers", 8, "concurrent embedding requests")
	model := fs.String("embed-model", cfg.EmbedModel, "embedding model id")
	tenant := fs.String("embed-tenant", cfg.EmbedTenant, "X-Source tenant for /v1/embeddings")
	dim := fs.Int("embed-dim", cfg.EmbedDim, "Matryoshka target dimension (0 = full)")
	baseURL := fs.String("base-url", cfg.BaseURL, "API base URL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	maxTier, err := entities.ParseTier(*maxTierStr)
	if err != nil {
		return err
	}
	if cfg.APIKey == "" {
		return fmt.Errorf("embedding requires API key (TRAJ_REC_API_KEY or ~/.codex/auth.json)")
	}

	db, err := sqlite.Open(ctx, *dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	client := retrieval.NewOpenAIClient(*baseURL, cfg.APIKey, *tenant, 90*time.Second)
	embedder := retrieval.NewHTTPEmbedder(client, *model, *dim)
	pub := infraevents.NewSlogPublisher(slog.New(slog.NewTextHandler(a.stderr, &slog.HandlerOptions{Level: slog.LevelWarn})))
	svc := appservices.NewIngestionService(repo, embedder, domainservices.DefaultChunker(), pub)

	res, err := svc.EmbedPending(ctx, &command.EmbedPendingCommand{
		MaxTier:     maxTier,
		BatchSize:   *batch,
		Concurrency: *workers,
	})
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(a.stdout, "embedded model=%s max_tier=%s chunks=%d elapsed=%dms\n",
		res.Model, res.MaxTier, res.EmbeddedCount, res.ElapsedMS)
	return nil
}

func (a *App) runRecall(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("recall", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	rf := bindRetrievalFlags(fs, cfg)
	oneline := fs.Bool("oneline", false, "compact one-line hits")
	asJSON := fs.Bool("json", false, "output structured JSON")
	btStr := fs.String("type", "", "filter by block_type: text|thinking|tool_use|tool_result")
	roleStr := fs.String("role", "", "filter by role: user|assistant|tool|system")
	harness := fs.String("harness", "", "filter by harness")
	repoFilter := fs.String("repo", "", "filter by repo owner/name")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: traj-rec recall [flags] <question>")
	}
	question := strings.Join(fs.Args(), " ")

	db, err := sqlite.Open(ctx, rf.dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	pub := infraevents.NewSlogPublisher(slog.New(slog.NewTextHandler(a.stderr, &slog.HandlerOptions{Level: slog.LevelWarn})))
	svc, _, _, _, err := rf.buildRecallService(cfg, repo, pub)
	if err != nil {
		return err
	}

	filter := entities.RecallFilter{Harness: *harness, Repo: *repoFilter}
	if *btStr != "" {
		bt, err := entities.ParseBlockType(*btStr)
		if err != nil {
			return err
		}
		filter.BlockType = &bt
	}
	if *roleStr != "" {
		role, err := entities.ParseRole(*roleStr)
		if err != nil {
			return err
		}
		filter.Role = &role
	}

	res, err := svc.Recall(ctx, &query.RecallQuery{
		Question: question,
		Filter:   filter,
		Policy:   rf.policy(),
		Oneline:  *oneline,
	})
	if err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(a.stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(res)
	}
	_, _ = io.WriteString(a.stdout, res.Rendered)
	return nil
}

func (a *App) runEval(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	rf := bindRetrievalFlags(fs, cfg)
	workers := fs.Int("workers", 8, "concurrent question workers")
	limit := fs.Int("limit", 0, "optional max number of questions (0 = all)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 2 {
		return fmt.Errorf("usage: traj-rec eval [flags] <questions.jsonl> <out_hits.jsonl>")
	}
	qPath, outPath := fs.Arg(0), fs.Arg(1)

	type evalQuestion struct {
		ID       string `json:"id"`
		Kind     string `json:"kind"`
		Question string `json:"question"`
	}
	qf, err := os.Open(qPath)
	if err != nil {
		return err
	}
	defer func() { _ = qf.Close() }()

	var qs []evalQuestion
	sc := bufio.NewScanner(qf)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var q evalQuestion
		if err := json.Unmarshal([]byte(line), &q); err != nil {
			return err
		}
		qs = append(qs, q)
	}
	if err := sc.Err(); err != nil {
		return err
	}
	if *limit > 0 && *limit < len(qs) {
		qs = qs[:*limit]
	}

	db, err := sqlite.Open(ctx, rf.dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	pub := infraevents.NewSlogPublisher(slog.New(slog.NewTextHandler(a.stderr, &slog.HandlerOptions{Level: slog.LevelWarn})))
	svc, emb, exp, rr, err := rf.buildRecallService(cfg, repo, pub)
	if err != nil {
		return err
	}

	type evalOutLine struct {
		ID                   string                   `json:"id"`
		Hits                 [][]common.MessageRefDTO `json:"hits"`
		FastHits             [][]common.MessageRefDTO `json:"fast_hits,omitempty"`
		Chars                int                      `json:"chars"`
		Escalated            bool                     `json:"escalated,omitempty"`
		Confident            bool                     `json:"confident,omitempty"`
		ConfidenceScore      float64                  `json:"conf_score,omitempty"`
		Stage1Margin         float64                  `json:"s1_margin,omitempty"`
		Stage1Entropy        float64                  `json:"s1_entropy,omitempty"`
		Stage1NQC            float64                  `json:"s1_nqc,omitempty"`
		Stage1WIG            float64                  `json:"s1_wig,omitempty"`
		Stage1SMV            float64                  `json:"s1_smv,omitempty"`
		Stage1StdTop8        float64                  `json:"s1_std8,omitempty"`
		Stage1UniqueSessions int                      `json:"s1_unique_sess,omitempty"`
		Stage1TopSessShare   float64                  `json:"s1_top_sess_share,omitempty"`
		Stage12Top1Rank      int                      `json:"s12_top1_rank,omitempty"`
		Stage12Jaccard8      float64                  `json:"s12_jaccard8,omitempty"`
		RawBM25WIG           float64                  `json:"raw_bm25_wig,omitempty"`
		RawBM25NQC           float64                  `json:"raw_bm25_nqc,omitempty"`
		RawBM25Std8          float64                  `json:"raw_bm25_std8,omitempty"`
		RawBM25Margin        float64                  `json:"raw_bm25_margin,omitempty"`
		RawVecWIG            float64                  `json:"raw_vec_wig,omitempty"`
		RawVecNQC            float64                  `json:"raw_vec_nqc,omitempty"`
		RawVecStd8           float64                  `json:"raw_vec_std8,omitempty"`
		RawVecMargin         float64                  `json:"raw_vec_margin,omitempty"`
		Stage2Top1Score      float64                  `json:"s2_top1_score,omitempty"`
		Stage2Margin12       float64                  `json:"s2_margin12,omitempty"`
		Stage2Entropy8       float64                  `json:"s2_entropy8,omitempty"`
		TotalMS              int64                    `json:"total_ms,omitempty"`
	}

	results := make([]evalOutLine, len(qs))
	totalLatencies := make([]int64, len(qs))
	var totalExpMS, totalEmbedQMS, totalBM25MS, totalVecMS, totalFrameMS, totalRetMS, totalRerankMS, totalAllMS atomic.Int64
	var escalatedCount, fallbackTotal atomic.Int64
	var doneCount atomic.Int64
	start := time.Now()

	w := *workers
	if w <= 0 {
		w = 1
	}
	sem := make(chan struct{}, w)
	var wg sync.WaitGroup
	var errMu sync.Mutex
	var firstErr error
	pol := rf.policy()

	for i, q := range qs {
		wg.Add(1)
		go func(idx int, item evalQuestion) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			res, err := svc.Recall(ctx, &query.RecallQuery{
				Question: item.Question,
				Policy:   pol,
			})
			if err != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = fmt.Errorf("question %s: %w", item.ID, err)
				}
				errMu.Unlock()
				return
			}
			hits := make([][]common.MessageRefDTO, len(res.Hits))
			for hi, h := range res.Hits {
				hits[hi] = h.MessageRefs
			}
			var fastHits [][]common.MessageRefDTO
			if len(res.FastHits) > 0 {
				fastHits = make([][]common.MessageRefDTO, len(res.FastHits))
				for hi, h := range res.FastHits {
					fastHits[hi] = h.MessageRefs
				}
			}
			results[idx] = evalOutLine{
				ID:                   item.ID,
				Hits:                 hits,
				FastHits:             fastHits,
				Chars:                res.ReplyChars,
				Escalated:            res.Escalated,
				Confident:            res.Confident,
				ConfidenceScore:      res.ConfidenceScore,
				Stage1Margin:         res.Stage1Margin,
				Stage1Entropy:        res.Stage1Entropy,
				Stage1NQC:            res.Stage1NQC,
				Stage1WIG:            res.Stage1WIG,
				Stage1SMV:            res.Stage1SMV,
				Stage1StdTop8:        res.Stage1StdTop8,
				Stage1UniqueSessions: res.Stage1UniqueSessions,
				Stage1TopSessShare:   res.Stage1TopSessShare,
				Stage12Top1Rank:      res.Stage12Top1Rank,
				Stage12Jaccard8:      res.Stage12Jaccard8,
				RawBM25WIG:           res.RawBM25WIG,
				RawBM25NQC:           res.RawBM25NQC,
				RawBM25Std8:          res.RawBM25Std8,
				RawBM25Margin:        res.RawBM25Margin,
				RawVecWIG:            res.RawVecWIG,
				RawVecNQC:            res.RawVecNQC,
				RawVecStd8:           res.RawVecStd8,
				RawVecMargin:         res.RawVecMargin,
				Stage2Top1Score:      res.Stage2Top1Score,
				Stage2Margin12:       res.Stage2Margin12,
				Stage2Entropy8:       res.Stage2Entropy8,
				TotalMS:              res.TotalMS,
			}
			totalLatencies[idx] = res.TotalMS
			if res.Escalated {
				escalatedCount.Add(1)
			}
			fallbackTotal.Add(int64(res.FallbackCount))
			totalExpMS.Add(res.ExpandMS)
			totalEmbedQMS.Add(res.EmbedQueryMS)
			totalBM25MS.Add(res.BM25MS)
			totalVecMS.Add(res.VectorMS)
			totalFrameMS.Add(res.FrameLoadMS)
			totalRetMS.Add(res.RetrieveMS)
			totalRerankMS.Add(res.RerankMS)
			totalAllMS.Add(res.TotalMS)
			c := doneCount.Add(1)
			if c%20 == 0 || int(c) == len(qs) {
				_, _ = fmt.Fprintf(a.stderr, "  [eval %s/%s] %d/%d done (%.1fs)\n",
					exp.Name(), rr.Name(), c, len(qs), time.Since(start).Seconds())
			}
		}(i, q)
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}

	if dir := filepath.Dir(outPath); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	outF, err := os.Create(outPath)
	if err != nil {
		return err
	}
	defer func() { _ = outF.Close() }()
	for _, r := range results {
		b, _ := json.Marshal(r)
		_, _ = outF.Write(b)
		_, _ = outF.WriteString("\n")
	}

	n := int64(len(qs))
	if n == 0 {
		n = 1
	}
	sortedLat := append([]int64(nil), totalLatencies...)
	sort.Slice(sortedLat, func(i, j int) bool { return sortedLat[i] < sortedLat[j] })
	p50MS, p90MS, p95MS := int64(0), int64(0), int64(0)
	if len(sortedLat) > 0 {
		p50MS = sortedLat[len(sortedLat)/2]
		p90Idx := int(float64(len(sortedLat)-1) * 0.90)
		p90MS = sortedLat[p90Idx]
		p95Idx := int(float64(len(sortedLat)-1) * 0.95)
		p95MS = sortedLat[p95Idx]
	}
	var memStats runtime.MemStats
	runtime.ReadMemStats(&memStats)
	var fastUsage, deepUsage, deepExpUsage retrieval.TokenUsage
	if rf.fastClient != nil {
		fastUsage = rf.fastClient.Usage()
	}
	if rf.deepClient != nil {
		deepUsage = rf.deepClient.Usage()
	}
	if rf.deepExpClient != nil {
		deepExpUsage = rf.deepExpClient.Usage()
	}
	meta := map[string]any{
		"questions":              len(qs),
		"workers":                w,
		"expander":               exp.Name(),
		"reranker":               rr.Name(),
		"embedder":               emb.ModelID(),
		"query_vec_dim":          pol.VectorDim,
		"pool":                   pol.PoolPerLane,
		"max_candidates":         pol.MaxCandidates,
		"max_per_session":        pol.MaxPerSession,
		"cand_order":             pol.CandidateOrder,
		"llm_ctx":                rf.llmCtx,
		"graded_conf":            rf.gradedConf || rf.confThreshold > 0,
		"conf_threshold":         rf.confThreshold,
		"prose_boost":            pol.EnableProseBoost,
		"frame_promo":            pol.EnableFramePromo,
		"frame_dedup":            pol.FrameDedupMode,
		"frame_fwd":              pol.FrameFwdWeight,
		"frame_bwd":              pol.FrameBwdWeight,
		"vector_enabled":         pol.EnableVector,
		"adaptive":               rf.adaptive,
		"deep_model":             rf.deepModel,
		"escalated_count":        escalatedCount.Load(),
		"escalation_rate":        float64(escalatedCount.Load()) / float64(n),
		"fallback_count":         fallbackTotal.Load(),
		"elapsed_sec":            time.Since(start).Seconds(),
		"avg_expand_ms":          float64(totalExpMS.Load()) / float64(n),
		"avg_embed_q_ms":         float64(totalEmbedQMS.Load()) / float64(n),
		"avg_bm25_ms":            float64(totalBM25MS.Load()) / float64(n),
		"avg_vec_ms":             float64(totalVecMS.Load()) / float64(n),
		"avg_frame_ms":           float64(totalFrameMS.Load()) / float64(n),
		"avg_retrieve_ms":        float64(totalRetMS.Load()) / float64(n),
		"avg_rerank_ms":          float64(totalRerankMS.Load()) / float64(n),
		"avg_total_ms":           float64(totalAllMS.Load()) / float64(n),
		"p50_total_ms":           p50MS,
		"p90_total_ms":           p90MS,
		"p95_total_ms":           p95MS,
		"heap_alloc_mb":          float64(memStats.HeapAlloc) / (1024 * 1024),
		"sys_mem_mb":             float64(memStats.Sys) / (1024 * 1024),
		"fast_chat_calls":        fastUsage.ChatCalls,
		"fast_prompt_tokens":     fastUsage.PromptTokens,
		"fast_completion_tokens": fastUsage.CompletionTokens,
		"fast_reasoning_tokens":  fastUsage.ReasoningTokens,
		"fast_total_tokens":      fastUsage.TotalTokens,
		"deep_chat_calls":        deepUsage.ChatCalls,
		"deep_prompt_tokens":     deepUsage.PromptTokens,
		"deep_completion_tokens": deepUsage.CompletionTokens,
		"deep_reasoning_tokens":  deepUsage.ReasoningTokens,
		"deep_total_tokens":      deepUsage.TotalTokens,
		"deep_exp_chat_calls":        deepExpUsage.ChatCalls,
		"deep_exp_prompt_tokens":     deepExpUsage.PromptTokens,
		"deep_exp_completion_tokens": deepExpUsage.CompletionTokens,
		"deep_exp_reasoning_tokens":  deepExpUsage.ReasoningTokens,
		"deep_exp_total_tokens":      deepExpUsage.TotalTokens,
	}
	metaBytes, _ := json.MarshalIndent(meta, "", "  ")
	_ = os.WriteFile(outPath+".meta.json", metaBytes, 0o644)

	_, _ = fmt.Fprintf(a.stdout, "wrote %s (%d questions in %.1fs | p50=%dms p95=%dms | bm25=%.0fms vec=%.0fms frame=%.0fms rerank=%.0fms | fallbacks=%d)\n",
		outPath, len(qs), time.Since(start).Seconds(), p50MS, p95MS,
		float64(totalBM25MS.Load())/float64(n), float64(totalVecMS.Load())/float64(n),
		float64(totalFrameMS.Load())/float64(n), float64(totalRerankMS.Load())/float64(n), fallbackTotal.Load())
	return nil
}

func (a *App) runGet(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("get", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	dbPath := fs.String("db", cfg.DBPath, "SQLite trajectory store path")
	from := fs.Int("from", -1, "start seq (inclusive)")
	to := fs.Int("to", -1, "end seq (inclusive)")
	maxChars := fs.Int("max-chars", 40000, "max rendered characters")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: traj-rec get [--db PATH] [--from N] [--to N] <session_id>")
	}
	db, err := sqlite.Open(ctx, *dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	svc := appservices.NewRecallService(sqlite.NewTrajectoryRepository(db), nil, nil, nil, nil)
	var fromPtr, toPtr *int
	if *from >= 0 {
		fromPtr = from
	}
	if *to >= 0 {
		toPtr = to
	}
	res, err := svc.GetTurns(ctx, &query.GetTurnsQuery{
		SessionID: fs.Arg(0),
		From:      fromPtr,
		To:        toPtr,
		MaxChars:  *maxChars,
	})
	if err != nil {
		return err
	}
	_, _ = io.WriteString(a.stdout, res.Rendered)
	return nil
}

func (a *App) runSessions(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("sessions", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	dbPath := fs.String("db", cfg.DBPath, "SQLite trajectory store path")
	harness := fs.String("harness", "", "filter by harness")
	repoFilter := fs.String("repo", "", "filter by repo")
	limit := fs.Int("limit", 50, "max rows")
	offset := fs.Int("offset", 0, "offset")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := sqlite.Open(ctx, *dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	svc := appservices.NewRecallService(sqlite.NewTrajectoryRepository(db), nil, nil, nil, nil)
	res, err := svc.ListSessions(ctx, &query.ListSessionsQuery{
		Filter: entities.RecallFilter{Harness: *harness, Repo: *repoFilter},
		Limit:  *limit,
		Offset: *offset,
	})
	if err != nil {
		return err
	}
	for _, s := range res.Sessions {
		_, _ = fmt.Fprintf(a.stdout, "%s  %-11s %4d turns  %s  %s\n",
			s.StartedAt.UTC().Format("2006-01-02"), s.Harness, s.TurnCount, s.SessionID, s.FirstPrompt)
	}
	_, _ = fmt.Fprintf(a.stdout, "showing %d of %d sessions\n", len(res.Sessions), res.Total)
	return nil
}

func (a *App) runScan(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("scan", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	dbPath := fs.String("db", cfg.DBPath, "SQLite trajectory store path")
	ignoreCase := fs.Bool("i", false, "case-insensitive literal match")
	ctxChars := fs.Int("context", 100, "surrounding context characters")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 2 {
		return fmt.Errorf("usage: traj-rec scan [--db PATH] [-i] <needle> <session_id>")
	}
	db, err := sqlite.Open(ctx, *dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	svc := appservices.NewRecallService(sqlite.NewTrajectoryRepository(db), nil, nil, nil, nil)
	res, err := svc.ScanSession(ctx, &query.ScanSessionQuery{
		Needle:       fs.Arg(0),
		SessionID:    fs.Arg(1),
		IgnoreCase:   *ignoreCase,
		ContextChars: *ctxChars,
	})
	if err != nil {
		return err
	}
	if len(res.Matches) == 0 {
		_, _ = fmt.Fprintf(a.stdout, "no matches for %q in %s\n", res.Needle, res.SessionID)
		return nil
	}
	for _, m := range res.Matches {
		_, _ = fmt.Fprintf(a.stdout, "[%s] %s seq%d\n  → get %s --from %d --to %d\n%s\n---\n",
			m.Timestamp.UTC().Format(time.RFC3339), m.BlockType, m.Seq,
			m.SessionID, max(0, m.Seq-3), m.Seq+3, strings.TrimSpace(m.Excerpt))
	}
	return nil
}

func (a *App) runStatus(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	dbPath := fs.String("db", cfg.DBPath, "SQLite trajectory store path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := sqlite.Open(ctx, *dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	svc := appservices.NewRecallService(sqlite.NewTrajectoryRepository(db), nil, nil, nil, nil)
	st, err := svc.Status(ctx)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(a.stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(st)
}

func (a *App) runMCP(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("mcp", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	rf := bindRetrievalFlags(fs, cfg)
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := sqlite.Open(ctx, rf.dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	svc, _, _, _, err := rf.buildRecallService(cfg, repo, nil)
	if err != nil {
		return err
	}
	srv := mcp.NewServer(svc, rf.policy())
	return srv.ServeStdio(ctx, os.Stdin, a.stdout)
}

func (a *App) runServe(ctx context.Context, args []string) error {
	cfg := config.DefaultConfig()
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(a.stderr)
	rf := bindRetrievalFlags(fs, cfg)
	addr := fs.String("addr", cfg.HTTPAddr, "HTTP listen address")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := sqlite.Open(ctx, rf.dbPath)
	if err != nil {
		return err
	}
	defer func() { _ = db.Close() }()

	repo := sqlite.NewTrajectoryRepository(db)
	svc, _, _, _, err := rf.buildRecallService(cfg, repo, nil)
	if err != nil {
		return err
	}
	srv := rest.NewServer(svc, rf.policy())
	_, _ = fmt.Fprintf(a.stderr, "traj-rec REST server listening on %s (db=%s)\n", *addr, rf.dbPath)
	return http.ListenAndServe(*addr, srv.Handler())
}
