# Architecture (`traj-rec`)

`traj-rec` is organized around a clean, layered architecture with strict inward dependency boundaries, combined with the verbatim append-only coding-agent trajectory paradigm pioneered by [`huggingface/funes`](https://github.com/huggingface/funes).

## Layering & Dependency Direction

```text
                ┌──────────────────────────────────────────────┐
                │            Interface Layer                   │
                │   CLI  ·  MCP (JSON-RPC stdio)  ·  REST API  │
                └──────────────────────┬───────────────────────┘
                                       ▼
                ┌──────────────────────────────────────────────┐
                │           Application Layer (CQRS)           │
                │  Commands · Queries · DTOs · Mappers · Svcs  │
                └──────────────────────┬───────────────────────┘
                                       ▼
                ┌──────────────────────────────────────────────┐
                │               Domain Layer                   │
                │  Entities · Validated Wrappers · Events ·    │
                │  Pure Domain Services · Repository Ports     │
                └──────────────────────▲───────────────────────┘
                                       │ (implements ports)
                ┌──────────────────────┴───────────────────────┐
                │           Infrastructure Layer               │
                │  SQLite FTS5 + Exact Vector · OpenAI-compatible  │
                │  Qwen3-Reranker · Parsers · Config · Slog    │
                └──────────────────────────────────────────────┘
```

1. **Domain Layer (`internal/domain/`)** has **zero external infrastructure imports** (only Go stdlib + `google/uuid`).
   - **Aggregate Root**: `Session` enforces turn provenance, computes opening prompts & timestamps, owns derived `ValidatedChunk`s, and raises immutable `DomainEvent`s (`SessionIngestedEvent`).
   - **Compile-Time Validation Wrappers**: `ValidatedSession` and `ValidatedChunk` guarantee that no unvalidated aggregate can cross the `TrajectoryRepository` write boundary.
   - **Pure Domain Services**:
     - `Chunker`: deterministic base64 `data:` URI elision, `[tool_use]`/`[tool_result]` rendering, Unicode rune splitting (`1200`/`150`), and lossless `Stitch()`.
     - `ExchangeFrameResolver`: $O(\log T)$ binary-search resolution of the Exchange Frame $[p, a, n]$ (`IsHumanPrompt` skips `tool_result` user turns and 10 scaffolding prefixes; `IsAssistantProse` requires non-empty `text` blocks) plus explicit `pre` and `incremental` deduplicated rendering (`AttachFramesWithMode`).
     - `FusionEngine`: weighted Reciprocal Rank Fusion ($k=60$, retaining longest byte-length chunk per turn), canonical-priority `ShareByType` round-robin allocation, **Prose-Boost** (`0.9 w_j` text lane), directional **Exchange-Frame Candidate Promotion** ($\alpha_{\text{fwd}}=0.65$, $\alpha_{\text{bwd}} \in [0, 0.35]$ with explicit zero-weight preservation), two-pass per-session quota admission (`TopMWithQuota`), and zero-LLM `EchoDebiasAdjacentQA`.
2. **Application Layer (`internal/application/`)** implements **CQRS**:
   - **Write side**: `IngestionService` (`IngestSessionCommand`, `EmbedPendingCommand` with strict L1 → L2 → L3 **Tier-Selective Embedding**).
   - **Read side**: `RecallService` (5-stage retrieval + Stage-1 post-RRF QPP and Stage-1/2 disagreement telemetry) and **`AdaptiveRecallService`** (calibrated graded-confidence online escalation with threshold $\tau_c \in (0, 1]$ or binary fallback $\tau_c \le 0$, paired `fast_hits` capture, conditional deep pool expansion $M \ge M_{\text{deep}}$, and graceful fallback to fast results on deep-tier errors).
   - **Mappers**: isolate domain models from external DTOs and render the stable agent-facing output contract (`→ get` drill-downs and `↳ [role text seqN]` frames).
3. **Infrastructure Layer (`internal/infrastructure/`)** implements Domain Ports via the **Strategy Pattern**:
   - **Persistence & Search (`db/sqlite`)**: SQLite (`modernc.org/sqlite`) with WAL mode, multilingual stopword-filtered CJK-bigram + code-identifier FTS5 BM25 tokenizer (28 longest tokens), bounded top-N FTS5 CTE subquery (`max(512, 16P)` unfiltered; `[512, 2048]` filtered), bounded 256-session LRU turn cache with UTF-8-safe 2 KB `tool_result` trimming, O(1) cached `HasVectors`/`hasBlockType` short-circuiting, and multi-core $O(|\mathcal{U}_{\text{emb}}| \log P)$ min-heap exact cosine similarity over L2-normalized Matryoshka vectors (with dynamic prefix dimension $d'$).
   - **Pluggable Retrieval Strategies (`retrieval`)**:
     - `QueryExpander`: `NoopExpander` | `LLMQueryExpander` (3 complementary queries; propagates API/JSON errors for fallback telemetry while degrading gracefully to `[q]`).
     - `Reranker`: `NoopReranker` | `EchoDebiasReranker` | `QwenHTTPReranker` (`POST /v1/rerank` with official Qwen3-Reranker Chat Template + Answer `<Instruct>`, `--rerank-ctx` defaulting to `false`) | `ListwiseLLMReranker` (Answer-Oriented & RankGPT-Generic listwise reranking with `ClipHeadTail`, `--llm-ctx=auto`, `temperature=0` for `thinking: {type: disabled}`, `reasoning_effort: low`, conservative graded 0–100 confidence parsing, and order-permutation support).
     - `Embedder`: `NoopEmbedder` | `HTTPEmbedder` (`POST /v1/embeddings` with Matryoshka dimension truncation & unit L2 normalization) | `CachedEmbedder` (deterministic `--embed-cache` JSONL wrapper).
4. **Interface Layer (`internal/interface/`)**:
   - `cli`: full operational CLI (`index`, `embed`, `recall`, `get`, `scan`, `sessions`, `status`, `eval`, `mcp`, `serve`) where `--conf-threshold > 0` automatically enables `--graded-conf` in `buildAdapters`.
   - `mcp`: JSON-RPC 2.0 stdio server with `DisallowUnknownFields` strict schema validation.
   - `api/rest`: `net/http` REST server mapping domain sentinel errors (`ErrSessionNotFound` → 404, `ErrValidation` → 400).
