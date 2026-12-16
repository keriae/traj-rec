# traj-rec

**Verbatim, Answer-Oriented Trajectory Recall Engine for Coding Agents.**

[![Go Version](https://img.shields.io/badge/Go-1.22%2B-00ADD8?logo=go)](https://go.dev/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/recall--eval-0.961%20MRR%20%7C%2097.7%25%20found%408-2C7A7B)](eval/README.md)

`traj-rec` builds on the verbatim append-only coding-agent memory paradigm pioneered by [`huggingface/funes`](https://github.com/huggingface/funes) to deliver high-precision trajectory retrieval across coding-agent sessions. It resolves four structural bottlenecks we diagnosed on [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval):

1. **Query-Question Echo Bias & Cross-Hit Frame Stripping** — prevents semantic rankers from ranking the user's original past question above the answering turn.
2. **Prose Dilution & Tier Imbalance** — dedicates a **Prose-Boost (`--type text`)** lane and **Tier-Selective Matryoshka Embedding** (L1 `text`/`thinking` dense vectors + full L1–L3 BM25, cutting embedding compute by 79% across 815k chunks).
3. **Frame-Blind Reranking & Qwen3 Template Collapse** — promotes Exchange Frame turns `[p, a, n]` into the candidate pool *before* reranking, and provides pluggable Answer-Oriented rerankers (zero-LLM `EchoDebias`, `Qwen3-Reranker-4B` with official Chat Template + Answer `<Instruct>`, zero-thinking `deepseek-v4.1-flash`, and `gpt-6.2-sol`).
4. **Anti-Leakage Lexical Divergence** — optional LLM Multi-Query Expansion (`q0` original + keywords + answer-hypothesis + paraphrase).

---

## Benchmark Results on `huggingface/recall-eval` (All 6 Subsets, 676 Questions)

All results below were executed natively by `./bin/traj-rec eval` and scored verbatim by the official [`eval/score.py`](eval/score.py). Complete JSONL logs live in [`eval/results/`](eval/results/).

| System / Configuration (strict `pre` dedup) | `FM` (240) | `SG-EN` (100) | `SG-ZH` (100) | `SW-ZH` (100) | `SW-PT` (36) | `PI` (100) | **6-Set `found@8`** | **6-Set MRR** | **Pooled MRR** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 + `bge-v2-m3` (reported) | 69 / 140 / `0.391` | 38 / 96 / `0.624` | 40 / 96 / `0.626` | 26 / 75 / `0.440` | 16 / 29 / `0.575` | 37 / 74 / `0.491` | 80.0% | `0.525` | — |
| `funes v1.14.0` (reported) | 117 / 196 / `0.593` | 49 / 99 / `0.699` | 23 / 98 / `0.535` | 50 / 88 / `0.642` | 18 / 33 / `0.660` | 38 / 87 / `0.543` | 90.9% | `0.612` | — |
| `funes v1.14.0` (reproduced) | 114 / 198 / `0.588` | 49 / 98 / `0.694` | 23 / 98 / `0.535` | 46 / 87 / `0.609` | 18 / 32 / `0.654` | 40 / 87 / `0.565` | 90.2% | `0.608` | `0.599` |
| `traj-rec` BM25 (`pre` / `inc`) | 58 / 153 / `0.363` | 27 / 97 / `0.482` | 15 / 98 / `0.428` | 26 / 88 / `0.476` | 9 / 32 / `0.441` | 35 / 85 / `0.518` | 86.8% | `0.451` (`0.623`) | `0.434` (`0.583`) |
| `traj-rec` Hybrid (`pre` / `inc`) | 59 / 166 / `0.395` | 24 / 99 / `0.491` | 18 / 99 / `0.439` | 40 / 93 / `0.578` | 19 / 34 / `0.666` | 45 / 88 / `0.587` | 90.4% | `0.526` (`0.696`) | `0.485` (`0.638`) |
| `traj-rec` + `Qwen3-4B` (`+ctx`, `pre`) | 98 / 199 / `0.562` | 51 / 99 / `0.714` | 48 / 100 / `0.706` | 61 / 99 / `0.738` | 22 / 35 / `0.753` | 53 / 94 / `0.679` | 95.4% | `0.692` | `0.659` |
| `traj-rec` + **`Qwen3-4B` (`no-ctx`, `pre`)** | 118 / 198 / `0.622` | 69 / 99 / `0.816` | 70 / 99 / `0.825` | 69 / 99 / `0.808` | 29 / 35 / `0.860` | 63 / 93 / `0.741` | 95.0% | **`0.779`** | **`0.739`** |
| `traj-rec` + `DS-v4.1` no-think (`pre`) | 162 / 205 / `0.747` | 99 / 100 / `0.992` | **100 / 100 / `1.000`** | 90 / 99 / `0.943` | 32 / 35 / `0.921` | 89 / 95 / `0.912` | 96.1% | `0.919` | `0.883` |
| `traj-rec` + Binary Adap. (2.8% esc., `pre`) | 166 / 206 / `0.759` | 99 / 100 / `0.992` | **100 / 100 / `1.000`** | 91 / 100 / `0.953` | 32 / 35 / `0.921` | 91 / 97 / `0.932` | 96.7% | `0.926` | `0.892` |
| `traj-rec` + **Graded Adap. ($\tau_c=0.82$, 17.0%)** | 185 / 216 / `0.827` | 99 / 100 / `0.995` | **100 / 100 / `1.000`** | 93 / 100 / `0.963` | 34 / 35 / `0.958` | **94 / 98 / `0.956`** | 97.5% | **`0.950`** | **`0.924`** |
| `traj-rec` + `DS-v4.1` full (`pre`) | 176 / 216 / `0.803` | 98 / 100 / `0.985` | **100 / 100 / `1.000`** | **95 / 100 / `0.973`** | 34 / 35 / `0.958` | 93 / 97 / `0.946` | 97.4% | `0.944` | `0.914` |
| **`traj-rec` + `GPT-6.2-Sol` full (`pre`)** | **201 / 219 / `0.871`** | **100 / 100 / `1.000`** | **100 / 100 / `1.000`** | **95 / 100 / `0.973`** | **35 / 35 / `0.972`** | 93 / 98 / `0.948` | **97.7%** | **`0.961`** | **`0.941`** |

*(Cell format: `hit@1 / found@8 / MRR`, all primary rows verified under strict `funes`-identical `--frame-dedup pre`; parenthetical BM25/Hybrid MRRs show `--frame-dedup incremental`. Interactive `w=1` latency: 127–675 ms BM25 p50, 4–26 ms exact parallel cosine scan. Online Graded Adaptive at $\tau_c = 0.82$ escalates 17.0% of queries [saving 83.0% frontier calls], achieving 0.864 Rank-1 / 0.938 Miss@8 AUROC and ECE 0.076 with zero training data. On a 120-question normalized-context downstream grounded QA evaluation across two cross-family Readers judged by independent `gemini-4-neon` [$\kappa=0.706$, 0 parse failures], strict QA accuracy improves from 75.8%–77.5% for `funes v1.14.0` to **91.7%–93.3%** for `traj-rec`, $p_{\text{holm}} \le 0.0048$, with a -11.3 to -16.2 pp strict-`pre` Rank 2–8 placement cliff.)*

---

## Architecture

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the layered architecture diagram and retrieval pipeline details.

```text
traj-rec/
├── cmd/traj-rec/             # Composition root (CLI / MCP / REST entry point)
├── internal/
│   ├── domain/               # Core domain: Entities, Validated wrappers, Events, Services, Ports
│   ├── application/          # Commands, Queries, DTOs, Mappers, Application Services
│   ├── infrastructure/       # SQLite FTS5 + Exact Vector Index, OpenAI-compatible & Qwen3 adapters, Parsers
│   └── interface/            # CLI, JSON-RPC 2.0 MCP stdio server, REST API
├── data/                     # Dataset manifest, provenance & download script (links only)
├── eval/                     # Official scorer, export script, eval runner & verified JSONL results
├── figures/                  # Vector figure reproduction script (generate_figures.py) & vector figures
└── docs/ARCHITECTURE.md      # Architecture & pipeline guide
```

---

## Quick Start

```bash
# Build & run all unit/integration tests with race detector
make test-race
make build

# Index .funes.jsonl trajectory files into SQLite FTS5
./bin/traj-rec index --db ./my-memory.db ./path/to/turns/

# Optional: Tier-Selective L1 dense embeddings (skips bulky tool_result chunks)
./bin/traj-rec embed --db ./my-memory.db --max-tier text --embed-model qwen3-emb --embed-dim 512

# Recall (zero-LLM offline BM25+Vector, or plug in qwen-http / llm reranker)
./bin/traj-rec recall --db ./my-memory.db "why was ORT slower than torch on Mac?"
./bin/traj-rec recall --db ./my-memory.db --reranker llm --model deepseek-v4.1-flash --thinking disabled --frame-dedup pre "how was missing listen_port handled?"

# Self-hosted open-weight Qwen3-Reranker-4B (--rerank-ctx defaults to false to prevent Pointwise Context Leakage)
./bin/traj-rec recall --db ./my-memory.db --reranker qwen-http --rerank-ctx=false --frame-dedup pre "why did indexing rebuild?"

# Online Calibrated Graded-Confidence Adaptive Escalation (--conf-threshold auto-enables --graded-conf)
./bin/traj-rec recall --db ./my-memory.db --adaptive --conf-threshold 0.82 --reranker llm --model deepseek-v4.1-flash --thinking disabled --deep-model gpt-6.2-sol "what was the final benchmark verdict?"

# Compact host-agent preview mode, directional promotion tuning, per-session quota, & deterministic embed cache
./bin/traj-rec recall --db ./my-memory.db --oneline --frame-bwd 0.0 --max-per-session 0 --embed-cache /tmp/qemb.jsonl "how was retry handled?"

# Drill into verbatim turns or scan exact literals
./bin/traj-rec get --db ./my-memory.db <session_id> --from 8 --to 15
./bin/traj-rec scan --db ./my-memory.db "FtzDazGuard" <session_id>

# Expose as an MCP stdio server or JSON REST API
./bin/traj-rec mcp --db ./my-memory.db --reranker llm --model deepseek-v4.1-flash --thinking disabled
./bin/traj-rec serve --db ./my-memory.db --addr :8090
```

### Configuration

`traj-rec` reads credentials from environment variables (`TRAJ_REC_BASE_URL`, `TRAJ_REC_API_KEY` / `OPENAI_API_KEY`, `TRAJ_REC_TENANT`, `TRAJ_REC_RERANK_TENANT`, `TRAJ_REC_EMBED_TENANT`) and automatically falls back to local `~/.codex/auth.json` and `~/.codex/config.toml` when present. No credentials are ever stored in the repository.

---

## Reproducibility & Figures

This repository releases the complete open-source code, dataset manifests, archived official `funes v1.14.0` and `traj-rec` JSONL hit logs, statistical verification scripts, and vector figure generator accompanying our research paper:

```bash
# Install pinned Python dependencies
python3 -m pip install -r requirements.txt

# Verify all Go unit and integration tests with the race detector
make test-race vet build

# Recompute QPP / adaptive escalation metrics and full verification archive from disk
python3 eval/hybrid_escalation_eval.py
python3 eval/tois_r3_verify.py

# Regenerate vector PDF figures (figures/fig2..fig7.pdf)
make figures
```
