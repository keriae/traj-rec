# Evaluation Suite (`eval/`)

This directory contains the complete, reproducible benchmark harness and verified JSONL hit logs for evaluating `traj-rec` on [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval) (**6 subsets, 676 questions, 3 languages**).

## Files

### Core Benchmark Harness
- `score.py`: Verbatim Apache-2.0 official scorer from `huggingface/recall-eval`.
- `export_traces.py`: Converts `recall-eval` Parquet traces into `.funes.jsonl` turn files with exact `source_message_index` provenance.
- `run_eval.py`: End-to-end driver orchestrating `traj-rec index`, Tier-Selective `traj-rec embed`, `traj-rec eval`, and `score.py`.
- `summarize.py`: Aggregates all `eval/results/*.jsonl` files into Markdown tables and `eval/results/summary.json`.

### Ablation, QPP, & Statistical Verification Suite
- `tois_revision_verify.py`: **Master single-command verification script** recomputing all manuscript tables directly from disk (`eval/results/r2_tois/tois_verified_r3.json`), including online Graded Adaptive ($\tau_c = 0.80, 0.82$), 60-test joint Holm–Bonferroni randomization tests, matched pre-`f40ead5` ablations, binary-novelty `nDCG@8` + monotonic `ho-nDCG@8`, positional bias Kendall's $\tau$, strict-`pre` downstream QA buckets, and token/latency accounting.
- `hybrid_escalation_eval.py`: Computes tie-aware AUROC/AUPRC, 10-bin ECE/Brier, pure tie-averaged escalation curves ($\text{AUMC}_{0..25}$ / selective risk $\text{AURC}_{0..25}$), calibrated unweighted LOSO & 5-fold logistic gates, online scalar thresholds, and out-of-fold LOSO quantile threshold transfer (`eval/results/r2_tois/hybrid_escalation_eval.json`).
- `run_tois_round2.py`: Executes controlled Round-2 ablations (unhandicapped `Qwen3-4B no-ctx`, 6-subset forward-only $\alpha_{\text{bwd}}=0$, hard session quotas $C_s$, $2\times 2$ Prompt $\times$ `[ctx]` factorial, 3-family cross-model sweep, candidate order permutations, and graded-confidence QPP logging) with deterministic `--embed-cache`.
- `tois_metrics_master.py`, `tois_stats_full.py`, `significance.py`, `enforce_pre_dedup.py`: Statistical testing (`paired_randomization_test`, `holm_bonferroni`, `bootstrap_ci`) and pre-populated deduplication verification.
- `echo_bias_audit.py`: Corpus-wide audit of same-session primary inversions and user-role Query-Question Echo Bias on `funes v1.14.0`.
- `run_tois_ablations.py`, `run_round1_revisions.py`, `adaptive_calibration.py`, `error_analysis.py`: Component/MRL/pool-depth ablations, binary adaptive calibration, and 24-miss taxonomy export.
- `downstream_qa_v2.py` (and legacy `downstream_qa.py`): Normalized 10k-char context downstream grounded QA across two cross-family Readers judged by `gemini-4-neon` with inter-judge $\kappa$ audit.
- `results/`: Complete verified JSONL hit logs, `*.meta.json` telemetry, `r1_revisions/`, and `r2_tois/` master JSON archives.

## One-Command Verification of All Manuscript Numbers & Figures

```bash
# Recompute all QPP / escalation metrics and master verification archive directly from disk
python3 eval/hybrid_escalation_eval.py
python3 eval/tois_revision_verify.py

# Regenerate all vector PDF figures directly from verified JSON archives
python3 figures/generate_figures.py
```

## Reproducing All Benchmarks

```bash
# 1. Build traj-rec
make build

# 2. Download recall-eval dataset & external traces
./data/download.sh ./data/recall-eval

# 3. Run full pipeline (index -> tier-selective embed -> eval -> score -> summarize)
python3 eval/run_eval.py \
  --bin ./bin/traj-rec \
  --data ./data/recall-eval \
  --work ./tmp-eval \
  --results ./eval/results \
  --stage all

# 4. Score any individual run with the official scorer
python3 eval/score.py \
  ./data/recall-eval/funes-memory/questions.jsonl \
  ./eval/results/funes-memory__hybrid-gpt62sol-full.jsonl
```

## Configurations Benchmarked

| Config ID | Dense Vectors | Query Expander | Reranker | Notes |
|---|---|---|---|---|
| `bm25-noop` | None | None | None | SQLite FTS5 BM25 + ShareByType + Prose-Boost + Frame Promotion |
| `bm25-echo-debias` | None | None | Zero-LLM QA-Swap | Adjacent `(user, assistant)` echo-debiasing heuristic |
| `hybrid-noop` | `qwen3-emb@512d` (L1) | None | None | Hybrid BM25 + Exact Cosine over Tier-Selective L1 Matryoshka vectors |
| `hybrid-qwen3-rerank` | `qwen3-emb@512d` (L1) | None | `Qwen3-Reranker-4B` (`+ctx`) | `POST /v1/rerank` with Chat Template + Answer `<Instruct>` + `--rerank-ctx=true` (leakage ablation) |
| `qwen3_noctx_pre` | `qwen3-emb@512d` (L1) | None | `Qwen3-Reranker-4B` (`no-ctx`) | Unhandicapped self-hosted 4B pointwise baseline (`--rerank-ctx=false`, 0.779 macro MRR) |
| `rankgpt_generic` | `qwen3-emb@512d` (L1) | None | `deepseek-v4.1-flash` (`disabled`) | Standard relevance-only RankGPT prompt (`--reranker llm-generic`) for $2\times 2$ factorial |
| `s1_fwd_065_000` / `ds41_fwdOnly_Cs0` | `qwen3-emb@512d` (L1) | None | None / `deepseek-v4.1-flash` | Forward-only Exchange-Frame Promotion (`--frame-fwd 0.65 --frame-bwd 0.0`) |
| `hybrid-ds41flash-nothink` | `qwen3-emb@512d` (L1) | None | `deepseek-v4.1-flash` (`disabled`) | Zero-thinking Listwise LLM reranking (production speed × accuracy sweet spot) |
| `paired_adaptive` | `qwen3-emb@512d` (L1) | Binary gate (2.8%) | `ds41-flash` $\to$ `gpt-6.2-sol` | Binary verbalized confidence adaptive escalation (`confident=false`) |
| `ds41nt_graded_qpp` | `qwen3-emb@512d` (L1) | Graded gate ($\tau_c=0.80, 0.82$) | `ds41-flash` $\to$ `gpt-6.2-sol` | Calibrated 0–100 graded confidence + Stage-1/2 QPP telemetry (17.0% esc., 0.950 macro MRR) |
| `hybrid-ds41flash-full` | `qwen3-emb@512d` (L1) | `deepseek-v4.1-flash` (`low`) | `deepseek-v4.1-flash` (`low`) | Full Multi-Query Expansion + Prose-Boost + Listwise LLM reranking |
| `hybrid-gpt62sol-full` | `qwen3-emb@512d` (L1) | `gpt-6.2-sol` (`low`) | `gpt-6.2-sol` (`low`) | Latest frontier OpenAI model full pipeline |
