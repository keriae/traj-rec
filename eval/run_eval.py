#!/usr/bin/env python3
"""End-to-end evaluation harness for traj-rec over huggingface/recall-eval.

Usage:
  python3 eval/run_eval.py --bin ./bin/traj-rec --data ./data/recall-eval \
    --work ./tmp-eval --results ./eval/results --stage all
"""
import argparse
import os
import subprocess
import sys
import time

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl", "funes-memory/sessions.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl", "sharegpt/sessions-en.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl", "sharegpt/sessions-zh.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl", "swe-chat/sessions-pt.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl", "swe-chat/sessions-zh.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", "thomasmustier-pi-sessions/sessions.jsonl"),
]

EMBED_TENANT = os.environ.get("TRAJ_REC_EMBED_TENANT", "")
RERANK_TENANT = os.environ.get("TRAJ_REC_RERANK_TENANT", EMBED_TENANT)
EMBED_FLAGS = ["--embed-model", "qwen3-emb", "--embed-dim", "512"] + (["--embed-tenant", EMBED_TENANT] if EMBED_TENANT else [])
RERANK_TENANT_FLAGS = (["--rerank-tenant", RERANK_TENANT] if RERANK_TENANT else [])

# Systematic ablation matrix using latest models (configured via env / ~/.codex).
CONFIGS = {
    "bm25-noop": [
        "--no-vector", "--expander", "noop", "--reranker", "noop",
        "--pool", "32", "--max-candidates", "40", "--workers", "8",
    ],
    "bm25-echo-debias": [
        "--no-vector", "--expander", "noop", "--reranker", "echo-debias",
        "--pool", "32", "--max-candidates", "40", "--workers", "8",
    ],
    "hybrid-noop": [
        *EMBED_FLAGS,
        "--expander", "noop", "--reranker", "noop",
        "--pool", "32", "--max-candidates", "40", "--workers", "8",
    ],
    "hybrid-qwen3-rerank": [
        *EMBED_FLAGS,
        "--expander", "noop", "--reranker", "qwen-http",
        "--rerank-model", "qwen3-rerank", *RERANK_TENANT_FLAGS, "--rerank-ctx",
        "--pool", "32", "--max-candidates", "40", "--workers", "10",
    ],
    "hybrid-ds41flash-nothink": [
        *EMBED_FLAGS,
        "--expander", "noop", "--reranker", "llm",
        "--model", "deepseek-v4.1-flash", "--thinking", "disabled",
        "--pool", "32", "--max-candidates", "40", "--workers", "12",
    ],
    "hybrid-ds41flash-full": [
        *EMBED_FLAGS,
        "--expander", "llm", "--reranker", "llm",
        "--model", "deepseek-v4.1-flash", "--thinking", "low",
        "--pool", "32", "--max-candidates", "50", "--workers", "12",
    ],
    "hybrid-gpt62sol-full": [
        *EMBED_FLAGS,
        "--expander", "llm", "--reranker", "llm",
        "--model", "gpt-6.2-sol", "--thinking", "low",
        "--pool", "32", "--max-candidates", "50", "--workers", "12",
    ],
}


def run_cmd(cmd: list[str], env: dict | None = None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./bin/traj-rec")
    ap.add_argument("--data", required=True, help="Path to recall-eval dataset checkout")
    ap.add_argument("--work", required=True, help="Scratch dir for exported turns & SQLite DBs")
    ap.add_argument("--results", default="./eval/results")
    ap.add_argument("--sets", nargs="*", default=[s[0] for s in SUBSETS])
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS.keys()))
    ap.add_argument("--stage", choices=["index", "embed", "eval", "all"], default="all")
    ap.add_argument("--embed-tier", default="text")
    ap.add_argument("--embed-workers", type=int, default=8)
    args = ap.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(args.work, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)
    selected = [s for s in SUBSETS if s[0] in set(args.sets)]

    for sid, qrel, srel in selected:
        db_path = os.path.join(args.work, f"{sid}.db")
        turns_dir = os.path.join(args.work, "turns", sid)

        if args.stage in ("index", "all"):
            if not os.path.isdir(turns_dir) or not os.listdir(turns_dir):
                run_cmd([sys.executable, os.path.join(script_dir, "export_traces.py"),
                         args.data, os.path.join(args.data, srel), turns_dir])
            run_cmd([args.bin, "index", "--db", db_path, turns_dir])

        if args.stage in ("embed", "all"):
            run_cmd([
                args.bin, "embed", "--db", db_path,
                "--max-tier", args.embed_tier,
                *EMBED_FLAGS,
                "--batch", "64",
                "--workers", str(args.embed_workers),
            ])

        if args.stage in ("eval", "all"):
            q_path = os.path.join(args.data, qrel)
            for cfg_name in args.configs:
                out_path = os.path.join(args.results, f"{sid}__{cfg_name}.jsonl")
                t0 = time.time()
                run_cmd([args.bin, "eval", "--db", db_path, *CONFIGS[cfg_name], q_path, out_path])
                print(f"=== SCORE {sid} / {cfg_name} ({time.time()-t0:.1f}s) ===", flush=True)
                run_cmd([sys.executable, os.path.join(script_dir, "score.py"), q_path, out_path])

    if args.stage in ("eval", "all"):
        run_cmd([sys.executable, os.path.join(script_dir, "summarize.py"), args.data, args.results, *args.configs])


if __name__ == "__main__":
    main()
