#!/usr/bin/env python3
"""Run factorized ablations, Matryoshka dimension study, pool-size sensitivity,
Qwen3 template ablation, and Confidence-Gated Adaptive Selective Escalation across all 6 subsets."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl"),
]

EMBED_TENANT = os.environ.get("TRAJ_REC_EMBED_TENANT", "")
RERANK_TENANT = os.environ.get("TRAJ_REC_RERANK_TENANT", EMBED_TENANT)
EMB = ["--embed-model", "qwen3-emb", "--embed-dim", "512"] + (["--embed-tenant", EMBED_TENANT] if EMBED_TENANT else [])
RRT = (["--rerank-tenant", RERANK_TENANT] if RERANK_TENANT else [])


def score_file(q_path: str, h_path: str):
    qs = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(h_path, encoding="utf-8") if l.strip()}
    ranks, ho_ranks = [], []
    for q in qs:
        gold = {(g["session_id"], g["message"]) for g in q["gold"]}
        r, rh = None, None
        for i, hit in enumerate(hs[q["id"]]["hits"][:8]):
            if r is None and any((x["session_id"], x["message"]) in gold for x in hit):
                r = i
            if rh is None and hit and (hit[0]["session_id"], hit[0]["message"]) in gold:
                rh = i
        ranks.append(r)
        ho_ranks.append(rh)
    n = len(ranks)
    found = [r for r in ranks if r is not None]
    ho_found = [r for r in ho_ranks if r is not None]
    meta = json.load(open(h_path + ".meta.json", encoding="utf-8")) if os.path.exists(h_path + ".meta.json") else {}
    return {
        "n": n,
        "hit1": sum(r == 0 for r in found),
        "hit5": sum(r < 5 for r in found),
        "found8": len(found),
        "mrr": round(sum(1.0 / (r + 1) for r in found) / n, 4),
        "ho_found8": len(ho_found),
        "ho_mrr": round(sum(1.0 / (r + 1) for r in ho_found) / n, 4),
        "p50_k": round(statistics.median(l["chars"] for l in hs.values()) / 1000.0, 2),
        "avg_retrieve_ms": round(meta.get("avg_retrieve_ms", 0.0), 1),
        "avg_rerank_ms": round(meta.get("avg_rerank_ms", 0.0), 1),
        "escalation_rate": round(meta.get("escalation_rate", 0.0), 4),
        "escalated_count": meta.get("escalated_count", 0),
    }


def run_eval(bin_path: str, db_path: str, q_path: str, out_path: str, flags: list[str], skip_existing: bool):
    if skip_existing and os.path.exists(out_path) and os.path.exists(out_path + ".meta.json"):
        print(f"  [cached] {os.path.basename(out_path)}", flush=True)
        return score_file(q_path, out_path)
    cmd = [bin_path, "eval", "--db", db_path, *flags, q_path, out_path]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    sc = score_file(q_path, out_path)
    print(f"  => {os.path.basename(out_path)}: h1={sc['hit1']} f8={sc['found8']}/{sc['n']} MRR={sc['mrr']:.4f} hoMRR={sc['ho_mrr']:.4f} rerank={sc['avg_rerank_ms']:.0f}ms esc={sc['escalation_rate']*100:.1f}%", flush=True)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./bin/traj-rec")
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--results", default="./eval/results")
    ap.add_argument("--suite", choices=["ablations", "mrl", "pool", "qwen_tpl", "adaptive", "all"], default="all")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    args = ap.parse_args()

    abl_dir = os.path.join(args.results, "ablations")
    os.makedirs(abl_dir, exist_ok=True)
    summary = {}
    qmap = dict(SUBSETS)

    # 1. Factorized Component Ablation (funes-memory & swe-chat-zh)
    if args.suite in ("ablations", "all"):
        summary["factorized"] = {}
        for sid in ["funes-memory", "swe-chat-zh"]:
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qmap[sid])
            summary["factorized"][sid] = {}
            variants = {
                "noop_no_prose": [*EMB, "--expander", "noop", "--reranker", "noop", "--prose-boost=false", "--pool", "32", "--max-candidates", "40", "--workers", "8"],
                "noop_no_frame": [*EMB, "--expander", "noop", "--reranker", "noop", "--frame-promo=false", "--pool", "32", "--max-candidates", "40", "--workers", "8"],
                "noop_no_both":  [*EMB, "--expander", "noop", "--reranker", "noop", "--prose-boost=false", "--frame-promo=false", "--pool", "32", "--max-candidates", "40", "--workers", "8"],
                "ds41_no_prose": [*EMB, "--expander", "noop", "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--prose-boost=false", "--pool", "32", "--max-candidates", "40", "--workers", "12"],
                "ds41_no_frame": [*EMB, "--expander", "noop", "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--frame-promo=false", "--pool", "32", "--max-candidates", "40", "--workers", "12"],
                "ds41_no_both":  [*EMB, "--expander", "noop", "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--prose-boost=false", "--frame-promo=false", "--pool", "32", "--max-candidates", "40", "--workers", "12"],
                "ds41_bm25_only": ["--no-vector", "--expander", "noop", "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--pool", "32", "--max-candidates", "40", "--workers", "12"],
            }
            for name, flags in variants.items():
                out = os.path.join(abl_dir, f"{sid}__{name}.jsonl")
                summary["factorized"][sid][name] = run_eval(args.bin, db, qp, out, flags, args.skip_existing)

    # 2. Matryoshka Dimension Sensitivity Study (64, 128, 256, 512)
    if args.suite in ("mrl", "all"):
        summary["mrl"] = {}
        for sid in ["funes-memory", "swe-chat-zh"]:
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qmap[sid])
            summary["mrl"][sid] = {}
            for dim in [64, 128, 256, 512]:
                out = os.path.join(abl_dir, f"{sid}__mrl_{dim}d.jsonl")
                flags = [*EMB, "--query-vec-dim", str(dim), "--expander", "noop", "--reranker", "noop", "--pool", "32", "--max-candidates", "40", "--workers", "8"]
                summary["mrl"][sid][f"{dim}d"] = run_eval(args.bin, db, qp, out, flags, args.skip_existing)

    # 3. Candidate Pool Depth M Sensitivity (16, 24, 32, 40, 50) on funes-memory
    if args.suite in ("pool", "all"):
        summary["pool_M"] = {}
        db = os.path.join(args.work, "funes-memory.db")
        qp = os.path.join(args.data, qmap["funes-memory"])
        for m in [16, 24, 32, 40, 50]:
            out = os.path.join(abl_dir, f"funes-memory__pool_M{m}.jsonl")
            flags = [*EMB, "--expander", "noop", "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--pool", "32", "--max-candidates", str(m), "--workers", "12"]
            summary["pool_M"][f"M={m}"] = run_eval(args.bin, db, qp, out, flags, args.skip_existing)

    # 4. Qwen3-Reranker-4B Template & Context Ablation (funes-memory & sharegpt-zh)
    if args.suite in ("qwen_tpl", "all"):
        summary["qwen_tpl"] = {}
        for sid in ["funes-memory", "sharegpt-zh"]:
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qmap[sid])
            summary["qwen_tpl"][sid] = {}
            qvars = {
                "qwen3_raw_noctx": [*EMB, "--expander", "noop", "--reranker", "qwen-http", "--rerank-model", "qwen3-rerank", *RRT, "--rerank-raw", "--rerank-ctx=false", "--pool", "32", "--max-candidates", "40", "--workers", "10"],
                "qwen3_tpl_noctx": [*EMB, "--expander", "noop", "--reranker", "qwen-http", "--rerank-model", "qwen3-rerank", *RRT, "--rerank-ctx=false", "--pool", "32", "--max-candidates", "40", "--workers", "10"],
            }
            for name, flags in qvars.items():
                out = os.path.join(abl_dir, f"{sid}__{name}.jsonl")
                summary["qwen_tpl"][sid][name] = run_eval(args.bin, db, qp, out, flags, args.skip_existing)

    # 5. Confidence-Gated Adaptive Selective Escalation across ALL 6 subsets (676 Qs)
    if args.suite in ("adaptive", "all"):
        summary["adaptive"] = {}
        for sid, qrel in SUBSETS:
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qrel)
            out = os.path.join(args.results, f"{sid}__hybrid-adaptive.jsonl")
            flags = [
                *EMB,
                "--expander", "noop", "--reranker", "llm",
                "--model", "deepseek-v4.1-flash", "--thinking", "disabled",
                "--adaptive", "--deep-model", "gpt-6.2-sol", "--deep-thinking", "low", "--deep-max-candidates", "50",
                "--pool", "32", "--max-candidates", "40", "--workers", "12",
            ]
            summary["adaptive"][sid] = run_eval(args.bin, db, qp, out, flags, args.skip_existing)

    out_json = os.path.join(abl_dir, f"tois_{args.suite}_summary.json")
    with open(out_json, "w", encoding="utf-8") as wf:
        json.dump(summary, wf, indent=2)
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
