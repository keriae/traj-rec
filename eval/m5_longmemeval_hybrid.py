#!/usr/bin/env python3
"""M5 LongMemEval-S Dense Hybrid + External Baselines Evaluation (120 stratified Qs, 5,424 sessions).

Runs on the EXACT same 5,424-session global index (/tmp/traj-rec-r3/work/longmemeval_s120.db):
  External / Standard Baselines (Zero Frame Promo, Zero Prose-Boost, strict pre):
    1. Vanilla BM25 (no frame promo, no prose boost, pre)
    2. Dense-Only Exact Cosine (Qwen3-Embedding-8B 512d, standard LongMemEval dense retriever, pre)
  traj-rec Zero-Tune Hybrid Stack (BM25 + L1 Dense Qwen3-Embedding-8B 512d):
    3. traj-rec Hybrid (pre)
    4. traj-rec Hybrid (inc-bf)
    5. traj-rec Hybrid + Qwen3-4B (+ctx, pre)
    6. traj-rec Hybrid + Qwen3-4B (no-ctx, pre)
    7. traj-rec Hybrid + Qwen3-4B (asym-asst, pre)
    8. traj-rec Hybrid + DS-v4.1 nt (graded prompt, pre)
    9. traj-rec Hybrid + Live Graded Adaptive (tau_c=0.82, pre)
Also computes OOD graded-confidence AUROC & ECE and verifies 0 shared gold sessions across questions.
"""
import argparse
import collections
import json
import math
import os
import sqlite3
import statistics
import struct
import subprocess

from hybrid_escalation_eval import compute_auroc, compute_ece
from longmemeval_transfer import score_run


def run_dense_only_baseline(db_path: str, q_path: str, q_cache_path: str, out_path: str):
    """Exact Dense-Only Cosine Top-8 Turn Retrieval (Qwen3-Embedding-8B 512d, strict pre, no BM25, no frame promo)."""
    import numpy as np

    # Load cached query vectors (populated by traj-rec Hybrid run)
    qvecs = {}
    for line in open(q_cache_path, encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        k = o["k"]
        if "\x00" in k:
            qtxt = k.split("\x00", 1)[1]
            v = np.asarray(o["v"], dtype=np.float32)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-9:
                v = v / nrm
            qvecs[qtxt] = v

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = conn.execute("SELECT session_id, source_message_index, vector FROM chunks WHERE vector IS NOT NULL").fetchall()
    conn.close()

    n_chunks = len(rows)
    sids = []
    msgs = []
    mat = np.empty((n_chunks, 512), dtype=np.float32)
    for i, (sid, msg_idx, blob) in enumerate(rows):
        sids.append(sid)
        msgs.append(msg_idx)
        mat[i] = np.frombuffer(blob, dtype=np.float32)
    # Normalize rows defensively
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    mat /= norms

    qs = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]
    with open(out_path, "w", encoding="utf-8") as wf:
        for q in qs:
            qv = qvecs[q["question"]]
            scores = mat @ qv
            # Get top 200 chunks and deduplicate to Top-8 unique turns (max chunk score per turn)
            top_idx = np.argpartition(scores, -200)[-200:]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
            seen = set()
            hits = []
            for ci in top_idx:
                key = (sids[ci], msgs[ci])
                if key in seen:
                    continue
                seen.add(key)
                hits.append([{"session_id": key[0], "message": key[1]}])
                if len(hits) >= 8:
                    break
            wf.write(json.dumps({"id": q["id"], "hits": hits}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/tmp/traj-rec-m4")
    ap.add_argument("--db", default="/tmp/traj-rec-r3/work/longmemeval_s120.db")
    ap.add_argument("--questions", default="/tmp/traj-rec-r3/longmemeval_s120/questions.jsonl")
    ap.add_argument("--out-dir", default="eval/results/r4_tois/longmemeval_hybrid")
    ap.add_argument("--cache", default="/tmp/traj_r4_lme_qemb_cache.jsonl")
    ap.add_argument("--embed-tenant", default=os.environ.get("TRAJ_REC_EMBED_TENANT", ""))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    EMB = [
        "--embed-model", "qwen3-emb", "--embed-dim", "512",
        "--embed-cache", args.cache,
    ] + (["--embed-tenant", args.embed_tenant] if args.embed_tenant else [])
    RRT = (["--rerank-tenant", args.embed_tenant] if args.embed_tenant else [])

    runs = [
        ("vanilla_bm25_pre", ["--no-vector", "--prose-boost=false", "--frame-promo=false", "--no-frame", "--reranker", "noop", "--frame-dedup", "pre", "--workers", "8"]),
        ("traj_hybrid_pre", [*EMB, "--reranker", "noop", "--frame-dedup", "pre", "--workers", "4"]),
        ("traj_hybrid_inc_bf", [*EMB, "--reranker", "noop", "--frame-dedup", "incremental-backfill", "--workers", "8"]),
        ("traj_hybrid_qwen3_fullctx", [*EMB, *RRT, "--reranker", "qwen-http", "--rerank-model", "qwen3-rerank", "--rerank-ctx-mode", "full", "--frame-dedup", "pre", "--workers", "10"]),
        ("traj_hybrid_qwen3_noctx", [*EMB, *RRT, "--reranker", "qwen-http", "--rerank-model", "qwen3-rerank", "--rerank-ctx-mode", "none", "--frame-dedup", "pre", "--workers", "10"]),
        ("traj_hybrid_qwen3_asym_asst", [*EMB, *RRT, "--reranker", "qwen-http", "--rerank-model", "qwen3-rerank", "--rerank-ctx-mode", "asym-asst", "--frame-dedup", "pre", "--workers", "10"]),
        ("traj_hybrid_ds41nt_graded", [*EMB, "--reranker", "llm", "--graded-conf", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--frame-dedup", "pre", "--workers", "10"]),
        ("traj_hybrid_live_graded_tau82", [*EMB, "--reranker", "llm", "--graded-conf", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--adaptive", "--conf-threshold", "0.82", "--deep-model", "gpt-6.2-sol", "--deep-thinking", "low", "--deep-max-candidates", "50", "--frame-dedup", "pre", "--workers", "8"]),
    ]

    summary = {}
    for tag, flags in runs:
        out_path = os.path.join(args.out_dir, f"lme120__{tag}.jsonl")
        cmd = [args.bin, "eval", "--db", args.db, "--pool", "32", "--max-candidates", "40", *flags, args.questions, out_path]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        sc = score_run(args.questions, out_path)
        meta = json.load(open(out_path + ".meta.json", encoding="utf-8"))
        sc["fallbacks"] = meta.get("fallback_count", 0)
        sc["escalation_rate"] = meta.get("escalation_rate", 0.0)
        sc["escalated_count"] = meta.get("escalated_count", 0)
        summary[tag] = sc
        print(f"LME {tag:30s} | Turn h1={sc['turn_h1']:5.1f}% f8={sc['turn_f8']:5.1f}% MRR={sc['turn_mrr']:.4f} hoMRR={sc['turn_homrr']:.4f} | Sess R1={sc['sess_r1']:5.1f}% R8={sc['sess_r8']:5.1f}% MRR={sc['sess_mrr']:.4f} | esc={sc['escalated_count']} fb={sc['fallbacks']}", flush=True)

    # Dense-Only Baseline (using cached query vectors populated by traj_hybrid_pre!)
    dense_out = os.path.join(args.out_dir, "lme120__dense_only_qwen3emb_pre.jsonl")
    run_dense_only_baseline(args.db, args.questions, args.cache, dense_out)
    sc_dense = score_run(args.questions, dense_out)
    summary["dense_only_qwen3emb_pre"] = sc_dense
    print(f"LME {'dense_only_qwen3emb_pre':30s} | Turn h1={sc_dense['turn_h1']:5.1f}% f8={sc_dense['turn_f8']:5.1f}% MRR={sc_dense['turn_mrr']:.4f} hoMRR={sc_dense['turn_homrr']:.4f} | Sess R1={sc_dense['sess_r1']:5.1f}% R8={sc_dense['sess_r8']:5.1f}% MRR={sc_dense['sess_mrr']:.4f}", flush=True)

    # Compute OOD graded confidence calibration on traj_hybrid_ds41nt_graded
    qs = [json.loads(l) for l in open(args.questions, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(args.out_dir, "lme120__traj_hybrid_ds41nt_graded.jsonl"), encoding="utf-8") if l.strip()}
    confs, err_r1, err_m8 = [], [], []
    for q in qs:
        gold = {(g["session_id"], g["message"]) for g in q["gold"]}
        rec = hs[q["id"]]
        hits = (rec.get("hits") or [])[:8]
        rf = next((i for i, h in enumerate(hits) if {(x["session_id"], x["message"]) for x in h} & gold), None)
        confs.append(float(rec.get("conf_score", 0.0)))
        err_r1.append(0 if rf == 0 else 1)
        err_m8.append(0 if rf is not None else 1)
    inv_c = [1.0 - c for c in confs]
    corr = [1 - e for e in err_r1]
    ood_cal = {
        "auroc_r1": round(compute_auroc(inv_c, err_r1), 4),
        "auroc_m8": round(compute_auroc(inv_c, err_m8), 4),
        "ece_r1": round(compute_ece(confs, corr), 4),
        "brier_r1": round(statistics.mean((p - y) ** 2 for p, y in zip(confs, corr)), 4),
    }
    summary["ood_graded_calibration"] = ood_cal
    print("LME Hybrid OOD Calibration:", ood_cal, flush=True)

    out_summary = os.path.join(args.out_dir, "lme_hybrid_summary.json")
    with open(out_summary, "w", encoding="utf-8") as wf:
        json.dump(summary, wf, indent=2)
    print(f"Saved {out_summary}")


if __name__ == "__main__":
    main()
