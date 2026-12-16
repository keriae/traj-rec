#!/usr/bin/env python3
"""Run all Round-1 controlled experiments:
  1. Frame-deduplication controlled audit (pre vs incremental) across all 6 subsets (BM25 + Hybrid).
  2. Paired Adaptive Selective Escalation (temperature=0, --frame-dedup pre) across all 6 subsets,
     recording BOTH fast_hits and adaptive_hits from the exact same fast-path execution!
  3. Single-worker (workers=1) interactive MCP systems efficiency benchmark (p50/p95, stage breakdown,
     disk size, heap/sys RAM, token counts).
  4. Controlled RankGPT-generic vs Answer-Oriented listwise prompt baseline (funes-memory & sharegpt-zh).
  5. Clean Multi-Query vs Thinking Mode factorized isolation (funes-memory, fixed M=50).
  6. Directional frame weights (alpha_fwd, alpha_bwd) ablation (funes-memory).
  7. Complete swe-chat-zh M=40 & M=50 calibrated cells for Table 5.
"""
import argparse
import json
import os
import statistics
import subprocess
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


def score_hits_key(q_path: str, h_path: str, hits_field: str = "hits"):
    qs = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(h_path, encoding="utf-8") if l.strip()}
    ranks, ho_ranks = [], []
    for q in qs:
        gold = {(g["session_id"], g["message"]) for g in q["gold"]}
        r, rh = None, None
        for i, hit in enumerate((hs[q["id"]].get(hits_field) or [])[:8]):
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
        "p50_ms": meta.get("p50_total_ms", 0),
        "p95_ms": meta.get("p95_total_ms", 0),
        "avg_bm25_ms": round(meta.get("avg_bm25_ms", 0), 1),
        "avg_vec_ms": round(meta.get("avg_vec_ms", 0), 1),
        "avg_embed_q_ms": round(meta.get("avg_embed_q_ms", 0), 1),
        "avg_frame_ms": round(meta.get("avg_frame_ms", 0), 1),
        "avg_expand_ms": round(meta.get("avg_expand_ms", 0), 1),
        "avg_rerank_ms": round(meta.get("avg_rerank_ms", 0), 1),
        "avg_total_ms": round(meta.get("avg_total_ms", 0), 1),
        "fallbacks": meta.get("fallback_count", 0),
        "escalation_rate": round(meta.get("escalation_rate", 0), 4),
        "escalated_count": meta.get("escalated_count", 0),
        "fast_prompt_tokens": meta.get("fast_prompt_tokens", 0),
        "fast_completion_tokens": meta.get("fast_completion_tokens", 0),
        "deep_prompt_tokens": meta.get("deep_prompt_tokens", 0),
        "deep_completion_tokens": meta.get("deep_completion_tokens", 0),
        "heap_alloc_mb": round(meta.get("heap_alloc_mb", 0), 1),
        "sys_mem_mb": round(meta.get("sys_mem_mb", 0), 1),
    }


def run_eval(bin_path, db, qp, out, flags, skip=True):
    if skip and os.path.exists(out) and os.path.exists(out + ".meta.json"):
        print(f"  [cached] {os.path.basename(out)}", flush=True)
        return score_hits_key(qp, out)
    cmd = [bin_path, "eval", "--db", db, *flags, qp, out]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    sc = score_hits_key(qp, out)
    print(f"  => {os.path.basename(out)}: h1={sc['hit1']} f8={sc['found8']}/{sc['n']} MRR={sc['mrr']:.4f} hoMRR={sc['ho_mrr']:.4f} p50={sc['p50_ms']}ms esc={sc['escalation_rate']*100:.1f}% fb={sc['fallbacks']}", flush=True)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./bin/traj-rec")
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--results", default="./eval/results")
    args = ap.parse_args()

    rev_dir = os.path.join(args.results, "r1_revisions")
    os.makedirs(rev_dir, exist_ok=True)
    qmap = dict(SUBSETS)
    out_summary = {}

    # 1. Controlled Frame-Dedup Audit (pre vs incremental) across all 6 subsets (BM25 & Hybrid)
    print("\n=== [1] CONTROLLED FRAME-DEDUP AUDIT (pre vs incremental, all 6 subsets) ===", flush=True)
    out_summary["frame_dedup"] = {}
    for sid, qrel in SUBSETS:
        db = os.path.join(args.work, f"{sid}.db")
        qp = os.path.join(args.data, qrel)
        out_summary["frame_dedup"][sid] = {}
        for mode in ("pre", "incremental"):
            # BM25 only (workers=1 on small/medium or 4 on pi for speed; we do workers=1 separately in [2])
            f_bm25 = ["--no-vector", "--expander", "noop", "--reranker", "noop", "--frame-dedup", mode, "--pool", "32", "--max-candidates", "40", "--workers", "4"]
            out_summary["frame_dedup"][sid][f"bm25_{mode}"] = run_eval(args.bin, db, qp, os.path.join(rev_dir, f"{sid}__bm25_{mode}.jsonl"), f_bm25)
            f_hyb = [*EMB, "--expander", "noop", "--reranker", "noop", "--frame-dedup", mode, "--pool", "32", "--max-candidates", "40", "--workers", "4"]
            out_summary["frame_dedup"][sid][f"hybrid_{mode}"] = run_eval(args.bin, db, qp, os.path.join(rev_dir, f"{sid}__hybrid_{mode}.jsonl"), f_hyb)

    # 2. Single-Worker (workers=1) Interactive Systems Efficiency Benchmark (funes-memory, swe-chat-zh, thomasmustier-pi)
    print("\n=== [2] SINGLE-WORKER INTERACTIVE SYSTEMS BENCHMARK (workers=1) ===", flush=True)
    out_summary["systems_w1"] = {}
    for sid in ["funes-memory", "swe-chat-zh", "thomasmustier-pi-sessions"]:
        db = os.path.join(args.work, f"{sid}.db")
        qp = os.path.join(args.data, qmap[sid])
        db_mb = round(os.path.getsize(db) / (1024 * 1024), 1)
        out_summary["systems_w1"][sid] = {"db_disk_mb": db_mb}
        out_summary["systems_w1"][sid]["bm25_w1"] = run_eval(
            args.bin, db, qp, os.path.join(rev_dir, f"{sid}__sys_bm25_w1.jsonl"),
            ["--no-vector", "--expander", "noop", "--reranker", "noop", "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "1"],
        )
        out_summary["systems_w1"][sid]["hybrid_w1"] = run_eval(
            args.bin, db, qp, os.path.join(rev_dir, f"{sid}__sys_hybrid_w1.jsonl"),
            [*EMB, "--expander", "noop", "--reranker", "noop", "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "1"],
        )

    # 3. Directional Frame Weights (alpha_fwd, alpha_bwd) Ablation on funes-memory
    print("\n=== [3] DIRECTIONAL FRAME WEIGHTS ABLATION (funes-memory) ===", flush=True)
    out_summary["alpha_weights"] = {}
    db_fm = os.path.join(args.work, "funes-memory.db")
    qp_fm = os.path.join(args.data, qmap["funes-memory"])
    for label, fwd, bwd in [("fwd065_bwd035", 0.65, 0.35), ("sym050_050", 0.50, 0.50), ("fwd065_only", 0.65, 0.0), ("bwd_heavy_035_065", 0.35, 0.65)]:
        out_summary["alpha_weights"][label] = run_eval(
            args.bin, db_fm, qp_fm, os.path.join(rev_dir, f"funes-memory__alpha_{label}.jsonl"),
            [*EMB, "--expander", "noop", "--reranker", "noop", "--frame-dedup", "pre", "--frame-fwd", str(fwd), "--frame-bwd", str(bwd), "--pool", "32", "--max-candidates", "40", "--workers", "4"],
        )

    # 4. Controlled RankGPT-Generic vs Answer-Oriented Listwise Prompt Baseline (funes-memory & sharegpt-zh)
    print("\n=== [4] RANKGPT-GENERIC LISTWISE BASELINE (funes-memory & sharegpt-zh) ===", flush=True)
    out_summary["rankgpt_generic"] = {}
    for sid in ["funes-memory", "sharegpt-zh"]:
        db = os.path.join(args.work, f"{sid}.db")
        qp = os.path.join(args.data, qmap[sid])
        out_summary["rankgpt_generic"][sid] = run_eval(
            args.bin, db, qp, os.path.join(rev_dir, f"{sid}__rankgpt_generic.jsonl"),
            [*EMB, "--expander", "noop", "--reranker", "llm-generic", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "12"],
        )

    # 5. Clean Multi-Query vs Thinking Mode Factorized Isolation (funes-memory, M=50, pre dedup)
    print("\n=== [5] MULTI-QUERY vs THINKING ISOLATION (funes-memory, fixed M=50) ===", flush=True)
    out_summary["mq_vs_thinking"] = {}
    for label, exp_mode, think_mode in [
        ("1q_nothink_M50", "noop", "disabled"),
        ("1q_think_low_M50", "noop", "low"),
        ("4q_nothink_M50", "llm", "disabled"),
    ]:
        out_summary["mq_vs_thinking"][label] = run_eval(
            args.bin, db_fm, qp_fm, os.path.join(rev_dir, f"funes-memory__{label}.jsonl"),
            [*EMB, "--expander", exp_mode, "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", think_mode, "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "50", "--workers", "12"],
        )

    # 6. Complete swe-chat-zh M=40 & M=50 calibrated cells (pre dedup, temperature=0)
    print("\n=== [6] SWE-CHAT-ZH M=40 & M=50 CALIBRATED CELLS ===", flush=True)
    db_zh = os.path.join(args.work, "swe-chat-zh.db")
    qp_zh = os.path.join(args.data, qmap["swe-chat-zh"])
    out_summary["swe_zh_pool"] = {
        "M40": run_eval(args.bin, db_zh, qp_zh, os.path.join(rev_dir, "swe-chat-zh__cal_M40.jsonl"),
            [*EMB, "--expander", "noop", "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "12"]),
        "M50": run_eval(args.bin, db_zh, qp_zh, os.path.join(rev_dir, "swe-chat-zh__cal_M50.jsonl"),
            [*EMB, "--expander", "noop", "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", "disabled", "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "50", "--workers", "12"]),
    }

    # 7. Strictly Paired Adaptive Selective Escalation across ALL 6 subsets (temperature=0, --frame-dedup pre)
    # Logs BOTH fast_hits and adaptive hits from the EXACT SAME fast-path execution -> ZERO confound!
    print("\n=== [7] STRICTLY PAIRED ADAPTIVE ESCALATION (all 6 subsets, temp=0, frame-dedup=pre) ===", flush=True)
    out_summary["paired_adaptive"] = {}
    for sid, qrel in SUBSETS:
        db = os.path.join(args.work, f"{sid}.db")
        qp = os.path.join(args.data, qrel)
        out = os.path.join(rev_dir, f"{sid}__paired_adaptive.jsonl")
        sc_adap = run_eval(
            args.bin, db, qp, out,
            [*EMB, "--expander", "noop", "--reranker", "llm", "--model", "deepseek-v4.1-flash", "--thinking", "disabled",
             "--adaptive", "--deep-model", "gpt-6.2-sol", "--deep-thinking", "low", "--deep-max-candidates", "50",
             "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "12"],
        )
        sc_fast = score_hits_key(qp, out, hits_field="fast_hits")
        out_summary["paired_adaptive"][sid] = {"fast": sc_fast, "adaptive": sc_adap}
        print(f"    [PAIRED {sid}] fast MRR={sc_fast['mrr']:.4f} (f8={sc_fast['found8']}) -> adaptive MRR={sc_adap['mrr']:.4f} (f8={sc_adap['found8']}) | esc={sc_adap['escalated_count']}/{sc_adap['n']} ({sc_adap['escalation_rate']*100:.1f}%)", flush=True)

    summary_path = os.path.join(rev_dir, "round1_revisions_summary.json")
    with open(summary_path, "w", encoding="utf-8") as wf:
        json.dump(out_summary, wf, indent=2)
    print(f"\nSaved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
