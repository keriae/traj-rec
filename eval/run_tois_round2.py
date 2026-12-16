#!/usr/bin/env python3
"""Round-2 Controlled Experiments Suite (all verified --frame-dedup pre, fallbacks=0).

Experiments:
  stage0: Query-embedding cache warmup + Forward-only (0.65, 0.00) vs Default (0.65, 0.35)
          Stage-1 Hybrid across ALL 6 subsets (676 queries) with full classical QPP telemetry.
  stage1: Exp A — Unhandicapped Qwen3-Reranker-4B (no [ctx]) across ALL 6 subsets (676 queries).
  stage2: Exp B — 2x2 Factorial Prompt x [ctx] Ablation (funes-memory + sharegpt-zh).
  stage3: Exp C — Per-Session Quota-Bounded Pooling (C_s in {2,3,4,6,inf}) + Forward-Only End-to-End
          (funes-memory + swe-chat-zh).
  stage4: Exp D — 4-Family Cross-Model Generalization (DeepSeek, OpenAI, Google Gemini, ByteDance Seed)
          on funes-memory + swe-chat-zh under identical M=40 hybrid pool.
  stage5: Exp E — Positional Bias & Candidate Order-Sensitivity Audit (rrf, reverse, shuffle:42, shuffle:123).
  stage6: Exp F — Graded Verbalized Confidence (0-100) + Full Classical QPP + Stage-1/2 Disagreement
          across ALL 6 subsets (676 queries) for Hybrid Calibrated Escalation.
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys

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


def emb_flags(cache_path: str):
    fl = ["--embed-model", "qwen3-emb", "--embed-dim", "512"]
    if EMBED_TENANT:
        fl += ["--embed-tenant", EMBED_TENANT]
    if cache_path:
        fl += ["--embed-cache", cache_path]
    return fl


def rrt_flags():
    return ["--rerank-tenant", RERANK_TENANT] if RERANK_TENANT else []


def score_file(q_path: str, h_path: str):
    qs = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(h_path, encoding="utf-8") if l.strip()}
    rrs, ho_rrs, ndcgs, mg_recalls = [], [], [], []
    h1 = f8 = ho_f8 = 0
    unique_sess_vals = []
    for q in qs:
        gold = {(g["session_id"], g["message"]) for g in q["gold"]}
        rec = hs[q["id"]]
        if rec.get("s1_unique_sess"):
            unique_sess_vals.append(rec["s1_unique_sess"])
        hits = (rec.get("hits") or [])[:8]
        r, rh = None, None
        seen_gold = set()
        dcg = 0.0
        for i, hit in enumerate(hits):
            matched = {(x["session_id"], x["message"]) for x in hit} & gold
            new_matched = matched - seen_gold
            if matched and r is None:
                r = i
            if hit and (hit[0]["session_id"], hit[0]["message"]) in gold and rh is None:
                rh = i
            if new_matched:
                # Standard binary novelty relevance at hit rank i (identical to tois_metrics_master.py & Sec. 3.1)
                dcg += 1.0 / math.log2(i + 2)
                seen_gold |= new_matched
        # Ideal DCG@8 for binary novelty relevance (up to min(|gold|, 8) novel hits)
        idcg = sum(1.0 / math.log2(k + 2) for k in range(min(len(gold), 8)))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        ndcgs.append(ndcg)
        mg_recalls.append(len(seen_gold) / len(gold) if gold else 0.0)
        if r == 0:
            h1 += 1
        if r is not None:
            f8 += 1
            rrs.append(1.0 / (r + 1))
        else:
            rrs.append(0.0)
        if rh is not None:
            ho_f8 += 1
            ho_rrs.append(1.0 / (rh + 1))
        else:
            ho_rrs.append(0.0)
    n = len(qs)
    meta = json.load(open(h_path + ".meta.json", encoding="utf-8")) if os.path.exists(h_path + ".meta.json") else {}
    return {
        "n": n,
        "hit1": h1,
        "found8": f8,
        "mrr": round(statistics.mean(rrs), 4),
        "ho_found8": ho_f8,
        "ho_mrr": round(statistics.mean(ho_rrs), 4),
        "ndcg8": round(statistics.mean(ndcgs), 4),
        "mg_recall8": round(statistics.mean(mg_recalls), 4),
        "avg_u_m": round(statistics.mean(unique_sess_vals), 2) if unique_sess_vals else 0.0,
        "fallbacks": meta.get("fallback_count", 0),
        "p50_ms": meta.get("p50_total_ms", 0),
        "fast_prompt_tokens": meta.get("fast_prompt_tokens", 0),
        "fast_completion_tokens": meta.get("fast_completion_tokens", 0),
    }


def run_one(bin_path, db, qp, out, flags, skip=True):
    if skip and os.path.exists(out) and os.path.exists(out + ".meta.json"):
        meta = json.load(open(out + ".meta.json", encoding="utf-8"))
        if meta.get("fallback_count", 0) == 0:
            sc = score_file(qp, out)
            print(f"  [cached] {os.path.basename(out)}: h1={sc['hit1']} f8={sc['found8']}/{sc['n']} MRR={sc['mrr']:.4f} hoMRR={sc['ho_mrr']:.4f} nDCG={sc['ndcg8']:.4f} U_M={sc['avg_u_m']}", flush=True)
            return sc
    cmd = [bin_path, "eval", "--db", db, *flags, qp, out]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    sc = score_file(qp, out)
    if sc["fallbacks"] != 0:
        raise RuntimeError(f"Non-zero fallbacks ({sc['fallbacks']}) on {out}!")
    print(f"  => {os.path.basename(out)}: h1={sc['hit1']} f8={sc['found8']}/{sc['n']} MRR={sc['mrr']:.4f} hoMRR={sc['ho_mrr']:.4f} nDCG={sc['ndcg8']:.4f} U_M={sc['avg_u_m']} fb={sc['fallbacks']}", flush=True)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./bin/traj-rec")
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-dir", default="./eval/results/r2_tois")
    ap.add_argument("--cache", default="/tmp/traj_r2_qemb_cache.jsonl")
    ap.add_argument("--stages", default="all", help="comma-separated: stage0,stage1,stage2,stage3,stage4,stage5,stage6 or all")
    ap.add_argument("--summary-file", default="r2_summary.json")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wanted = set(args.stages.split(",")) if args.stages != "all" else {f"stage{i}" for i in range(7)}
    qmap = dict(SUBSETS)
    EMB = emb_flags(args.cache)
    RRT = rrt_flags()
    summary_path = os.path.join(args.out_dir, args.summary_file)
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}

    def save_summary():
        with open(summary_path, "w", encoding="utf-8") as wf:
            json.dump(summary, wf, indent=2)

    # STAGE 0: Warm query embedding cache + Forward-only (0.65, 0.00) vs Default (0.65, 0.35) Stage-1 across ALL 6 subsets
    if "stage0" in wanted:
        print("\n=== [STAGE 0] 6-SUBSET STAGE-1 DIRECTIONAL PROMOTION + QPP TELEMETRY ===", flush=True)
        summary.setdefault("stage0_fwd_vs_def", {})
        for sid, qrel in SUBSETS:
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qrel)
            summary["stage0_fwd_vs_def"].setdefault(sid, {})
            # Default (0.65, 0.35) with workers=4 to stay comfortably under 200 QPM on cold cache
            f_def = [*EMB, "--expander", "noop", "--reranker", "noop", "--frame-dedup", "pre",
                     "--frame-fwd", "0.65", "--frame-bwd", "0.35", "--pool", "32", "--max-candidates", "40", "--workers", "4"]
            summary["stage0_fwd_vs_def"][sid]["default_065_035"] = run_one(
                args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__s1_def_065_035.jsonl"), f_def)
            # Forward-only (0.65, 0.00) — instant from cache!
            f_fwd = [*EMB, "--expander", "noop", "--reranker", "noop", "--frame-dedup", "pre",
                     "--frame-fwd", "0.65", "--frame-bwd", "0.0", "--pool", "32", "--max-candidates", "40", "--workers", "8"]
            summary["stage0_fwd_vs_def"][sid]["fwd_only_065_000"] = run_one(
                args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__s1_fwd_065_000.jsonl"), f_fwd)
            save_summary()

    # STAGE 1 (Exp A): Unhandicapped Qwen3-Reranker-4B (no [ctx]) across ALL 6 subsets
    if "stage1" in wanted:
        print("\n=== [STAGE 1 / Exp A] UNHANDICAPPED QWEN3-RERANKER-4B (NO [ctx], ALL 6 SUBSETS) ===", flush=True)
        summary.setdefault("expA_qwen3_noctx", {})
        for sid, qrel in SUBSETS:
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qrel)
            fl = [*EMB, *RRT, "--expander", "noop", "--reranker", "qwen-http",
                  "--rerank-model", "qwen3-rerank", "--rerank-ctx=false",
                  "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "8"]
            summary["expA_qwen3_noctx"][sid] = run_one(
                args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__qwen3_noctx_pre.jsonl"), fl)
            save_summary()

    # STAGE 2 (Exp B): 2x2 Factorial Prompt x [ctx] Ablation (funes-memory + sharegpt-zh)
    if "stage2" in wanted:
        print("\n=== [STAGE 2 / Exp B] 2x2 FACTORIAL PROMPT x [ctx] ABLATION ===", flush=True)
        summary.setdefault("expB_prompt_x_ctx", {})
        for sid in ("funes-memory", "sharegpt-zh"):
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qmap[sid])
            summary["expB_prompt_x_ctx"].setdefault(sid, {})
            for name, rr_type, ctx_flag in [
                ("generic_noctx", "llm-generic", "false"),
                ("generic_ctx", "llm-generic", "true"),
                ("answer_noctx", "llm", "false"),
                ("answer_ctx", "llm", "true"),
            ]:
                fl = [*EMB, "--expander", "noop", "--reranker", rr_type, "--llm-ctx", ctx_flag,
                      "--model", "deepseek-v4.1-flash", "--thinking", "disabled",
                      "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "12"]
                summary["expB_prompt_x_ctx"][sid][name] = run_one(
                    args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__2x2_{name}.jsonl"), fl)
                save_summary()

    # STAGE 3 (Exp C): Session-Quota-Bounded Pooling (C_s in {2,3,4,6,0}) + Forward-Only End-to-End
    if "stage3" in wanted:
        print("\n=== [STAGE 3 / Exp C] SESSION-QUOTA POOLING & FORWARD-ONLY END-TO-END ===", flush=True)
        summary.setdefault("expC_quota_and_fwd", {})
        for sid in ("funes-memory", "swe-chat-zh"):
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qmap[sid])
            summary["expC_quota_and_fwd"].setdefault(sid, {})
            # Stage-1 unique sessions + MRR across C_s
            for cs in (2, 3, 4, 6, 0):
                fl_s1 = [*EMB, "--expander", "noop", "--reranker", "noop", "--frame-dedup", "pre",
                         "--pool", "32", "--max-candidates", "40", "--max-per-session", str(cs), "--workers", "8"]
                summary["expC_quota_and_fwd"][sid][f"s1_Cs{cs}"] = run_one(
                    args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__s1_Cs{cs}.jsonl"), fl_s1)
                fl_e2e = [*EMB, "--expander", "noop", "--reranker", "llm",
                          "--model", "deepseek-v4.1-flash", "--thinking", "disabled",
                          "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40",
                          "--max-per-session", str(cs), "--workers", "12"]
                summary["expC_quota_and_fwd"][sid][f"ds41_Cs{cs}"] = run_one(
                    args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__ds41_Cs{cs}.jsonl"), fl_e2e)
                save_summary()
            # Forward-only (0.65, 0.00) + C_s=3 and C_s=0 end-to-end
            for cs in (0, 3):
                fl_fwd = [*EMB, "--expander", "noop", "--reranker", "llm",
                          "--model", "deepseek-v4.1-flash", "--thinking", "disabled",
                          "--frame-dedup", "pre", "--frame-fwd", "0.65", "--frame-bwd", "0.0",
                          "--pool", "32", "--max-candidates", "40", "--max-per-session", str(cs), "--workers", "12"]
                summary["expC_quota_and_fwd"][sid][f"ds41_fwdOnly_Cs{cs}"] = run_one(
                    args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__ds41_fwdOnly_Cs{cs}.jsonl"), fl_fwd)
                save_summary()

    # STAGE 4 (Exp D): 4-Family Cross-Model Generalization (funes-memory + swe-chat-zh, identical M=40 pool)
    if "stage4" in wanted:
        print("\n=== [STAGE 4 / Exp D] 4-FAMILY CROSS-MODEL GENERALIZATION ===", flush=True)
        summary.setdefault("expD_cross_family", {})
        models = [
            ("ds41_nothink", "deepseek-v4.1-flash", "disabled"),
            ("ds41_low", "deepseek-v4.1-flash", "low"),
            ("gpt62_low", "gpt-6.2-sol", "low"),
            ("gemini4_hydrogen_low", "gemini-4-hydrogen", "low"),
            ("doubao21_nothink", "Doubao-Seed-2.1-pro", "disabled"),
        ]
        for sid in ("funes-memory", "swe-chat-zh"):
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qmap[sid])
            summary["expD_cross_family"].setdefault(sid, {})
            for tag, model, think in models:
                fl = [*EMB, "--expander", "noop", "--reranker", "llm",
                      "--model", model, "--thinking", think,
                      "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "10"]
                summary["expD_cross_family"][sid][tag] = run_one(
                    args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__fam_{tag}.jsonl"), fl)
                save_summary()

    # STAGE 5 (Exp E): Positional Bias & Candidate Order-Sensitivity Audit
    if "stage5" in wanted:
        print("\n=== [STAGE 5 / Exp E] POSITIONAL BIAS & ORDER-SENSITIVITY AUDIT ===", flush=True)
        summary.setdefault("expE_positional_bias", {})
        for sid in ("funes-memory", "swe-chat-zh"):
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qmap[sid])
            summary["expE_positional_bias"].setdefault(sid, {})
            for ord_name in ("rrf", "reverse", "shuffle:42", "shuffle:123"):
                safe = ord_name.replace(":", "_")
                fl = [*EMB, "--expander", "noop", "--reranker", "llm",
                      "--model", "deepseek-v4.1-flash", "--thinking", "disabled",
                      "--cand-order", ord_name, "--frame-dedup", "pre",
                      "--pool", "32", "--max-candidates", "40", "--workers", "12"]
                summary["expE_positional_bias"][sid][f"ds41_nt_{safe}"] = run_one(
                    args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__order_ds41nt_{safe}.jsonl"), fl)
                save_summary()
        # Also test reasoning model (gpt-6.2-sol low) reverse vs rrf on funes-memory
        db = os.path.join(args.work, "funes-memory.db")
        qp = os.path.join(args.data, qmap["funes-memory"])
        for ord_name in ("rrf", "reverse"):
            fl = [*EMB, "--expander", "noop", "--reranker", "llm",
                  "--model", "gpt-6.2-sol", "--thinking", "low",
                  "--cand-order", ord_name, "--frame-dedup", "pre",
                  "--pool", "32", "--max-candidates", "40", "--workers", "10"]
            summary["expE_positional_bias"]["funes-memory"][f"gpt62_low_{ord_name}"] = run_one(
                args.bin, db, qp, os.path.join(args.out_dir, f"funes-memory__order_gpt62_{ord_name}.jsonl"), fl)
            save_summary()

    # STAGE 6 (Exp F): Graded Confidence (0-100) + Full QPP + Stage-1/2 Disagreement across ALL 6 subsets
    if "stage6" in wanted:
        print("\n=== [STAGE 6 / Exp F] GRADED CONFIDENCE + FULL QPP ACROSS ALL 676 QUERIES ===", flush=True)
        summary.setdefault("expF_graded_conf", {})
        for sid, qrel in SUBSETS:
            db = os.path.join(args.work, f"{sid}.db")
            qp = os.path.join(args.data, qrel)
            fl = [*EMB, "--expander", "noop", "--reranker", "llm", "--graded-conf",
                  "--model", "deepseek-v4.1-flash", "--thinking", "disabled",
                  "--frame-dedup", "pre", "--pool", "32", "--max-candidates", "40", "--workers", "12"]
            summary["expF_graded_conf"][sid] = run_one(
                args.bin, db, qp, os.path.join(args.out_dir, f"{sid}__ds41nt_graded_qpp.jsonl"), fl)
            save_summary()

    print(f"\nALL SELECTED STAGES COMPLETE! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
