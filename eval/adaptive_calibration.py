#!/usr/bin/env python3
"""Evaluate Calibration (2x2 confusion matrix, precision/recall/F1, help/hurt/no-op)
and QPP Baselines (Stage-1 RRF margin, Stage-1 RRF entropy, Random, Oracle)
for Confidence-Gated Adaptive Selective Escalation across all 676 questions."""
import json
import os
import random
import statistics
import sys

from significance import paired_randomization_test

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl"),
]


def rr_of(hits, gold):
    for i, h in enumerate((hits or [])[:8]):
        if any((x["session_id"], x["message"]) in gold for x in h):
            return 1.0 / (i + 1), i
    return 0.0, None


def main():
    if len(sys.argv) < 5:
        raise SystemExit(f"usage: {sys.argv[0]} <recall_eval_root> <paired_adaptive_dir> <full_gpt62_dir> <out_json>")
    root, adap_dir, full_dir, out_json = sys.argv[1:5]

    rows = []
    for sid, qrel in SUBSETS:
        qs = [json.loads(l) for l in open(os.path.join(root, qrel), encoding="utf-8") if l.strip()]
        ap = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(adap_dir, f"{sid}__paired_adaptive.jsonl"), encoding="utf-8") if l.strip()}
        fp = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(full_dir, f"{sid}__hybrid-gpt62sol-full.jsonl"), encoding="utf-8") if l.strip()}
        for q in qs:
            gold = {(g["session_id"], g["message"]) for g in q["gold"]}
            a_rec = ap[q["id"]]
            fast_rr, fast_r = rr_of(a_rec.get("fast_hits") or a_rec["hits"], gold)
            adap_rr, adap_r = rr_of(a_rec["hits"], gold)
            deep_rr, deep_r = rr_of(fp[q["id"]]["hits"], gold)
            rows.append({
                "subset": sid,
                "id": q["id"],
                "kind": q.get("kind"),
                "escalated": bool(a_rec.get("escalated", False)),
                "fast_rr": fast_rr,
                "adap_rr": adap_rr,
                "deep_rr": deep_rr,
                "fast_h1": 1 if fast_r == 0 else 0,
                "adap_h1": 1 if adap_r == 0 else 0,
                "fast_f8": 1 if fast_r is not None else 0,
                "adap_f8": 1 if adap_r is not None else 0,
                "s1_margin": float(a_rec.get("s1_margin", 0.0)),
                "s1_entropy": float(a_rec.get("s1_entropy", 1.0)),
            })

    n = len(rows)
    esc_rows = [r for r in rows if r["escalated"]]
    k_esc = len(esc_rows)

    # 1. Confusion matrix for detecting Fast-Path Rank-1 Errors (fast_h1 == 0) & Miss@8 (fast_f8 == 0)
    def conf_metrics(err_fn):
        tp = sum(1 for r in rows if r["escalated"] and err_fn(r))
        fp = sum(1 for r in rows if r["escalated"] and not err_fn(r))
        fn = sum(1 for r in rows if not r["escalated"] and err_fn(r))
        tn = sum(1 for r in rows if not r["escalated"] and not err_fn(r))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    cm_r1 = conf_metrics(lambda r: r["fast_h1"] == 0)
    cm_m8 = conf_metrics(lambda r: r["fast_f8"] == 0)

    helped = sum(1 for r in esc_rows if r["adap_rr"] > r["fast_rr"] + 1e-9)
    hurt = sum(1 for r in esc_rows if r["adap_rr"] < r["fast_rr"] - 1e-9)
    noop = k_esc - helped - hurt
    miss_to_hit = sum(1 for r in esc_rows if r["fast_f8"] == 0 and r["adap_f8"] == 1)
    hit_to_miss = sum(1 for r in esc_rows if r["fast_f8"] == 1 and r["adap_f8"] == 0)

    # 2. Paired randomization test: Strictly Paired Fast vs Adaptive
    fast_rrs = [r["fast_rr"] for r in rows]
    adap_rrs = [r["adap_rr"] for r in rows]
    p_fast_vs_adap = paired_randomization_test(fast_rrs, adap_rrs, n_perm=10000)

    # 3. Matched-budget QPP Baselines at exact escalation budget k_esc (and swept budgets 5%, 10%, 15%, 20%)
    def eval_selector(selected_indices: set[int]):
        rrs = [rows[i]["deep_rr"] if i in selected_indices else rows[i]["fast_rr"] for i in range(n)]
        f8s = [1 if (rows[i]["deep_rr"] > 0 if i in selected_indices else rows[i]["fast_rr"] > 0) else 0 for i in range(n)]
        return round(statistics.mean(rrs), 4), round(statistics.mean(f8s), 4)

    def eval_baselines_at_k(k: int):
        # Lowest Stage-1 RRF margin
        idx_margin = set(sorted(range(n), key=lambda i: rows[i]["s1_margin"])[:k])
        # Highest Stage-1 RRF entropy
        idx_entropy = set(sorted(range(n), key=lambda i: -rows[i]["s1_entropy"])[:k])
        # Oracle: largest positive gain (deep_rr - fast_rr)
        idx_oracle = set(sorted(range(n), key=lambda i: -(rows[i]["deep_rr"] - rows[i]["fast_rr"]))[:k])
        # Random: mean over 500 draws
        rng = random.Random(42)
        rand_mrrs, rand_f8s = [], []
        for _ in range(500):
            s = set(rng.sample(range(n), k))
            rm, rf = eval_selector(s)
            rand_mrrs.append(rm)
            rand_f8s.append(rf)
        return {
            "k": k,
            "rate": round(k / n, 4),
            "random_mrr": round(statistics.mean(rand_mrrs), 4),
            "random_f8": round(statistics.mean(rand_f8s), 4),
            "s1_margin_mrr": eval_selector(idx_margin)[0],
            "s1_margin_f8": eval_selector(idx_margin)[1],
            "s1_entropy_mrr": eval_selector(idx_entropy)[0],
            "s1_entropy_f8": eval_selector(idx_entropy)[1],
            "oracle_mrr": eval_selector(idx_oracle)[0],
            "oracle_f8": eval_selector(idx_oracle)[1],
        }

    matched = eval_baselines_at_k(k_esc)
    sweep = [eval_baselines_at_k(int(round(n * p))) for p in (0.05, 0.10, 0.15, 0.20)]

    out = {
        "n": n,
        "escalated": k_esc,
        "escalation_rate": round(k_esc / n, 4),
        "paired_fast_mrr": round(statistics.mean(fast_rrs), 4),
        "paired_adap_mrr": round(statistics.mean(adap_rrs), 4),
        "paired_delta_mrr": round(statistics.mean(adap_rrs) - statistics.mean(fast_rrs), 4),
        "p_fast_vs_adap": round(p_fast_vs_adap, 6),
        "paired_fast_f8": round(statistics.mean(r["fast_f8"] for r in rows), 4),
        "paired_adap_f8": round(statistics.mean(r["adap_f8"] for r in rows), 4),
        "cm_rank1_error": cm_r1,
        "cm_miss8": cm_m8,
        "escalation_outcomes": {
            "helped_rr": helped,
            "hurt_rr": hurt,
            "unchanged_rr": noop,
            "miss_to_hit": miss_to_hit,
            "hit_to_miss": hit_to_miss,
        },
        "matched_budget_qpp": matched,
        "budget_sweep_qpp": sweep,
    }
    print(json.dumps(out, indent=2))
    with open(out_json, "w", encoding="utf-8") as wf:
        json.dump(out, wf, indent=2)
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
