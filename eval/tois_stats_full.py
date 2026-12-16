#!/usr/bin/env python3
"""Comprehensive statistical analysis:
  1. Per-subset & pooled paired randomization tests (10,000 perms) + Holm-Bonferroni correction.
  2. Strict hit_only significance tests across all 676 questions.
  3. Complete consecutive-tier significance table (including Adaptive -> DS-v4.1 full).
  4. Paired Cohen's d effect sizes, Win/Loss/Tie counts, and 95% bootstrap CI on Delta found@8.
  5. Controlled pre-vs-incremental frame-dedup comparison across all 6 subsets.
"""
import json
import math
import os
import random
import statistics
import sys

from significance import bootstrap_ci, holm_bonferroni, load_per_question, paired_randomization_test

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl", "funes-memory/recall.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl", "sharegpt-en/recall.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl", "sharegpt-zh/recall.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl", "swe-chat-zh/recall.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl", "swe-chat-pt/recall.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", "thomasmustier-pi-sessions/recall.jsonl"),
]


def paired_cohens_d(xs, ys):
    diffs = [y - x for x, y in zip(xs, ys)]
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    return round(m / sd, 4) if sd > 0 else 0.0


def win_loss_tie(xs, ys):
    w = sum(1 for x, y in zip(xs, ys) if y > x + 1e-9)
    l = sum(1 for x, y in zip(xs, ys) if y < x - 1e-9)
    t = len(xs) - w - l
    return {"win": w, "loss": l, "tie": t}


def main():
    root, res_dir, funes_dir, out_json = sys.argv[1:5]
    rev_dir = os.path.join(res_dir, "r1_revisions")

    # Map every system cleanly (using strict --frame-dedup pre for BM25/Hybrid/Paired-Fast/Paired-Adaptive!)
    sys_paths = {
        "funes-repro": lambda sid, frel: os.path.join(funes_dir, frel),
        "bm25-pre": lambda sid, _: os.path.join(rev_dir, f"{sid}__bm25_pre.jsonl"),
        "bm25-inc": lambda sid, _: os.path.join(rev_dir, f"{sid}__bm25_incremental.jsonl"),
        "hybrid-pre": lambda sid, _: os.path.join(rev_dir, f"{sid}__hybrid_pre.jsonl"),
        "hybrid-inc": lambda sid, _: os.path.join(rev_dir, f"{sid}__hybrid_incremental.jsonl"),
        "qwen3-rerank": lambda sid, _: os.path.join(res_dir, f"{sid}__hybrid-qwen3-rerank.jsonl"),
        "ds41-nothink-pre": lambda sid, _: os.path.join(rev_dir, f"{sid}__paired_adaptive.jsonl"),  # fast_hits field
        "adaptive-pre": lambda sid, _: os.path.join(rev_dir, f"{sid}__paired_adaptive.jsonl"),      # hits field
        "ds41-full": lambda sid, _: os.path.join(res_dir, f"{sid}__hybrid-ds41flash-full.jsonl"),
        "gpt62-full": lambda sid, _: os.path.join(res_dir, f"{sid}__hybrid-gpt62sol-full.jsonl"),
    }

    def load_sys(sname, sid, qpath, hpath, hit_only=False):
        qs = [json.loads(l) for l in open(qpath, encoding="utf-8") if l.strip()]
        hs = {json.loads(l)["id"]: json.loads(l) for l in open(hpath, encoding="utf-8") if l.strip()}
        field = "fast_hits" if sname == "ds41-nothink-pre" else "hits"
        out = {}
        for q in qs:
            gold = {(g["session_id"], g["message"]) for g in q["gold"]}
            rank = None
            for i, hit in enumerate((hs[q["id"]].get(field) or [])[:8]):
                chk = hit[:1] if hit_only else hit
                if any((x["session_id"], x["message"]) in gold for x in chk):
                    rank = i
                    break
            out[q["id"]] = {
                "hit1": 1.0 if rank == 0 else 0.0,
                "found8": 1.0 if rank is not None else 0.0,
                "mrr": 0.0 if rank is None else 1.0 / (rank + 1),
                "chars": hs[q["id"]].get("chars", 0),
            }
        return out

    full_data, ho_data = {}, {}
    for sname, pfn in sys_paths.items():
        full_data[sname], ho_data[sname] = {}, {}
        for sid, qrel, frel in SUBSETS:
            qp = os.path.join(root, qrel)
            hp = pfn(sid, frel)
            full_data[sname][sid] = load_sys(sname, sid, qp, hp, hit_only=False)
            ho_data[sname][sid] = load_sys(sname, sid, qp, hp, hit_only=True)

    # Compute macro & pooled summaries
    summaries = {}
    print("=== CONTROLLED 6-SUBSET MACRO & POOLED SUMMARIES (ALL WITH STRICT PRE DEDUP EXCEPT *-inc) ===")
    for sname in sys_paths:
        m_mrrs, m_h1s, m_f8s, m_ho_mrrs, m_p50s = [], [], [], [], []
        p_mrrs, p_h1s, p_f8s, p_ho_mrrs = [], [], [], []
        per_sub = {}
        for sid, _, _ in SUBSETS:
            rows = [full_data[sname][sid][qid] for qid in sorted(full_data[sname][sid])]
            hrows = [ho_data[sname][sid][qid] for qid in sorted(ho_data[sname][sid])]
            sm = statistics.mean(r["mrr"] for r in rows)
            sh1 = statistics.mean(r["hit1"] for r in rows)
            sf8 = statistics.mean(r["found8"] for r in rows)
            shom = statistics.mean(r["mrr"] for r in hrows)
            sp50 = statistics.median(r["chars"] for r in rows) / 1000.0
            m_mrrs.append(sm); m_h1s.append(sh1); m_f8s.append(sf8); m_ho_mrrs.append(shom); m_p50s.append(sp50)
            p_mrrs.extend(r["mrr"] for r in rows); p_h1s.extend(r["hit1"] for r in rows)
            p_f8s.extend(r["found8"] for r in rows); p_ho_mrrs.extend(r["mrr"] for r in hrows)
            per_sub[sid] = {
                "n": len(rows), "hit1": int(sum(r["hit1"] for r in rows)), "found8": int(sum(r["found8"] for r in rows)),
                "mrr": round(sm, 4), "ho_found8": int(sum(r["found8"] for r in hrows)), "ho_mrr": round(shom, 4), "p50_k": round(sp50, 2)
            }
        summaries[sname] = {
            "macro_mrr": round(statistics.mean(m_mrrs), 4),
            "macro_hit1": round(statistics.mean(m_h1s), 4),
            "macro_found8": round(statistics.mean(m_f8s), 4),
            "macro_ho_mrr": round(statistics.mean(m_ho_mrrs), 4),
            "macro_p50_k": round(statistics.mean(m_p50s), 2),
            "pooled_mrr": round(statistics.mean(p_mrrs), 4),
            "pooled_mrr_ci95": bootstrap_ci(p_mrrs),
            "pooled_hit1": round(statistics.mean(p_h1s), 4),
            "pooled_found8": round(statistics.mean(p_f8s), 4),
            "pooled_ho_mrr": round(statistics.mean(p_ho_mrrs), 4),
            "per_subset": per_sub,
            "_p_mrr": p_mrrs, "_p_h1": p_h1s, "_p_f8": p_f8s, "_p_ho_mrr": p_ho_mrrs,
        }
        s = summaries[sname]
        print(f"  {sname:18s} | Macro MRR={s['macro_mrr']:.4f} f@8={s['macro_found8']*100:.1f}% hoMRR={s['macro_ho_mrr']:.4f} | Pooled MRR={s['pooled_mrr']:.4f} {s['pooled_mrr_ci95']} f@8={s['pooled_found8']*100:.1f}%")

    # Pairwise family with Holm-Bonferroni across ALL pairs & metrics, effect sizes, W/L/T, and delta-f8 95% CI
    pairs = [
        ("funes-repro", "bm25-pre"),
        ("funes-repro", "hybrid-pre"),
        ("funes-repro", "hybrid-inc"),
        ("funes-repro", "qwen3-rerank"),
        ("funes-repro", "ds41-nothink-pre"),
        ("funes-repro", "adaptive-pre"),
        ("funes-repro", "ds41-full"),
        ("funes-repro", "gpt62-full"),
        ("bm25-pre", "bm25-inc"),
        ("hybrid-pre", "hybrid-inc"),
        ("bm25-pre", "hybrid-pre"),
        ("hybrid-pre", "qwen3-rerank"),
        ("qwen3-rerank", "ds41-nothink-pre"),
        ("ds41-nothink-pre", "adaptive-pre"),
        ("adaptive-pre", "ds41-full"),
        ("ds41-full", "gpt62-full"),
        ("adaptive-pre", "gpt62-full"),
    ]
    pair_rows = []
    all_raw_ps = []
    for a, b in pairs:
        sa, sb = summaries[a], summaries[b]
        pm = paired_randomization_test(sa["_p_mrr"], sb["_p_mrr"])
        pho = paired_randomization_test(sa["_p_ho_mrr"], sb["_p_ho_mrr"])
        pf8 = paired_randomization_test(sa["_p_f8"], sb["_p_f8"])
        df8_vals = [y - x for x, y in zip(sa["_p_f8"], sb["_p_f8"])]
        df8_ci = bootstrap_ci(df8_vals)
        all_raw_ps.extend([pm, pho, pf8])
        pair_rows.append({
            "a": a, "b": b,
            "d_mrr": round(sb["pooled_mrr"] - sa["pooled_mrr"], 4),
            "cohens_d_mrr": paired_cohens_d(sa["_p_mrr"], sb["_p_mrr"]),
            "wlt_mrr": win_loss_tie(sa["_p_mrr"], sb["_p_mrr"]),
            "p_mrr": pm,
            "d_ho_mrr": round(sb["pooled_ho_mrr"] - sa["pooled_ho_mrr"], 4),
            "p_ho_mrr": pho,
            "d_f8": round(sb["pooled_found8"] - sa["pooled_found8"], 4),
            "d_f8_ci95": df8_ci,
            "p_f8": pf8,
        })
    # Joint family-wise Holm-Bonferroni across ALL 51 tests (17 pairs x 3 metrics)
    adj_all = holm_bonferroni(all_raw_ps)
    print("\n=== PAIRWISE TESTS (17 PAIRS x 3 METRICS = 51 TESTS, JOINT HOLM-BONFERRONI FWER) ===")
    for i, r in enumerate(pair_rows):
        r["p_mrr_holm"] = round(adj_all[3*i], 6)
        r["p_ho_mrr_holm"] = round(adj_all[3*i + 1], 6)
        r["p_f8_holm"] = round(adj_all[3*i + 2], 6)
        w = r["wlt_mrr"]
        print(f"  {r['a']:16s} -> {r['b']:16s} | dMRR={r['d_mrr']:+.4f} (d={r['cohens_d_mrr']:+.2f}, p={r['p_mrr_holm']:.4f}, W/L/T={w['win']}/{w['loss']}/{w['tie']}) | d_hoMRR={r['d_ho_mrr']:+.4f} (p={r['p_ho_mrr_holm']:.4f}) | dF8={r['d_f8']*100:+.1f}pp {r['d_f8_ci95']}")

    # Per-subset paired randomization tests vs funes-repro
    per_subset_sig = {}
    for sid, _, _ in SUBSETS:
        per_subset_sig[sid] = {}
        base_mrr = [full_data["funes-repro"][sid][qid]["mrr"] for qid in sorted(full_data["funes-repro"][sid])]
        for sname in ["hybrid-pre", "qwen3-rerank", "ds41-nothink-pre", "adaptive-pre", "ds41-full", "gpt62-full"]:
            sys_mrr = [full_data[sname][sid][qid]["mrr"] for qid in sorted(full_data[sname][sid])]
            p = paired_randomization_test(base_mrr, sys_mrr)
            per_subset_sig[sid][sname] = {"d_mrr": round(statistics.mean(sys_mrr) - statistics.mean(base_mrr), 4), "p_raw": round(p, 5)}

    clean_sum = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in summaries.items()}
    with open(out_json, "w", encoding="utf-8") as wf:
        json.dump({"summaries": clean_sum, "pairwise_51_holm": pair_rows, "per_subset_vs_funes": per_subset_sig}, wf, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
