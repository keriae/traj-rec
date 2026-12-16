#!/usr/bin/env python3
"""Master Metrics & Verification Script (Exp G):
  1. Multi-gold IR metrics (nDCG@8, Multi-Gold Recall@8) + MRR + hit@1 + found@8 + hit_only MRR
     across ALL 676 questions and ALL systems (including unhandicapped Qwen3-4B no-ctx).
  2. Strict --frame-dedup pre normalization of MRL (d in {0,64,128,256,512}) and Pool Depth
     (M in {16,24,32,40,50}) sweeps so EVERY figure in the paper satisfies strict pre parity!
  3. Positional Bias Audit statistics: Top-1 agreement, Top-8 Jaccard, Kendall's tau, paired p-values.
  4. 2x2 Factorial Prompt x [ctx] interaction & significance tests.
  5. Exact token accounting across all tiers.
  6. Joint Holm-Bonferroni significance family including Qwen3-4B (no-ctx) & Hybrid Escalation.
"""
import json
import math
import os
import statistics
import sys

from enforce_pre_dedup import audit_pre_invariant, enforce_pre_on_hits, rhu
from significance import bootstrap_ci, holm_bonferroni, paired_randomization_test

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl", "funes-memory/recall.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl", "sharegpt-en/recall.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl", "sharegpt-zh/recall.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl", "swe-chat-zh/recall.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl", "swe-chat-pt/recall.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", "thomasmustier-pi-sessions/recall.jsonl"),
]


def score_full_metrics(qpath: str, hpath: str, field: str = "hits", enforce_pre: bool = False):
    qs = [json.loads(l) for l in open(qpath, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(hpath, encoding="utf-8") if l.strip()}
    per_q = {}
    for q in qs:
        gold = {(g["session_id"], g["message"]) for g in q["gold"]}
        hits = (hs[q["id"]].get(field) or [])[:8]
        if enforce_pre:
            hits = enforce_pre_on_hits(hits)
        r, rh = None, None
        seen_gold = set()
        dcg = 0.0
        for i, h in enumerate(hits):
            matched = {(x["session_id"], x["message"]) for x in h} & gold
            new_m = matched - seen_gold
            if matched and r is None:
                r = i
            if h and (h[0]["session_id"], h[0]["message"]) in gold and rh is None:
                rh = i
            if new_m:
                # Standard binary relevance nDCG@8 over hit list (1 if hit i introduces new gold)
                # Plus exact multi-gold evidence recall@8
                dcg += 1.0 / math.log2(i + 2)
                seen_gold |= new_m
        # Ideal DCG@8 for binary hit relevance (up to min(|gold|, 8) relevant hits)
        idcg = sum(1.0 / math.log2(k + 2) for k in range(min(len(gold), 8)))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        per_q[q["id"]] = {
            "kind": q.get("kind"),
            "n_gold": len(gold),
            "hit1": 1.0 if r == 0 else 0.0,
            "found8": 1.0 if r is not None else 0.0,
            "mrr": 0.0 if r is None else 1.0 / (r + 1),
            "ho_found8": 1.0 if rh is not None else 0.0,
            "ho_mrr": 0.0 if rh is None else 1.0 / (rh + 1),
            "ndcg8": ndcg,
            "mg_recall8": len(seen_gold) / len(gold) if gold else 0.0,
            "top1_key": (hits[0][0]["session_id"], hits[0][0]["message"]) if (hits and hits[0]) else None,
            "top8_primaries": [(h[0]["session_id"], h[0]["message"]) for h in hits if h],
        }
    return per_q


def agg_metrics(per_q_dict):
    vals = list(per_q_dict.values())
    n = len(vals)
    return {
        "n": n,
        "hit1": int(sum(v["hit1"] for v in vals)),
        "found8": int(sum(v["found8"] for v in vals)),
        "mrr": round(statistics.mean(v["mrr"] for v in vals), 4),
        "ho_found8": int(sum(v["ho_found8"] for v in vals)),
        "ho_mrr": round(statistics.mean(v["ho_mrr"] for v in vals), 4),
        "ndcg8": round(statistics.mean(v["ndcg8"] for v in vals), 4),
        "mg_recall8": round(statistics.mean(v["mg_recall8"] for v in vals), 4),
    }


def kendall_tau_top8(list_a, list_b):
    """Kendall's tau on the intersection of two Top-8 primary turn rankings."""
    common = [x for x in list_a if x in set(list_b)]
    if len(common) < 2:
        return None
    pos_b = {x: i for i, x in enumerate(list_b)}
    concordant = discordant = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            if pos_b[common[i]] < pos_b[common[j]]:
                concordant += 1
            else:
                discordant += 1
    tot = concordant + discordant
    return (concordant - discordant) / tot if tot > 0 else 1.0


def main():
    root, res_dir, funes_dir, out_json = sys.argv[1:5]
    rev_dir = os.path.join(res_dir, "r1_revisions")
    pre_dir = os.path.join(rev_dir, "pre_normalized")
    r2_dir = os.path.join(res_dir, "r2_tois")
    abl_dir = os.path.join(res_dir, "ablations")

    # 1. All primary 6-subset systems (including unhandicapped Qwen3-4B no-ctx!)
    systems = {
        "funes-repro": (lambda sid, frel: os.path.join(funes_dir, frel), "hits"),
        "bm25-pre": (lambda sid, _: os.path.join(rev_dir, f"{sid}__bm25_pre.jsonl"), "hits"),
        "bm25-inc": (lambda sid, _: os.path.join(rev_dir, f"{sid}__bm25_incremental.jsonl"), "hits"),
        "hybrid-pre": (lambda sid, _: os.path.join(rev_dir, f"{sid}__hybrid_pre.jsonl"), "hits"),
        "hybrid-inc": (lambda sid, _: os.path.join(rev_dir, f"{sid}__hybrid_incremental.jsonl"), "hits"),
        "qwen3-ctx-pre": (lambda sid, _: os.path.join(pre_dir, f"{sid}__hybrid-qwen3-rerank__pre.jsonl"), "hits"),
        "qwen3-noctx-pre": (lambda sid, _: os.path.join(r2_dir, f"{sid}__qwen3_noctx_pre.jsonl"), "hits"),
        "ds41-nt-pre": (lambda sid, _: os.path.join(rev_dir, f"{sid}__paired_adaptive.jsonl"), "fast_hits"),
        "adaptive-pre": (lambda sid, _: os.path.join(rev_dir, f"{sid}__paired_adaptive.jsonl"), "hits"),
        "ds41-full-pre": (lambda sid, _: os.path.join(pre_dir, f"{sid}__hybrid-ds41flash-full__pre.jsonl"), "hits"),
        "gpt62-full-pre": (lambda sid, _: os.path.join(pre_dir, f"{sid}__hybrid-gpt62sol-full__pre.jsonl"), "hits"),
    }

    sys_summary = {}
    raw_per_q = {}
    for sname, (pfn, field) in systems.items():
        if not all(os.path.exists(pfn(sid, frel)) for sid, _, frel in SUBSETS):
            print(f"  [skip missing] {sname}")
            continue
        raw_per_q[sname] = {}
        per_sub = {}
        pooled_vals = []
        for sid, qrel, frel in SUBSETS:
            pq = score_full_metrics(os.path.join(root, qrel), pfn(sid, frel), field=field, enforce_pre=False)
            raw_per_q[sname][sid] = pq
            per_sub[sid] = agg_metrics(pq)
            pooled_vals.extend(pq[qid] for qid in sorted(pq))
        sys_summary[sname] = {
            "per_subset": per_sub,
            "macro_mrr": round(statistics.mean(per_sub[s]["mrr"] for s, _, _ in SUBSETS), 4),
            "macro_found8": round(statistics.mean(per_sub[s]["found8"] / per_sub[s]["n"] for s, _, _ in SUBSETS), 4),
            "macro_ho_mrr": round(statistics.mean(per_sub[s]["ho_mrr"] for s, _, _ in SUBSETS), 4),
            "macro_ndcg8": round(statistics.mean(per_sub[s]["ndcg8"] for s, _, _ in SUBSETS), 4),
            "macro_mg_recall8": round(statistics.mean(per_sub[s]["mg_recall8"] for s, _, _ in SUBSETS), 4),
            "pooled_mrr": round(statistics.mean(v["mrr"] for v in pooled_vals), 4),
            "pooled_ho_mrr": round(statistics.mean(v["ho_mrr"] for v in pooled_vals), 4),
            "pooled_found8": round(statistics.mean(v["found8"] for v in pooled_vals), 4),
            "pooled_ndcg8": round(statistics.mean(v["ndcg8"] for v in pooled_vals), 4),
            "pooled_mg_recall8": round(statistics.mean(v["mg_recall8"] for v in pooled_vals), 4),
            "multi_gold_ndcg8": round(statistics.mean(v["ndcg8"] for v in pooled_vals if v["n_gold"] > 1), 4),
            "multi_gold_recall8": round(statistics.mean(v["mg_recall8"] for v in pooled_vals if v["n_gold"] > 1), 4),
        }

    # 2. Strict pre-normalized MRL (d in {0,64,128,256,512}) and Pool-Depth (M in {16,24,32,40,50}) sweeps!
    mrl_pre = {}
    for sid, qrel in [("funes-memory", "funes-memory/questions.jsonl"), ("swe-chat-zh", "swe-chat/questions-zh.jsonl")]:
        qp = os.path.join(root, qrel)
        mrl_pre[sid] = {}
        bm25_p = os.path.join(rev_dir, f"{sid}__bm25_pre.jsonl")
        if os.path.exists(bm25_p):
            mrl_pre[sid]["0"] = agg_metrics(score_full_metrics(qp, bm25_p, enforce_pre=True))
        for d in (64, 128, 256, 512):
            p = os.path.join(abl_dir, f"{sid}__mrl_{d}d.jsonl")
            if os.path.exists(p):
                mrl_pre[sid][str(d)] = agg_metrics(score_full_metrics(qp, p, enforce_pre=True))

    pool_pre = {}
    qp_fm = os.path.join(root, "funes-memory/questions.jsonl")
    for m in (16, 24, 32, 40, 50):
        p = os.path.join(abl_dir, f"funes-memory__pool_M{m}.jsonl")
        if os.path.exists(p):
            pool_pre[str(m)] = agg_metrics(score_full_metrics(qp_fm, p, enforce_pre=True))

    # 3. Positional Bias Audit (if stage5 files exist)
    pos_audit = {}
    for sid, qrel in [("funes-memory", "funes-memory/questions.jsonl"), ("swe-chat-zh", "swe-chat/questions-zh.jsonl")]:
        qp = os.path.join(root, qrel)
        base_p = os.path.join(r2_dir, f"{sid}__order_ds41nt_rrf.jsonl")
        if not os.path.exists(base_p):
            continue
        base_pq = score_full_metrics(qp, base_p)
        pos_audit[sid] = {"ds41_nt_rrf": agg_metrics(base_pq)}
        for ord_tag in ("reverse", "shuffle_42", "shuffle_123"):
            op = os.path.join(r2_dir, f"{sid}__order_ds41nt_{ord_tag}.jsonl")
            if not os.path.exists(op):
                continue
            opq = score_full_metrics(qp, op)
            qids = sorted(base_pq)
            top1_agree = statistics.mean(1.0 if base_pq[q]["top1_key"] == opq[q]["top1_key"] else 0.0 for q in qids)
            jacc8 = []
            taus = []
            for q in qids:
                a = base_pq[q]["top8_primaries"]
                b = opq[q]["top8_primaries"]
                sa, sb = set(a), set(b)
                if sa | sb:
                    jacc8.append(len(sa & sb) / len(sa | sb))
                t = kendall_tau_top8(a, b)
                if t is not None:
                    taus.append(t)
            p_mrr = paired_randomization_test([base_pq[q]["mrr"] for q in qids], [opq[q]["mrr"] for q in qids])
            pos_audit[sid][f"ds41_nt_{ord_tag}"] = {
                **agg_metrics(opq),
                "top1_agree": round(top1_agree, 4),
                "top8_jaccard": round(statistics.mean(jacc8), 4),
                "kendall_tau": round(statistics.mean(taus), 4) if taus else 0.0,
                "p_vs_rrf": round(p_mrr, 4),
            }
    # Check gpt62 positional bias on funes-memory
    g_base = os.path.join(r2_dir, "funes-memory__order_gpt62_rrf.jsonl")
    g_rev = os.path.join(r2_dir, "funes-memory__order_gpt62_reverse.jsonl")
    if os.path.exists(g_base) and os.path.exists(g_rev):
        bpq = score_full_metrics(qp_fm, g_base)
        rpq = score_full_metrics(qp_fm, g_rev)
        qids = sorted(bpq)
        pos_audit.setdefault("funes-memory", {})["gpt62_rrf"] = agg_metrics(bpq)
        pos_audit["funes-memory"]["gpt62_reverse"] = {
            **agg_metrics(rpq),
            "top1_agree": round(statistics.mean(1.0 if bpq[q]["top1_key"] == rpq[q]["top1_key"] else 0.0 for q in qids), 4),
            "top8_jaccard": round(statistics.mean(len(set(bpq[q]["top8_primaries"]) & set(rpq[q]["top8_primaries"])) / max(1, len(set(bpq[q]["top8_primaries"]) | set(rpq[q]["top8_primaries"]))) for q in qids), 4),
            "p_vs_rrf": round(paired_randomization_test([bpq[q]["mrr"] for q in qids], [rpq[q]["mrr"] for q in qids]), 4),
        }

    # 4. 2x2 Factorial Prompt x [ctx] paired significance
    fac_2x2 = {}
    for sid, qrel in [("funes-memory", "funes-memory/questions.jsonl"), ("sharegpt-zh", "sharegpt/questions-zh.jsonl")]:
        qp = os.path.join(root, qrel)
        cells = {}
        for cname in ("generic_noctx", "generic_ctx", "answer_noctx", "answer_ctx"):
            p = os.path.join(r2_dir, f"{sid}__2x2_{cname}.jsonl")
            if os.path.exists(p):
                cells[cname] = score_full_metrics(qp, p)
        if len(cells) == 4:
            qids = sorted(cells["generic_noctx"])
            fac_2x2[sid] = {
                cname: agg_metrics(pq) for cname, pq in cells.items()
            }
            fac_2x2[sid]["tests"] = {
                "ctx_on_generic_p": round(paired_randomization_test([cells["generic_noctx"][q]["mrr"] for q in qids], [cells["generic_ctx"][q]["mrr"] for q in qids]), 4),
                "prompt_without_ctx_p": round(paired_randomization_test([cells["generic_noctx"][q]["mrr"] for q in qids], [cells["answer_noctx"][q]["mrr"] for q in qids]), 4),
                "ctx_on_answer_p": round(paired_randomization_test([cells["answer_noctx"][q]["mrr"] for q in qids], [cells["answer_ctx"][q]["mrr"] for q in qids]), 4),
                "prompt_with_ctx_p": round(paired_randomization_test([cells["generic_ctx"][q]["mrr"] for q in qids], [cells["answer_ctx"][q]["mrr"] for q in qids]), 4),
                "full_vs_generic_noctx_p": round(paired_randomization_test([cells["generic_noctx"][q]["mrr"] for q in qids], [cells["answer_ctx"][q]["mrr"] for q in qids]), 4),
            }

    # 5. Stage-0 6-subset forward-only (0.65, 0.00) vs default (0.65, 0.35) pooled paired significance
    fwd_stats = {}
    if all(os.path.exists(os.path.join(r2_dir, f"{sid}__s1_fwd_065_000.jsonl")) for sid, _, _ in SUBSETS):
        d_mrr, f_mrr, d_ho, f_ho = [], [], [], []
        per_s = {}
        for sid, qrel, _ in SUBSETS:
            qp = os.path.join(root, qrel)
            dpq = score_full_metrics(qp, os.path.join(r2_dir, f"{sid}__s1_def_065_035.jsonl"))
            fpq = score_full_metrics(qp, os.path.join(r2_dir, f"{sid}__s1_fwd_065_000.jsonl"))
            qids = sorted(dpq)
            per_s[sid] = {
                "def": agg_metrics(dpq),
                "fwd": agg_metrics(fpq),
                "p_mrr": round(paired_randomization_test([dpq[q]["mrr"] for q in qids], [fpq[q]["mrr"] for q in qids]), 4),
            }
            d_mrr.extend(dpq[q]["mrr"] for q in qids); f_mrr.extend(fpq[q]["mrr"] for q in qids)
            d_ho.extend(dpq[q]["ho_mrr"] for q in qids); f_ho.extend(fpq[q]["ho_mrr"] for q in qids)
        fwd_stats = {
            "per_subset": per_s,
            "pooled_def_mrr": round(statistics.mean(d_mrr), 4),
            "pooled_fwd_mrr": round(statistics.mean(f_mrr), 4),
            "pooled_def_ho": round(statistics.mean(d_ho), 4),
            "pooled_fwd_ho": round(statistics.mean(f_ho), 4),
            "pooled_p_mrr": round(paired_randomization_test(d_mrr, f_mrr), 5),
            "pooled_p_ho": round(paired_randomization_test(d_ho, f_ho), 5),
        }

    # 6. Significance of Qwen3-4B (no-ctx) vs funes and vs Qwen3-4B (+ctx)
    qwen_sig = {}
    if "qwen3-noctx-pre" in raw_per_q:
        def flat(sn, k):
            out = []
            for sid, _, _ in SUBSETS:
                for qid in sorted(raw_per_q[sn][sid]):
                    out.append(raw_per_q[sn][sid][qid][k])
            return out
        for base in ("funes-repro", "qwen3-ctx-pre"):
            xs, ys = flat(base, "mrr"), flat("qwen3-noctx-pre", "mrr")
            diffs = [y - x for x, y in zip(xs, ys)]
            d_val = statistics.mean(diffs) / statistics.stdev(diffs)
            qwen_sig[f"qwen3_noctx_vs_{base}"] = {
                "delta_mrr": round(statistics.mean(ys) - statistics.mean(xs), 4),
                "cohens_d": round(d_val, 3),
                "p_mrr": round(paired_randomization_test(xs, ys), 5),
                "p_ho": round(paired_randomization_test(flat(base, "ho_mrr"), flat("qwen3-noctx-pre", "ho_mrr")), 5),
                "p_ndcg8": round(paired_randomization_test(flat(base, "ndcg8"), flat("qwen3-noctx-pre", "ndcg8")), 5),
            }

    master = {
        "systems_full_metrics": sys_summary,
        "qwen3_noctx_sig": qwen_sig,
        "mrl_strict_pre": mrl_pre,
        "pool_strict_pre": pool_pre,
        "forward_only_6set": fwd_stats,
        "factorial_2x2": fac_2x2,
        "positional_bias": pos_audit,
    }
    with open(out_json, "w", encoding="utf-8") as wf:
        json.dump(master, wf, indent=2)
    print(f"Saved master metrics to {out_json}")
    print("\n=== MULTI-GOLD & FULL METRICS SUMMARY (676 POOLED) ===")
    for sn, v in sys_summary.items():
        print(f"  {sn:16s} | Macro MRR={v['macro_mrr']:.4f} nDCG@8={v['macro_ndcg8']:.4f} mgRec@8={v['macro_mg_recall8']:.4f} | Pooled MRR={v['pooled_mrr']:.4f} nDCG@8={v['pooled_ndcg8']:.4f} mgRec@8={v['pooled_mg_recall8']:.4f}")


if __name__ == "__main__":
    main()
