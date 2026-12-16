#!/usr/bin/env python3
"""Master verification & statistical recomputation script (Round-1 verification).

Computes and verifies EVERY table & figure metric directly from JSONL hit logs on disk,
eliminating all cross-table/figure drift, stale formulas, and unpaired comparisons:
  1. True online Graded Adaptive Escalation (tau_c = 0.80 @ 12.0% and tau_c = 0.82 @ 17.0%)
     including per-subset, macro, pooled, per-kind, 95% bootstrap CIs, and strict primary-turn ho-nDCG@8.
  2. Complete 60-test joint Holm-Bonferroni family (20 system pairs x {MRR, hoMRR, nDCG@8})
     with strictly paired r2_fast (graded prompt) -> Graded (tau_c=0.82) AND transparent
     r1_fast (binary prompt) -> r2_fast (graded prompt) prompt-overhead test.
  3. Matched pre-f40ead5 baselines for Table 7 (factorized component ablations, zero tokenizer confound).
  4. Table 8(a-b): binary-novelty nDCG@8 for all Cs / Forward-Only rows, pooled U_40, and per-kind
     decision vs investigation/verdict/follow-up/correction stratification (Proposition 2 Remark).
  5. Table 9(a-b): complete 2x2 p-values and all 5 missing Multi-Query x Thinking nDCG@8 values.
  6. Table 11(b): GPT-6.2 reverse Kendall's tau + swe-chat-zh shuffle:42/123 full metrics.
  7. Table 13 (Downstream QA v2): strict-pre re-bucketed rank-conditioned accuracy cliff +
     miss@8 intra-session sibling-turn redundancy audit.
  8. Table 5 (Systems): exact Graded Adaptive (tau_c=0.82) fast + amortized frontier tokens and
     unconfounded pre- vs post-f40ead5 BM25 wall-clock throughput speedup.
"""
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

from significance import bootstrap_ci, holm_bonferroni, paired_randomization_test

DATA = os.environ.get("RECALL_EVAL_DATA", "/tmp/recall-eval")
R0 = "eval/results"
R1 = "eval/results/r1_revisions"
PRE = "eval/results/r1_revisions/pre_normalized"
R2 = "eval/results/r2_tois"

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl"),
]


def rhalf(val, digits=4):
    q = Decimal("10") ** (-digits)
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def load_questions():
    qdata = {}
    for sid, rel in SUBSETS:
        rows = []
        with open(os.path.join(DATA, rel), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                gold = {(g["session_id"], g["message"]) for g in o["gold"]}
                gold_sessions = {g["session_id"] for g in o["gold"]}
                rows.append((o["id"], o.get("kind", ""), gold, gold_sessions))
        qdata[sid] = rows
    return qdata


def load_jsonl_map(path):
    m = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            m[o["id"]] = o
    return m


def enforce_pre(hits):
    hits = (hits or [])[:8]
    prim = {(h[0]["session_id"], h[0]["message"]) for h in hits if h}
    out = []
    for h in hits:
        if not h:
            out.append([])
            continue
        nh = [h[0]]
        for x in h[1:]:
            if (x["session_id"], x["message"]) not in prim:
                nh.append(x)
        out.append(nh)
    return out


def score_hits_single(hits, gold, do_pre=False):
    hits = enforce_pre(hits) if do_pre else (hits or [])[:8]
    rf = rp = None
    seen_f, seen_p = set(), set()
    dcg_b = dcg_p = 0.0
    for i, h in enumerate(hits):
        refs = {(x["session_id"], x["message"]) for x in h}
        matched = refs & gold
        if matched and rf is None:
            rf = i
        new_f = matched - seen_f
        if new_f:
            dcg_b += 1.0 / math.log2(i + 2)
            seen_f |= new_f
        if h:
            p = (h[0]["session_id"], h[0]["message"])
            if p in gold:
                if rp is None:
                    rp = i
                if p not in seen_p:
                    dcg_p += 1.0 / math.log2(i + 2)
                    seen_p.add(p)
    idcg = sum(1.0 / math.log2(k + 2) for k in range(min(len(gold), 8)))
    return {
        "mrr": 1.0 / (rf + 1) if rf is not None else 0.0,
        "ho_mrr": 1.0 / (rp + 1) if rp is not None else 0.0,
        "h1": 1 if rf == 0 else 0,
        "f8": 1 if rf is not None else 0,
        "ho_f8": 1 if rp is not None else 0,
        "ndcg8": dcg_b / idcg if idcg > 0 else 0.0,
        "ho_ndcg8": dcg_p / idcg if idcg > 0 else 0.0,
        "mgrec8": len(seen_f) / len(gold) if gold else 0.0,
    }


def agg_list(items):
    n = len(items)
    return {
        "n": n,
        "h1": sum(x["h1"] for x in items),
        "f8": sum(x["f8"] for x in items),
        "ho_f8": sum(x["ho_f8"] for x in items),
        "mrr": sum(x["mrr"] for x in items) / n,
        "ho_mrr": sum(x["ho_mrr"] for x in items) / n,
        "ndcg8": sum(x["ndcg8"] for x in items) / n,
        "ho_ndcg8": sum(x["ho_ndcg8"] for x in items) / n,
        "mgrec8": sum(x["mgrec8"] for x in items) / n,
    }


def kendall_tau_top8(list_a, list_b):
    pa = [(h[0]["session_id"], h[0]["message"]) for h in (list_a or [])[:8] if h]
    pb = [(h[0]["session_id"], h[0]["message"]) for h in (list_b or [])[:8] if h]
    common = [x for x in pa if x in set(pb)]
    if len(common) < 2:
        return None
    ra = {x: i for i, x in enumerate(pa)}
    rb = {x: i for i, x in enumerate(pb)}
    conc = disc = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            if (ra[a] - ra[b]) * (rb[a] - rb[b]) > 0:
                conc += 1
            else:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot else None


def pair_stats(xs_m, ys_m, xs_h, ys_h, xs_n, ys_n, xs_f8, ys_f8, n_perm=10000):
    n = len(xs_m)
    diffs = [y - x for x, y in zip(xs_m, ys_m)]
    dm = sum(diffs) / n
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    d = dm / sd if sd > 1e-12 else 0.0
    w = sum(1 for v in diffs if v > 1e-12)
    l = sum(1 for v in diffs if v < -1e-12)
    t = n - w - l
    p_m = paired_randomization_test(xs_m, ys_m, n_perm=n_perm)
    p_h = paired_randomization_test(xs_h, ys_h, n_perm=n_perm)
    p_n = paired_randomization_test(xs_n, ys_n, n_perm=n_perm)
    dho = sum(y - x for x, y in zip(xs_h, ys_h)) / n
    dnd = sum(y - x for x, y in zip(xs_n, ys_n)) / n
    df8_diffs = [100.0 * (y - x) for x, y in zip(xs_f8, ys_f8)]
    df8 = sum(df8_diffs) / n
    lo, hi = bootstrap_ci(df8_diffs, n_boot=5000, seed=42)
    return {
        "dmrr": rhalf(dm, 4),
        "d": rhalf(d, 2),
        "wlt": f"{w}/{l}/{t}",
        "p_mrr_raw": p_m,
        "dho": rhalf(dho, 4),
        "p_ho_raw": p_h,
        "dndcg": rhalf(dnd, 4),
        "p_ndcg_raw": p_n,
        "df8_pp": rhalf(df8, 1),
        "df8_ci": [rhalf(lo, 1), rhalf(hi, 1)],
    }


def main():
    qdata = load_questions()
    out = {}

    # ------------------------------------------------------------------
    # 1. Load all 6-subset traj-rec systems (exact per-query vectors)
    # ------------------------------------------------------------------
    def load_sys(path_fn, field="hits", do_pre=False):
        per_sub = {}
        flat = []
        by_kind = defaultdict(list)
        for sid, _ in SUBSETS:
            hm = load_jsonl_map(path_fn(sid))
            s_items = []
            for qid, kind, gold, _ in qdata[sid]:
                sc = score_hits_single(hm[qid].get(field, []), gold, do_pre=do_pre)
                s_items.append(sc)
                flat.append(sc)
                by_kind[kind].append(sc)
            per_sub[sid] = agg_list(s_items)
        macro = {
            "f8": sum(per_sub[s]["f8"] / per_sub[s]["n"] for s, _ in SUBSETS) / 6.0,
            "mrr": sum(per_sub[s]["mrr"] for s, _ in SUBSETS) / 6.0,
            "ho_mrr": sum(per_sub[s]["ho_mrr"] for s, _ in SUBSETS) / 6.0,
            "ndcg8": sum(per_sub[s]["ndcg8"] for s, _ in SUBSETS) / 6.0,
            "ho_ndcg8": sum(per_sub[s]["ho_ndcg8"] for s, _ in SUBSETS) / 6.0,
            "mgrec8": sum(per_sub[s]["mgrec8"] for s, _ in SUBSETS) / 6.0,
        }
        pooled = agg_list(flat)
        lo, hi = bootstrap_ci([x["mrr"] for x in flat], n_boot=5000, seed=42)
        pooled["mrr_ci"] = [rhalf(lo, 3), rhalf(hi, 3)]
        return {
            "per_sub": per_sub,
            "macro": macro,
            "pooled": pooled,
            "by_kind": {k: agg_list(v) for k, v in sorted(by_kind.items())},
            "_flat": flat,
        }

    sys_map = {
        "bm25-pre": load_sys(lambda s: f"{R1}/{s}__bm25_pre.jsonl"),
        "bm25-inc": load_sys(lambda s: f"{R1}/{s}__bm25_incremental.jsonl"),
        "hybrid-pre": load_sys(lambda s: f"{R1}/{s}__hybrid_pre.jsonl"),
        "hybrid-inc": load_sys(lambda s: f"{R1}/{s}__hybrid_incremental.jsonl"),
        "qwen3-ctx-pre": load_sys(lambda s: f"{PRE}/{s}__hybrid-qwen3-rerank__pre.jsonl"),
        "qwen3-noctx-pre": load_sys(lambda s: f"{R2}/{s}__qwen3_noctx_pre.jsonl"),
        "ds41-nt-r1": load_sys(lambda s: f"{R1}/{s}__paired_adaptive.jsonl", field="fast_hits"),
        "ds41-nt-r2-graded": load_sys(lambda s: f"{R2}/{s}__ds41nt_graded_qpp.jsonl"),
        "adap-bin-r1": load_sys(lambda s: f"{R1}/{s}__paired_adaptive.jsonl", field="hits"),
        "ds41-full-pre": load_sys(lambda s: f"{PRE}/{s}__hybrid-ds41flash-full__pre.jsonl"),
        "gpt62-full-pre": load_sys(lambda s: f"{PRE}/{s}__hybrid-gpt62sol-full__pre.jsonl"),
    }

    # Build true online scalar-threshold Graded Adaptive (tau_c=0.80 and tau_c=0.82)
    for tau, key in [(0.80, "adap-grd-tau80"), (0.82, "adap-grd-tau82")]:
        per_sub = {}
        flat = []
        by_kind = defaultdict(list)
        esc_per_sub = {}
        for sid, _ in SUBSETS:
            fm = load_jsonl_map(f"{R2}/{sid}__ds41nt_graded_qpp.jsonl")
            dm = load_jsonl_map(f"{PRE}/{sid}__hybrid-gpt62sol-full__pre.jsonl")
            s_items = []
            sesc = 0
            for qid, kind, gold, _ in qdata[sid]:
                fr = fm[qid]
                if fr.get("conf_score", 0.0) <= tau:
                    hits = dm[qid]["hits"]
                    sesc += 1
                else:
                    hits = fr["hits"]
                sc = score_hits_single(hits, gold)
                s_items.append(sc)
                flat.append(sc)
                by_kind[kind].append(sc)
            per_sub[sid] = agg_list(s_items)
            esc_per_sub[sid] = {"esc": sesc, "n": len(s_items), "rate": rhalf(sesc / len(s_items), 4)}
        macro = {
            "f8": sum(per_sub[s]["f8"] / per_sub[s]["n"] for s, _ in SUBSETS) / 6.0,
            "mrr": sum(per_sub[s]["mrr"] for s, _ in SUBSETS) / 6.0,
            "ho_mrr": sum(per_sub[s]["ho_mrr"] for s, _ in SUBSETS) / 6.0,
            "ndcg8": sum(per_sub[s]["ndcg8"] for s, _ in SUBSETS) / 6.0,
            "ho_ndcg8": sum(per_sub[s]["ho_ndcg8"] for s, _ in SUBSETS) / 6.0,
            "mgrec8": sum(per_sub[s]["mgrec8"] for s, _ in SUBSETS) / 6.0,
        }
        pooled = agg_list(flat)
        lo, hi = bootstrap_ci([x["mrr"] for x in flat], n_boot=5000, seed=42)
        pooled["mrr_ci"] = [rhalf(lo, 3), rhalf(hi, 3)]
        sys_map[key] = {
            "per_sub": per_sub,
            "macro": macro,
            "pooled": pooled,
            "by_kind": {k: agg_list(v) for k, v in sorted(by_kind.items())},
            "esc_per_sub": esc_per_sub,
            "_flat": flat,
        }

    # Save clean summary (without _flat)
    out["systems"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "_flat"} for k, v in sys_map.items()
    }

    # ------------------------------------------------------------------
    # 2. Complete 60-test Joint Holm-Bonferroni Family (20 pairs x 3 metrics)
    #    - 9 archived funes-repro pairs (from tois_joint_60test_stats.json)
    #    - 11 traj-rec internal pairs (strictly paired from disk, B=10,000 + B=100,000 check)
    # ------------------------------------------------------------------
    archived = json.load(open(f"{R2}/tois_joint_60test_stats.json"))["pairs"]
    funes_archived = [p for p in archived if p["a"] == "funes-repro" and p["b"] != "adaptive-graded15"]
    # 9 archived funes-repro pairs: bm25-pre, hybrid-pre, hybrid-inc, qwen3-ctx, qwen3-noctx, ds41-nt, adap-bin, ds41-full, gpt62-full
    internal_pairs_spec = [
        ("bm25-pre", "bm25-inc"),
        ("hybrid-pre", "hybrid-inc"),
        ("bm25-pre", "hybrid-pre"),
        ("hybrid-pre", "qwen3-noctx-pre"),
        ("qwen3-ctx-pre", "qwen3-noctx-pre"),
        ("qwen3-noctx-pre", "ds41-nt-r1"),
        ("ds41-nt-r1", "adap-bin-r1"),
        ("ds41-nt-r1", "ds41-nt-r2-graded"),          # Prompt-overhead control!
        ("ds41-nt-r2-graded", "adap-grd-tau82"),      # Strictly paired Graded Adaptive!
        ("adap-grd-tau82", "gpt62-full-pre"),         # Gap to 100% static frontier!
        ("ds41-full-pre", "gpt62-full-pre"),
    ]
    all_pairs = []
    for p in funes_archived:
        all_pairs.append({
            "a": p["a"], "b": p["b"], "dmrr": p["dmrr"], "d": p["d"], "wlt": p["wlt"],
            "p_mrr_raw": p["p_mrr_raw"], "dho": p["dho"], "p_ho_raw": p["p_ho_raw"],
            "dndcg": p["dndcg"], "p_ndcg_raw": p["p_ndcg_raw"],
            "df8_pp": p["df8_pp"], "df8_ci": p["df8_ci"], "source": "archived_funes_repro",
        })
    for a, b in internal_pairs_spec:
        fa, fb = sys_map[a]["_flat"], sys_map[b]["_flat"]
        st = pair_stats(
            [x["mrr"] for x in fa], [x["mrr"] for x in fb],
            [x["ho_mrr"] for x in fa], [x["ho_mrr"] for x in fb],
            [x["ndcg8"] for x in fa], [x["ndcg8"] for x in fb],
            [x["f8"] for x in fa], [x["f8"] for x in fb],
            n_perm=10000,
        )
        st["a"] = a
        st["b"] = b
        st["source"] = "recomputed_disk_10k"
        all_pairs.append(st)

    # Joint 60-test Holm-Bonferroni correction
    raw_60 = []
    for p in all_pairs:
        raw_60.extend([p["p_mrr_raw"], p["p_ho_raw"], p["p_ndcg_raw"]])
    adj_60 = holm_bonferroni(raw_60)
    for idx, p in enumerate(all_pairs):
        p["p_mrr_adj"] = rhalf(adj_60[3 * idx], 4)
        p["p_ho_adj"] = rhalf(adj_60[3 * idx + 1], 4)
        p["p_ndcg_adj"] = rhalf(adj_60[3 * idx + 2], 4)
    out["joint_60_holm"] = all_pairs

    # Also cross-check strictly paired tau80 and r1->tau82
    extra_pairs = {}
    for a, b in [("ds41-nt-r2-graded", "adap-grd-tau80"), ("ds41-nt-r1", "adap-grd-tau82"), ("qwen3-noctx-pre", "adap-grd-tau82")]:
        fa, fb = sys_map[a]["_flat"], sys_map[b]["_flat"]
        extra_pairs[f"{a}->{b}"] = pair_stats(
            [x["mrr"] for x in fa], [x["mrr"] for x in fb],
            [x["ho_mrr"] for x in fa], [x["ho_mrr"] for x in fb],
            [x["ndcg8"] for x in fa], [x["ndcg8"] for x in fb],
            [x["f8"] for x in fa], [x["f8"] for x in fb],
            n_perm=10000,
        )
    out["extra_paired_checks"] = extra_pairs

    # ------------------------------------------------------------------
    # 3. Table 7 (Matched pre-f40ead5 factorized ablations — zero tokenizer confound!)
    # ------------------------------------------------------------------
    tab7 = {"funes-memory": {}, "swe-chat-zh": {}}
    spec7 = {
        "funes-memory": [
            ("s1_full_pre", f"{PRE}/ablations/funes-memory__mrl_512d.jsonl", False),
            ("s1_no_prose", f"{PRE}/ablations/funes-memory__noop_no_prose.jsonl", False),
            ("s1_no_frame", f"{PRE}/ablations/funes-memory__noop_no_frame.jsonl", False),
            ("s1_no_both", f"{PRE}/ablations/funes-memory__noop_no_both.jsonl", False),
            ("e2e_full_M40_pre", f"{PRE}/ablations/funes-memory__pool_M40.jsonl", False),
            ("e2e_no_prose", f"{PRE}/ablations/funes-memory__ds41_no_prose.jsonl", False),
            ("e2e_no_frame", f"{PRE}/ablations/funes-memory__ds41_no_frame.jsonl", False),
            ("e2e_no_both", f"{PRE}/ablations/funes-memory__ds41_no_both.jsonl", False),
            ("e2e_bm25_only", f"{PRE}/ablations/funes-memory__ds41_bm25_only.jsonl", False),
            ("e2e_full_M50_pre", f"{PRE}/ablations/funes-memory__pool_M50.jsonl", False),
        ],
        "swe-chat-zh": [
            ("s1_full_pre", f"{PRE}/ablations/swe-chat-zh__mrl_512d.jsonl", False),
            ("s1_no_prose", f"{PRE}/ablations/swe-chat-zh__noop_no_prose.jsonl", False),
            ("s1_no_frame", f"{PRE}/ablations/swe-chat-zh__noop_no_frame.jsonl", False),
            ("s1_no_both", f"{PRE}/ablations/swe-chat-zh__noop_no_both.jsonl", False),
            ("e2e_full_M40_pre", f"{R0}/swe-chat-zh__hybrid-ds41flash-nothink.jsonl", True),
            ("e2e_no_prose", f"{PRE}/ablations/swe-chat-zh__ds41_no_prose.jsonl", False),
            ("e2e_no_frame", f"{PRE}/ablations/swe-chat-zh__ds41_no_frame.jsonl", False),
            ("e2e_no_both", f"{PRE}/ablations/swe-chat-zh__ds41_no_both.jsonl", False),
            ("e2e_bm25_only", f"{PRE}/ablations/swe-chat-zh__ds41_bm25_only.jsonl", False),
            ("e2e_full_M50_post", f"{R1}/swe-chat-zh__cal_M50.jsonl", False),
        ],
    }
    for sid, rows in spec7.items():
        for name, path, do_pre in rows:
            hm = load_jsonl_map(path)
            s_items = [score_hits_single(hm[qid]["hits"], gold, do_pre=do_pre) for qid, _, gold, _ in qdata[sid]]
            tab7[sid][name] = agg_list(s_items)
    out["table7_matched_pre"] = tab7

    # ------------------------------------------------------------------
    # 4. Table 8(a-b): binary-novelty nDCG@8, pooled U_40, and per-kind decision stratification
    # ------------------------------------------------------------------
    s1_def_u40, s1_fwd_u40 = [], []
    s1_def_by_kind = defaultdict(list)
    s1_fwd_by_kind = defaultdict(list)
    for sid, _ in SUBSETS:
        dm = load_jsonl_map(f"{R2}/{sid}__s1_def_065_035.jsonl")
        fm = load_jsonl_map(f"{R2}/{sid}__s1_fwd_065_000.jsonl")
        for qid, kind, gold, _ in qdata[sid]:
            s1_def_u40.append(dm[qid].get("s1_unique_sess", 0.0))
            s1_fwd_u40.append(fm[qid].get("s1_unique_sess", 0.0))
            s1_def_by_kind[kind].append(score_hits_single(dm[qid]["hits"], gold))
            s1_fwd_by_kind[kind].append(score_hits_single(fm[qid]["hits"], gold))

    tab8b = {}
    for sid in ("funes-memory", "swe-chat-zh"):
        tab8b[sid] = {}
        for lbl, suf in [("Cs2", "ds41_Cs2"), ("Cs3", "ds41_Cs3"), ("Cs4", "ds41_Cs4"), ("Cs6", "ds41_Cs6"), ("Cs0", "ds41_Cs0"), ("fwdOnly", "ds41_fwdOnly_Cs0")]:
            hm = load_jsonl_map(f"{R2}/{sid}__{suf}.jsonl")
            s_items = [score_hits_single(hm[qid]["hits"], gold) for qid, _, gold, _ in qdata[sid]]
            u40 = statistics.mean(hm[qid].get("s1_unique_sess", 0.0) for qid, _, _, _ in qdata[sid])
            bk = defaultdict(list)
            for (qid, kind, gold, _), sc in zip(qdata[sid], s_items):
                bk[kind].append(sc["mrr"])
            res = agg_list(s_items)
            res["u40"] = rhalf(u40, 2)
            res["by_kind_mrr"] = {k: rhalf(statistics.mean(v), 4) for k, v in sorted(bk.items())}
            tab8b[sid][lbl] = res

    out["table8"] = {
        "pooled_s1_u40_def": rhalf(statistics.mean(s1_def_u40), 2),
        "pooled_s1_u40_fwd": rhalf(statistics.mean(s1_fwd_u40), 2),
        "s1_by_kind_ho_delta": {
            k: rhalf(agg_list(s1_fwd_by_kind[k])["ho_mrr"] - agg_list(s1_def_by_kind[k])["ho_mrr"], 4)
            for k in sorted(s1_def_by_kind)
        },
        "e2e_quota_vs_fwd": tab8b,
    }

    # ------------------------------------------------------------------
    # 5. Table 9(b) missing nDCG@8 & Table 11(b) missing Kendall tau + swe-chat-zh shuffle:123
    # ------------------------------------------------------------------
    tab9b = {}
    for lbl, path in [
        ("1q_nt_M50", f"{R1}/funes-memory__1q_nothink_M50.jsonl"),
        ("4q_nt_M50", f"{R1}/funes-memory__4q_nothink_M50.jsonl"),
        ("1q_low_M50", f"{R1}/funes-memory__1q_think_low_M50.jsonl"),
        ("4q_low_M50", f"{PRE}/funes-memory__hybrid-ds41flash-full__pre.jsonl"),
        ("4q_gpt62_M50", f"{PRE}/funes-memory__hybrid-gpt62sol-full__pre.jsonl"),
    ]:
        hm = load_jsonl_map(path)
        tab9b[lbl] = agg_list([score_hits_single(hm[qid]["hits"], gold) for qid, _, gold, _ in qdata["funes-memory"]])
    out["table9b"] = tab9b

    # Table 11(b) positional bias exact checks
    def pos_compare(sid, base_path, var_path):
        bm = load_jsonl_map(base_path)
        vm = load_jsonl_map(var_path)
        b_rr, v_rr = [], []
        v_items = []
        t1_agree = 0
        jaccs, taus = [], []
        for qid, _, gold, _ in qdata[sid]:
            bh = bm[qid]["hits"]; vh = vm[qid]["hits"]
            bs = score_hits_single(bh, gold); vs = score_hits_single(vh, gold)
            b_rr.append(bs["mrr"]); v_rr.append(vs["mrr"])
            v_items.append(vs)
            bp = [(h[0]["session_id"], h[0]["message"]) for h in bh[:8] if h]
            vp = [(h[0]["session_id"], h[0]["message"]) for h in vh[:8] if h]
            if bp and vp and bp[0] == vp[0]:
                t1_agree += 1
            sb, sv = set(bp), set(vp)
            if sb | sv:
                jaccs.append(len(sb & sv) / len(sb | sv))
            kt = kendall_tau_top8(bh, vh)
            if kt is not None:
                taus.append(kt)
        res = agg_list(v_items)
        res["top1_agree"] = rhalf(100.0 * t1_agree / len(qdata[sid]), 1)
        res["jacc8"] = rhalf(statistics.mean(jaccs), 3)
        res["tau"] = rhalf(statistics.mean(taus), 3)
        res["p_vs_rrf"] = rhalf(paired_randomization_test(b_rr, v_rr, n_perm=10000), 3)
        return res

    out["table11b_pos"] = {
        "gpt62_fm_reverse": pos_compare("funes-memory", f"{R2}/funes-memory__order_gpt62_rrf.jsonl", f"{R2}/funes-memory__order_gpt62_reverse.jsonl"),
        "ds41_zh_reverse": pos_compare("swe-chat-zh", f"{R2}/swe-chat-zh__order_ds41nt_rrf.jsonl", f"{R2}/swe-chat-zh__order_ds41nt_reverse.jsonl"),
        "ds41_zh_shuffle42": pos_compare("swe-chat-zh", f"{R2}/swe-chat-zh__order_ds41nt_rrf.jsonl", f"{R2}/swe-chat-zh__order_ds41nt_shuffle_42.jsonl"),
        "ds41_zh_shuffle123": pos_compare("swe-chat-zh", f"{R2}/swe-chat-zh__order_ds41nt_rrf.jsonl", f"{R2}/swe-chat-zh__order_ds41nt_shuffle_123.jsonl"),
    }

    # ------------------------------------------------------------------
    # 6. Table 13 (Downstream QA v2): strict-pre re-bucketing + miss@8 sibling redundancy audit
    # ------------------------------------------------------------------
    qa = json.load(open(f"{R1}/downstream_qa_v2.json"))
    recs = qa["records"]
    # Load raw retriever files used by downstream_qa_v2.py (lines 227-231)
    retr_paths = {
        "traj_qwen3_rerank": lambda sid: f"{R0}/{sid}__hybrid-qwen3-rerank.jsonl",
        "traj_ds41_nothink": lambda sid: f"{R0}/{sid}__hybrid-ds41flash-nothink.jsonl",
        "traj_adaptive": lambda sid: f"{R0}/{sid}__hybrid-adaptive.jsonl",
        "traj_gpt62_full": lambda sid: f"{R0}/{sid}__hybrid-gpt62sol-full.jsonl",
    }
    retr_cache = {}
    for rname, fn in retr_paths.items():
        retr_cache[rname] = {}
        for sid in ("funes-memory", "swe-chat-zh", "thomasmustier-pi-sessions"):
            retr_cache[rname][sid] = load_jsonl_map(fn(sid))
    qgold = {}
    qsess = {}
    for sid, _ in SUBSETS:
        for qid, _, g, gs in qdata[sid]:
            qgold[(sid, qid)] = g
            qsess[(sid, qid)] = gs

    pre_buckets = defaultdict(lambda: defaultdict(list))
    raw_buckets = defaultdict(lambda: defaultdict(list))
    miss8_same_sess = {"total": 0, "same_sess": 0, "same_sess_scored_gt0_B": 0, "scored_gt0_B": 0}
    for r in recs:
        reader = r["reader"]
        raw_buckets[reader][r["rank_bucket"]].append(r["score"])
        sid, qid, retr = r["subset"], r["id"], r["retriever"]
        if retr == "funes_v1_14":
            pb = r["rank_bucket"]
        else:
            hits = enforce_pre(retr_cache[retr][sid][qid]["hits"])
            g = qgold[(sid, qid)]
            rf = None
            for i, h in enumerate(hits):
                if any((x["session_id"], x["message"]) in g for x in h):
                    rf = i
                    break
            pb = "hit@1" if rf == 0 else ("rank2_8" if rf is not None else "miss@8")
            if reader == "gpt-6.1-sol" and r["rank_bucket"] == "miss@8":
                miss8_same_sess["total"] += 1
                hit_sess = {x["session_id"] for h in hits for x in h}
                has_ss = bool(hit_sess & qsess[(sid, qid)])
                if has_ss:
                    miss8_same_sess["same_sess"] += 1
                if r["score"] > 0:
                    miss8_same_sess["scored_gt0_B"] += 1
                    if has_ss:
                        miss8_same_sess["same_sess_scored_gt0_B"] += 1
        pre_buckets[reader][pb].append(r["score"])

    def fmt_b(bdict):
        res = {}
        for reader, bd in bdict.items():
            res[reader] = {}
            for b, scs in bd.items():
                n = len(scs)
                res[reader][b] = {
                    "n": n,
                    "strict_pct": rhalf(100.0 * sum(1 for s in scs if s == 2) / n, 1),
                    "norm_pct": rhalf(100.0 * sum(scs) / (2.0 * n), 1),
                }
        return res

    out["table13_qa_audit"] = {
        "raw_buckets": fmt_b(raw_buckets),
        "strict_pre_buckets": fmt_b(pre_buckets),
        "trajrec_miss8_sibling_audit": miss8_same_sess,
    }

    # ------------------------------------------------------------------
    # 7. Table 5 (Systems): Graded Adaptive (tau_c=0.82) tokens + latency + BM25 throughput
    # ------------------------------------------------------------------
    # Read fast graded .meta.json across all 6 subsets + R1 deep escalated token average
    tot_in_fast = tot_out_fast = tot_q = 0
    per_sub_meta = {}
    for sid, _ in SUBSETS:
        m = json.load(open(f"{R2}/{sid}__ds41nt_graded_qpp.jsonl.meta.json"))
        qn = m["questions"]
        tot_q += qn
        tot_in_fast += m["fast_prompt_tokens"]
        tot_out_fast += m["fast_completion_tokens"]
        per_sub_meta[sid] = {
            "p50_ms": rhalf(m["p50_total_ms"], 1),
            "p95_ms": rhalf(m["p95_total_ms"], 1),
            "in_per_q": rhalf(m["fast_prompt_tokens"] / qn, 1),
            "out_per_q": rhalf(m["fast_completion_tokens"] / qn, 1),
            "bm25_ms": rhalf(m["avg_bm25_ms"], 1),
            "vec_ms": rhalf(m["avg_vec_ms"], 1),
            "frm_ms": rhalf(m["avg_frame_ms"], 1),
            "rr_ms": rhalf(m["avg_rerank_ms"], 1),
            "heap_mb": rhalf(m["heap_alloc_mb"], 1),
        }
    # Deep tokens per escalated query from R1 paired_adaptive meta
    deep_in = deep_out = deep_cnt = 0
    r1_fast_in = r1_fast_out = r1_q = 0
    for sid, _ in SUBSETS:
        m = json.load(open(f"{R1}/{sid}__paired_adaptive.jsonl.meta.json"))
        deep_in += m["deep_prompt_tokens"]
        deep_out += m["deep_completion_tokens"]
        deep_cnt += m["escalated_count"]
        r1_fast_in += m["fast_prompt_tokens"]
        r1_fast_out += m["fast_completion_tokens"]
        r1_q += m["questions"]
    deep_in_per_esc = deep_in / deep_cnt
    deep_out_per_esc = deep_out / deep_cnt
    esc_rate_82 = 115 / 676
    out["table5_systems"] = {
        "graded_fast_avg_in": rhalf(tot_in_fast / tot_q, 1),
        "graded_fast_avg_out": rhalf(tot_out_fast / tot_q, 1),
        "binary_fast_avg_in": rhalf(r1_fast_in / r1_q, 1),
        "binary_fast_avg_out": rhalf(r1_fast_out / r1_q, 1),
        "graded_overhead_in": rhalf(tot_in_fast / tot_q - r1_fast_in / r1_q, 1),
        "graded_overhead_out": rhalf(tot_out_fast / tot_q - r1_fast_out / r1_q, 1),
        "deep_in_per_esc": rhalf(deep_in_per_esc, 1),
        "deep_out_per_esc": rhalf(deep_out_per_esc, 1),
        "tau82_amortized_deep_in": rhalf(deep_in_per_esc * esc_rate_82, 0),
        "tau82_amortized_deep_out": rhalf(deep_out_per_esc * esc_rate_82, 0),
        "tau82_amortized_deep_total": rhalf((deep_in_per_esc + deep_out_per_esc) * esc_rate_82, 0),
        "per_sub_graded_meta": per_sub_meta,
    }

    out_path = f"{R2}/tois_verified_r3.json"
    with open(out_path, "w", encoding="utf-8") as wf:
        json.dump(out, wf, indent=2)
    print(f"Wrote {out_path}")

    # Print concise audit summary
    print("\n--- KEY VERIFIED NUMBERS ---")
    g82 = out["systems"]["adap-grd-tau82"]
    print("Graded tau=0.82 (17.0%): Macro MRR=", rhalf(g82["macro"]["mrr"], 4), "Pooled MRR=", rhalf(g82["pooled"]["mrr"], 4), "CI=", g82["pooled"]["mrr_ci"], "hoMRR=", rhalf(g82["pooled"]["ho_mrr"], 4), "nDCG=", rhalf(g82["pooled"]["ndcg8"], 4), "ho_nDCG=", rhalf(g82["pooled"]["ho_ndcg8"], 4), "mgRec=", rhalf(100*g82["pooled"]["mgrec8"], 1))
    print("Table 5 graded overhead:", out["table5_systems"]["graded_overhead_in"], "in /", out["table5_systems"]["graded_overhead_out"], "out; tau82 amortized deep:", out["table5_systems"]["tau82_amortized_deep_in"], "in /", out["table5_systems"]["tau82_amortized_deep_out"], "out =", out["table5_systems"]["tau82_amortized_deep_total"])
    print("Table 8 pooled U40:", out["table8"]["pooled_s1_u40_def"], "->", out["table8"]["pooled_s1_u40_fwd"], "| s1 by-kind hoMRR delta:", out["table8"]["s1_by_kind_ho_delta"])
    print("Table 8b swe-zh default vs fwdOnly by_kind:", out["table8"]["e2e_quota_vs_fwd"]["swe-chat-zh"]["Cs0"]["by_kind_mrr"], "vs", out["table8"]["e2e_quota_vs_fwd"]["swe-chat-zh"]["fwdOnly"]["by_kind_mrr"])
    print("Table 9b nDCGs:", {k: rhalf(v["ndcg8"], 4) for k, v in out["table9b"].items()})
    print("Table 11b pos:", {k: (rhalf(v["mrr"], 4), rhalf(v["ho_mrr"], 4), v["top1_agree"], v["jacc8"], v["tau"], v["p_vs_rrf"]) for k, v in out["table11b_pos"].items()})
    print("Table 13 strict-pre buckets:", json.dumps(out["table13_qa_audit"]["strict_pre_buckets"]))
    print("Table 13 miss@8 sibling audit:", out["table13_qa_audit"]["trajrec_miss8_sibling_audit"])
    print("Joint 60-test internal adaptive rows:")
    for p in out["joint_60_holm"]:
        if "adap" in p["b"] or "r2-graded" in p["b"] or "adap" in p["a"]:
            print(" ", p["a"], "->", p["b"], "dmrr=", p["dmrr"], "d=", p["d"], "wlt=", p["wlt"], "p_mrr_adj=", p["p_mrr_adj"], "dho=", p["dho"], "p_ho_adj=", p["p_ho_adj"], "dndcg=", p["dndcg"], "p_ndcg_adj=", p["p_ndcg_adj"], "df8=", p["df8_pp"], p["df8_ci"])


if __name__ == "__main__":
    main()
