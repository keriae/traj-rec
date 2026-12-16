#!/usr/bin/env python3
"""Master Verification & Statistical Recomputation Suite (Round 3).

Computes and verifies EVERY table & figure metric directly from JSONL hit logs on disk:
  - Official funes v1.14.0 raw hit logs (eval/results/funes_v114_official/*.jsonl):
      exact MRR, hoMRR, strict monotonic ho-nDCG@8, reading-order stream s-nDCG, mgRec@8,
      and full paired randomization tests vs. ALL traj-rec tiers including Graded (tau_c=0.82).
  - M4: Reading-order deduplicated turn-stream s-nDCG & primary-turn ho-nDCG@8 (strictly monotonic,
      upper bound 1.0, never penalizing multi-gold Hit #1), plus 6-subset backfilled incremental dedup.
  - M5: Complete 6-subset Asymmetric Causal Pointwise Context (Qwen3-Reranker-4B --rerank-ctx-mode asym)
      paired against both symmetric +ctx and context-free no-ctx.
  - M6: Complete 6-subset End-to-End Forward-Only (alpha_bwd=0) including 50%-decision SW-PT,
      stopword-filter latency-vs-accuracy ablation (FM, SW-ZH, PI), and matched pre-stopword SW-ZH M=50.
  - M3: Live AdaptiveRecallService (tau_c=0.82) latency (p50/p90/p95), RAM, and separated fast /
      deep-expander / deep-reranker / reasoning token accounting.
  - M1: Strict-pre Downstream Grounded QA v3 summary (5 headline retrievers x 2 readers, 0 pre violations).
  - M7: LongMemEval-S (120 stratified Qs, 5,424 sessions) zero-tune external validity transfer summary.
"""
import collections
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
import statistics

from longmemeval_transfer import score_run as score_lme_run
from significance import bootstrap_ci, holm_bonferroni, paired_randomization_test

DATA = os.environ.get("RECALL_EVAL_DATA", "/tmp/traj-rec-r3/recall-eval")
R0 = "eval/results"
R1 = "eval/results/r1_revisions"
PRE = "eval/results/r1_revisions/pre_normalized"
R2 = "eval/results/r2_tois"
R3 = "eval/results/r3_tois"
FUNES = "eval/results/funes_v114_official"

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


def score_hits_single(hits, gold):
    hits = (hits or [])[:8]
    rf = rp = None
    seen_f, seen_p, seen_stream = set(), set(), set()
    dcg_bin = dcg_p = dcg_stream = 0.0
    stream_pos = 0
    for i, h in enumerate(hits):
        refs = {(x["session_id"], x["message"]) for x in h}
        matched = refs & gold
        if matched and rf is None:
            rf = i
        new_f = matched - seen_f
        if new_f:
            dcg_bin += 1.0 / math.log2(i + 2)
            seen_f |= new_f
        if h:
            p = (h[0]["session_id"], h[0]["message"])
            if p in gold:
                if rp is None:
                    rp = i
                if p not in seen_p:
                    dcg_p += 1.0 / math.log2(i + 2)
                    seen_p.add(p)
        for x in h:
            tk = (x["session_id"], x["message"])
            if tk in seen_stream:
                continue
            seen_stream.add(tk)
            stream_pos += 1
            if tk in gold:
                dcg_stream += 1.0 / math.log2(stream_pos + 1)
    idcg8 = sum(1.0 / math.log2(k + 2) for k in range(min(len(gold), 8)))
    idcg_all = sum(1.0 / math.log2(k + 2) for k in range(len(gold)))
    return {
        "mrr": 1.0 / (rf + 1) if rf is not None else 0.0,
        "ho_mrr": 1.0 / (rp + 1) if rp is not None else 0.0,
        "h1": 1 if rf == 0 else 0,
        "f8": 1 if rf is not None else 0,
        "ho_f8": 1 if rp is not None else 0,
        "bin_ndcg8": dcg_bin / idcg8 if idcg8 > 0 else 0.0,
        "ho_ndcg8": dcg_p / idcg8 if idcg8 > 0 else 0.0,
        "stream_ndcg": dcg_stream / idcg_all if idcg_all > 0 else 0.0,
        "mgrec8": len(seen_f) / len(gold) if gold else 0.0,
        "n_hits": len(hits),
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
        "bin_ndcg8": sum(x["bin_ndcg8"] for x in items) / n,
        "ho_ndcg8": sum(x["ho_ndcg8"] for x in items) / n,
        "stream_ndcg": sum(x["stream_ndcg"] for x in items) / n,
        "mgrec8": sum(x["mgrec8"] for x in items) / n,
        "avg_hits": sum(x["n_hits"] for x in items) / n,
    }


def pair_stats(fa, fb, n_perm=10000):
    xs_m = [x["mrr"] for x in fa]
    ys_m = [x["mrr"] for x in fb]
    xs_h = [x["ho_mrr"] for x in fa]
    ys_h = [x["ho_mrr"] for x in fb]
    xs_s = [x["stream_ndcg"] for x in fa]
    ys_s = [x["stream_ndcg"] for x in fb]
    xs_hn = [x["ho_ndcg8"] for x in fa]
    ys_hn = [x["ho_ndcg8"] for x in fb]
    xs_f8 = [x["f8"] for x in fa]
    ys_f8 = [x["f8"] for x in fb]
    n = len(xs_m)
    diffs = [y - x for x, y in zip(xs_m, ys_m)]
    dm = sum(diffs) / n
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    d = dm / sd if sd > 1e-12 else 0.0
    w = sum(1 for v in diffs if v > 1e-12)
    l = sum(1 for v in diffs if v < -1e-12)
    t = n - w - l
    df8_diffs = [100.0 * (y - x) for x, y in zip(xs_f8, ys_f8)]
    lo, hi = bootstrap_ci(df8_diffs, n_boot=5000, seed=42)
    return {
        "dmrr": rhalf(dm, 4),
        "d": rhalf(d, 2),
        "wlt": f"{w}/{l}/{t}",
        "p_mrr_raw": paired_randomization_test(xs_m, ys_m, n_perm=n_perm),
        "dho": rhalf(sum(y - x for x, y in zip(xs_h, ys_h)) / n, 4),
        "p_ho_raw": paired_randomization_test(xs_h, ys_h, n_perm=n_perm),
        "dsndcg": rhalf(sum(y - x for x, y in zip(xs_s, ys_s)) / n, 4),
        "p_sndcg_raw": paired_randomization_test(xs_s, ys_s, n_perm=n_perm),
        "dhondcg": rhalf(sum(y - x for x, y in zip(xs_hn, ys_hn)) / n, 4),
        "p_hondcg_raw": paired_randomization_test(xs_hn, ys_hn, n_perm=n_perm),
        "df8_pp": rhalf(sum(df8_diffs) / n, 1),
        "df8_ci": [rhalf(lo, 1), rhalf(hi, 1)],
    }


def main():
    qdata = load_questions()
    out = {}

    def load_sys(path_fn, field="hits"):
        per_sub = {}
        flat = []
        by_kind = collections.defaultdict(list)
        for sid, _ in SUBSETS:
            p = path_fn(sid)
            if not os.path.exists(p):
                return None
            hm = load_jsonl_map(p)
            s_items = []
            for qid, kind, gold, _ in qdata[sid]:
                sc = score_hits_single(hm[qid].get(field, []), gold)
                s_items.append(sc)
                flat.append(sc)
                by_kind[kind].append(sc)
            per_sub[sid] = agg_list(s_items)
        macro = {
            k: sum(per_sub[s][k] for s, _ in SUBSETS) / 6.0
            for k in ("mrr", "ho_mrr", "bin_ndcg8", "ho_ndcg8", "stream_ndcg", "mgrec8")
        }
        macro["f8"] = sum(per_sub[s]["f8"] / per_sub[s]["n"] for s, _ in SUBSETS) / 6.0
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

    specs = {
        "funes-official": (lambda s: f"{FUNES}/{s}.jsonl", "hits"),
        "bm25-pre": (lambda s: f"{R1}/{s}__bm25_pre.jsonl", "hits"),
        "bm25-inc": (lambda s: f"{R1}/{s}__bm25_incremental.jsonl", "hits"),
        "bm25-inc-bf": (lambda s: f"{R3}/{s}__bm25_inc_backfill.jsonl", "hits"),
        "hybrid-pre": (lambda s: f"{R1}/{s}__hybrid_pre.jsonl", "hits"),
        "hybrid-inc": (lambda s: f"{R1}/{s}__hybrid_incremental.jsonl", "hits"),
        "hybrid-inc-bf": (lambda s: f"{R3}/{s}__hybrid_inc_backfill.jsonl", "hits"),
        "qwen3-ctx-pre": (lambda s: f"{PRE}/{s}__hybrid-qwen3-rerank__pre.jsonl", "hits"),
        "qwen3-noctx-pre": (lambda s: f"{R2}/{s}__qwen3_noctx_pre.jsonl", "hits"),
        "qwen3-asym-pre": (lambda s: f"{R3}/{s}__qwen3_asym_pre.jsonl", "hits"),
        "ds41-nt-bin": (lambda s: f"{R1}/{s}__paired_adaptive.jsonl", "fast_hits"),
        "ds41-nt-grd": (lambda s: f"{R2}/{s}__ds41nt_graded_qpp.jsonl", "hits"),
        "ds41-fwdOnly-6set": (
            lambda s: f"{R2}/{s}__ds41_fwdOnly_Cs0.jsonl" if s in ("funes-memory", "swe-chat-zh") else f"{R3}/{s}__ds41_fwdOnly_Cs0.jsonl",
            "hits",
        ),
        "adap-bin": (lambda s: f"{R1}/{s}__paired_adaptive.jsonl", "hits"),
        "ds41-full-pre": (lambda s: f"{PRE}/{s}__hybrid-ds41flash-full__pre.jsonl", "hits"),
        "gpt62-full-pre": (lambda s: f"{PRE}/{s}__hybrid-gpt62sol-full__pre.jsonl", "hits"),
    }

    sys_map = {}
    for k, (fn, fld) in specs.items():
        res = load_sys(fn, fld)
        if res is not None:
            sys_map[k] = res
        else:
            print(f"[WARN] missing files for {k}")

    # Online scalar-threshold Graded Adaptive (tau_c=0.80 & tau_c=0.82/0.85)
    for tau, key in [(0.80, "adap-grd-tau80"), (0.82, "adap-grd-tau82")]:
        per_sub = {}
        flat = []
        by_kind = collections.defaultdict(list)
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
        macro = {k: sum(per_sub[s][k] for s, _ in SUBSETS) / 6.0 for k in ("mrr", "ho_mrr", "bin_ndcg8", "ho_ndcg8", "stream_ndcg", "mgrec8")}
        macro["f8"] = sum(per_sub[s]["f8"] / per_sub[s]["n"] for s, _ in SUBSETS) / 6.0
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

    out["systems"] = {k: {kk: vv for kk, vv in v.items() if kk != "_flat"} for k, v in sys_map.items()}

    # Joint Holm-Bonferroni family (24 pairs x 3 primary metrics = 72 tests: MRR, hoMRR, s-nDCG)
    pair_specs = [
        ("funes-official", "qwen3-ctx-pre"),
        ("funes-official", "qwen3-noctx-pre"),
        ("funes-official", "qwen3-asym-pre"),
        ("funes-official", "ds41-nt-bin"),
        ("funes-official", "adap-bin"),
        ("funes-official", "adap-grd-tau82"),
        ("funes-official", "ds41-full-pre"),
        ("funes-official", "gpt62-full-pre"),
        ("bm25-pre", "bm25-inc"),
        ("bm25-pre", "bm25-inc-bf"),
        ("bm25-inc", "bm25-inc-bf"),
        ("hybrid-pre", "hybrid-inc"),
        ("hybrid-pre", "hybrid-inc-bf"),
        ("hybrid-inc", "hybrid-inc-bf"),
        ("bm25-pre", "hybrid-pre"),
        ("hybrid-pre", "qwen3-noctx-pre"),
        ("qwen3-ctx-pre", "qwen3-noctx-pre"),
        ("qwen3-noctx-pre", "qwen3-asym-pre"),
        ("qwen3-asym-pre", "ds41-nt-bin"),
        ("ds41-nt-bin", "ds41-fwdOnly-6set"),
        ("ds41-nt-bin", "adap-bin"),
        ("ds41-nt-bin", "ds41-nt-grd"),
        ("ds41-nt-grd", "adap-grd-tau82"),
        ("adap-grd-tau82", "gpt62-full-pre"),
        ("ds41-full-pre", "gpt62-full-pre"),
    ]
    all_pairs = []
    for a, b in pair_specs:
        if a not in sys_map or b not in sys_map:
            continue
        st = pair_stats(sys_map[a]["_flat"], sys_map[b]["_flat"], n_perm=10000)
        st["a"] = a
        st["b"] = b
        all_pairs.append(st)

    raw_p = []
    for p in all_pairs:
        raw_p.extend([p["p_mrr_raw"], p["p_ho_raw"], p["p_sndcg_raw"]])
    adj_p = holm_bonferroni(raw_p)
    for i, p in enumerate(all_pairs):
        p["p_mrr_adj"] = rhalf(adj_p[3 * i], 4)
        p["p_ho_adj"] = rhalf(adj_p[3 * i + 1], 4)
        p["p_sndcg_adj"] = rhalf(adj_p[3 * i + 2], 4)
    out["joint_holm_family"] = {"n_pairs": len(all_pairs), "n_tests": len(raw_p), "pairs": all_pairs}

    # Per-subset paired randomization vs funes-official for ALL headline tiers (including Graded tau=0.82 & Qwen3 asym!)
    per_sub_vs_funes = {}
    for sys_k in ("qwen3-noctx-pre", "qwen3-asym-pre", "ds41-nt-bin", "adap-grd-tau82", "ds41-full-pre", "gpt62-full-pre"):
        if sys_k not in sys_map:
            continue
        per_sub_vs_funes[sys_k] = {}
        offset = 0
        for sid, _ in SUBSETS:
            n_s = len(qdata[sid])
            fa = [x["mrr"] for x in sys_map["funes-official"]["_flat"][offset : offset + n_s]]
            fb = [x["mrr"] for x in sys_map[sys_k]["_flat"][offset : offset + n_s]]
            per_sub_vs_funes[sys_k][sid] = {
                "dmrr": rhalf(sum(y - x for x, y in zip(fa, fb)) / n_s, 4),
                "p_raw": rhalf(paired_randomization_test(fa, fb, n_perm=10000), 4),
            }
            offset += n_s
    out["per_subset_vs_funes_official"] = per_sub_vs_funes

    # M6: Stopword-filter latency vs accuracy ablation
    stop_abl = {}
    for sid in ("funes-memory", "swe-chat-zh", "thomasmustier-pi-sessions"):
        stop_abl[sid] = {}
        for tag in ("stopfilter_w1", "nostopfilter_w1"):
            p = f"{R3}/{sid}__bm25_{tag}.jsonl"
            if not os.path.exists(p):
                continue
            hm = load_jsonl_map(p)
            meta = json.load(open(p + ".meta.json"))
            items = [score_hits_single(hm[qid]["hits"], gold) for qid, _, gold, _ in qdata[sid]]
            agg = agg_list(items)
            stop_abl[sid][tag] = {
                "p50_ms": meta["p50_total_ms"],
                "p95_ms": meta["p95_total_ms"],
                "avg_bm25_ms": rhalf(meta["avg_bm25_ms"], 1),
                "elapsed_sec": rhalf(meta["elapsed_sec"], 1),
                "f8": agg["f8"],
                "n": agg["n"],
                "mrr": rhalf(agg["mrr"], 4),
                "ho_mrr": rhalf(agg["ho_mrr"], 4),
            }
    out["stopword_ablation"] = stop_abl

    # M6: Matched pre-stopword SW-ZH M=50
    p_m50 = f"{R3}/swe-chat-zh__e2e_full_M50_matched_nostop.jsonl"
    if os.path.exists(p_m50):
        hm = load_jsonl_map(p_m50)
        out["swzh_m50_matched_nostop"] = agg_list([score_hits_single(hm[qid]["hits"], gold) for qid, _, gold, _ in qdata["swe-chat-zh"]])

    # M3: Live AdaptiveRecallService telemetry
    live_adap = {}
    live_flat, live_fflat, live_sub_mrrs = [], [], []
    tot_q = tot_esc = fin = fout = din = dout = ein = eout = 0
    all_live_lats = []
    for sid, _ in SUBSETS:
        p = f"{R3}/{sid}__live_graded_tau82.jsonl"
        if os.path.exists(p) and os.path.exists(p + ".meta.json"):
            hm = load_jsonl_map(p)
            meta = json.load(open(p + ".meta.json"))
            items = [score_hits_single(hm[qid]["hits"], gold) for qid, _, gold, _ in qdata[sid]]
            fitems = [score_hits_single(hm[qid].get("fast_hits", hm[qid]["hits"]), gold) for qid, _, gold, _ in qdata[sid]]
            for qid, _, _, _ in qdata[sid]:
                if "total_ms" in hm[qid]:
                    all_live_lats.append(int(hm[qid]["total_ms"]))
            agg_i = agg_list(items)
            live_sub_mrrs.append(agg_i["mrr"])
            live_flat.extend(items)
            live_fflat.extend(fitems)
            tot_q += meta["questions"]
            tot_esc += meta["escalated_count"]
            fin += meta["fast_prompt_tokens"]
            fout += meta["fast_completion_tokens"]
            din += meta["deep_prompt_tokens"]
            dout += meta["deep_completion_tokens"]
            ein += meta.get("deep_exp_prompt_tokens", 0)
            eout += meta.get("deep_exp_completion_tokens", 0)
            live_adap[sid] = {
                "meta": meta,
                "live": agg_i,
                "fast": agg_list(fitems),
            }
    if live_flat and tot_q == 676:
        all_live_lats.sort()
        p50_all = all_live_lats[len(all_live_lats) // 2] if all_live_lats else 0
        p95_all = all_live_lats[int((len(all_live_lats) - 1) * 0.95)] if all_live_lats else 0
        live_adap["pooled_676"] = {
            "escalated_count": tot_esc,
            "escalation_rate": rhalf(tot_esc / tot_q, 4),
            "macro_mrr": rhalf(statistics.mean(live_sub_mrrs), 4),
            "live": agg_list(live_flat),
            "fast": agg_list(live_fflat),
            "p50_ms": p50_all,
            "p95_ms": p95_all,
            "fast_in_per_q": rhalf(fin / tot_q, 1),
            "fast_out_per_q": rhalf(fout / tot_q, 1),
            "deep_exp_in_per_esc": rhalf(ein / max(1, tot_esc), 1),
            "deep_exp_out_per_esc": rhalf(eout / max(1, tot_esc), 1),
            "deep_rr_in_per_esc": rhalf(din / max(1, tot_esc), 1),
            "deep_rr_out_per_esc": rhalf(dout / max(1, tot_esc), 1),
            "deep_exp_in_amort": rhalf(ein / tot_q, 1),
            "deep_exp_out_amort": rhalf(eout / tot_q, 1),
            "deep_rr_in_amort": rhalf(din / tot_q, 1),
            "deep_rr_out_amort": rhalf(dout / tot_q, 1),
            "deep_total_in_amort": rhalf((ein + din) / tot_q, 1),
            "deep_total_out_amort": rhalf((eout + dout) / tot_q, 1),
        }
    out["live_adaptive_tau82"] = live_adap

    # M1: Strict-pre Downstream QA v3
    qa_p = f"{R3}/downstream_qa_v3_strict_pre.json"
    if os.path.exists(qa_p):
        out["downstream_qa_v3"] = json.load(open(qa_p))["summary"]

    # M7: LongMemEval-S external validity summary
    lme_q = "/tmp/traj-rec-r3/longmemeval_s120/questions.jsonl"
    lme_dir = f"{R3}/longmemeval"
    if os.path.exists(lme_q) and os.path.isdir(lme_dir):
        lme_out = {}
        for fn in sorted(os.listdir(lme_dir)):
            if fn.endswith(".jsonl"):
                k = fn.replace("lme120__", "").replace(".jsonl", "")
                lme_out[k] = score_lme_run(lme_q, os.path.join(lme_dir, fn))
                mp = os.path.join(lme_dir, fn + ".meta.json")
                if os.path.exists(mp):
                    m = json.load(open(mp))
                    lme_out[k]["escalated_count"] = m.get("escalated_count", 0)
                    lme_out[k]["escalation_rate"] = rhalf(m.get("escalation_rate", 0.0), 4)
                    lme_out[k]["fallbacks"] = m.get("fallback_count", 0)
        out["longmemeval_s120"] = lme_out

    os.makedirs(R3, exist_ok=True)
    out_path = f"{R3}/tois_verified_r4.json"
    with open(out_path, "w", encoding="utf-8") as wf:
        json.dump(out, wf, indent=2)
    print(f"Wrote {out_path}")

    print("\n=== ROUND-3 HEADLINE SUMMARY (676 QUERIES) ===")
    for k in (
        "funes-official", "bm25-pre", "bm25-inc", "bm25-inc-bf",
        "hybrid-pre", "hybrid-inc", "hybrid-inc-bf",
        "qwen3-ctx-pre", "qwen3-noctx-pre", "qwen3-asym-pre",
        "ds41-nt-bin", "ds41-fwdOnly-6set", "ds41-nt-grd",
        "adap-bin", "adap-grd-tau80", "adap-grd-tau82",
        "ds41-full-pre", "gpt62-full-pre",
    ):
        if k not in sys_map:
            continue
        p = sys_map[k]["pooled"]
        m = sys_map[k]["macro"]
        print(f"  {k:18s}: M.MRR={m['mrr']:.4f} P.MRR={p['mrr']:.4f} hoMRR={p['ho_mrr']:.4f} s-nDCG={p['stream_ndcg']:.4f} ho-nDCG={p['ho_ndcg8']:.4f} f@8={100*p['f8']/p['n']:.1f}% h@1={100*p['h1']/p['n']:.1f}%")


if __name__ == "__main__":
    main()
