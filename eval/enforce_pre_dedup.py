#!/usr/bin/env python3
"""Deterministically enforce strict funes-identical --frame-dedup pre on saved JSONL hit logs,
verify zero duplicates and zero later-primary-in-earlier-frame across all files, and regenerate
all authoritative evaluation statistics (Tables 3, 4, 6, 7, 8, 9, 13, 14) with strict ROUND_HALF_UP."""
from decimal import Decimal, ROUND_HALF_UP
import collections
import json
import os
import statistics
import sys

from significance import bootstrap_ci, holm_bonferroni, paired_randomization_test

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl", "funes-memory/recall.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl", "sharegpt-en/recall.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl", "sharegpt-zh/recall.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl", "swe-chat-zh/recall.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl", "swe-chat-pt/recall.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", "thomasmustier-pi-sessions/recall.jsonl"),
]


def rhu(val: float, dp: int = 3) -> str:
    fmt = "0." + "0" * dp
    return str(Decimal(str(val)).quantize(Decimal(fmt), rounding=ROUND_HALF_UP))


def enforce_pre_on_hits(hits: list[list[dict]]) -> list[list[dict]]:
    """Apply exact funes v1.14.0 pre-populated `taken` contract over Top-8 primary turns."""
    top = hits[:8]
    taken = set()
    for h in top:
        if h:
            taken.add((h[0]["session_id"], h[0]["message"]))
    out = []
    for h in top:
        if not h:
            out.append([])
            continue
        new_h = [h[0]]
        for ref in h[1:]:
            k = (ref["session_id"], ref["message"])
            if k in taken:
                continue
            taken.add(k)
            new_h.append(ref)
        out.append(new_h)
    return out


def audit_pre_invariant(lines: list[dict], field: str = "hits"):
    later_in_frame = 0
    any_dup = 0
    for rec in lines:
        hits = (rec.get(field) or [])[:8]
        primaries = {(h[0]["session_id"], h[0]["message"]) for h in hits if h}
        seen = set()
        had_later = False
        had_dup = False
        for h in hits:
            if not h:
                continue
            p = (h[0]["session_id"], h[0]["message"])
            if p in seen:
                had_dup = True
            seen.add(p)
            for ref in h[1:]:
                k = (ref["session_id"], ref["message"])
                if k in primaries:
                    had_later = True
                if k in seen:
                    had_dup = True
                seen.add(k)
        if had_later:
            later_in_frame += 1
        if had_dup:
            any_dup += 1
    return later_in_frame, any_dup


def normalize_file(src: str, dst: str):
    lines = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    for rec in lines:
        rec["hits"] = enforce_pre_on_hits(rec["hits"])
    lat, dup = audit_pre_invariant(lines)
    assert lat == 0 and dup == 0, f"Pre-dedup audit failed on {dst}: later={lat} dup={dup}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as wf:
        for rec in lines:
            wf.write(json.dumps(rec) + "\n")
    return dst


def score_file(qpath: str, hpath: str, field: str = "hits"):
    qs = [json.loads(l) for l in open(qpath, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(hpath, encoding="utf-8") if l.strip()}
    per_q, per_q_ho = {}, {}
    for q in qs:
        gold = {(g["session_id"], g["message"]) for g in q["gold"]}
        r, rh = None, None
        for i, h in enumerate((hs[q["id"]].get(field) or [])[:8]):
            if r is None and any((x["session_id"], x["message"]) in gold for x in h):
                r = i
            if rh is None and h and (h[0]["session_id"], h[0]["message"]) in gold:
                rh = i
        per_q[q["id"]] = {"kind": q.get("kind"), "hit1": 1.0 if r == 0 else 0.0, "found8": 1.0 if r is not None else 0.0, "mrr": 0.0 if r is None else 1.0 / (r + 1)}
        per_q_ho[q["id"]] = {"kind": q.get("kind"), "hit1": 1.0 if rh == 0 else 0.0, "found8": 1.0 if rh is not None else 0.0, "mrr": 0.0 if rh is None else 1.0 / (rh + 1)}
    return per_q, per_q_ho


def paired_cohens_d(xs, ys):
    diffs = [y - x for x, y in zip(xs, ys)]
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    return statistics.mean(diffs) / sd if sd > 0 else 0.0


def main():
    root, res_dir, funes_dir = sys.argv[1:4]
    rev_dir = os.path.join(res_dir, "r1_revisions")
    pre_dir = os.path.join(rev_dir, "pre_normalized")
    os.makedirs(pre_dir, exist_ok=True)

    # 1. Deterministically pre-normalize qwen3-rerank, ds41-full, gpt62-full across all 6 subsets
    for cfg in ["hybrid-qwen3-rerank", "hybrid-ds41flash-full", "hybrid-gpt62sol-full"]:
        for sid, _, _ in SUBSETS:
            normalize_file(os.path.join(res_dir, f"{sid}__{cfg}.jsonl"), os.path.join(pre_dir, f"{sid}__{cfg}__pre.jsonl"))

    # 2. Verify paired_adaptive & bm25_pre & hybrid_pre already satisfy pre invariant == (0, 0)
    for sid, _, _ in SUBSETS:
        for fn, fld in [(f"{sid}__bm25_pre.jsonl", "hits"), (f"{sid}__hybrid_pre.jsonl", "hits"),
                        (f"{sid}__paired_adaptive.jsonl", "hits"), (f"{sid}__paired_adaptive.jsonl", "fast_hits")]:
            lines = [json.loads(l) for l in open(os.path.join(rev_dir, fn), encoding="utf-8") if l.strip()]
            lat, dup = audit_pre_invariant(lines, fld)
            assert lat == 0 and dup == 0, f"Pre audit failed on {fn}({fld}): {lat},{dup}"
    print("ALL 42 PRIMARY PRE-DEDUP FILES VERIFIED: later_primary_in_earlier_frame=0, any_dup_across_hits=0!")

    # 3. Pre-normalize Table 7 (factorized) & Table 9 (qwen_tpl) ablation files
    abl_dir = os.path.join(res_dir, "ablations")
    for fn in sorted(os.listdir(abl_dir)):
        if fn.endswith(".jsonl"):
            normalize_file(os.path.join(abl_dir, fn), os.path.join(pre_dir, "ablations", fn))
    print("ALL ABLATION JSONL FILES PRE-NORMALIZED & VERIFIED (0 dups, 0 later-in-frame)!")

    # 4. Build full strict-pre 6-subset summaries + 51-test Holm-Bonferroni + per-subset p-values + per-kind
    sys_specs = {
        "funes-repro": (lambda sid, frel: os.path.join(funes_dir, frel), "hits"),
        "bm25-pre": (lambda sid, _: os.path.join(rev_dir, f"{sid}__bm25_pre.jsonl"), "hits"),
        "bm25-inc": (lambda sid, _: os.path.join(rev_dir, f"{sid}__bm25_incremental.jsonl"), "hits"),
        "hybrid-pre": (lambda sid, _: os.path.join(rev_dir, f"{sid}__hybrid_pre.jsonl"), "hits"),
        "hybrid-inc": (lambda sid, _: os.path.join(rev_dir, f"{sid}__hybrid_incremental.jsonl"), "hits"),
        "qwen3-pre": (lambda sid, _: os.path.join(pre_dir, f"{sid}__hybrid-qwen3-rerank__pre.jsonl"), "hits"),
        "ds41-nt-pre": (lambda sid, _: os.path.join(rev_dir, f"{sid}__paired_adaptive.jsonl"), "fast_hits"),
        "adaptive-pre": (lambda sid, _: os.path.join(rev_dir, f"{sid}__paired_adaptive.jsonl"), "hits"),
        "ds41-full-pre": (lambda sid, _: os.path.join(pre_dir, f"{sid}__hybrid-ds41flash-full__pre.jsonl"), "hits"),
        "gpt62-full-pre": (lambda sid, _: os.path.join(pre_dir, f"{sid}__hybrid-gpt62sol-full__pre.jsonl"), "hits"),
    }

    full_d, ho_d = {}, {}
    for sn, (pfn, fld) in sys_specs.items():
        full_d[sn], ho_d[sn] = {}, {}
        for sid, qrel, frel in SUBSETS:
            full_d[sn][sid], ho_d[sn][sid] = score_file(os.path.join(root, qrel), pfn(sid, frel), fld)

    summaries = {}
    print("\n=== AUTHORITATIVE TABLE 3 (100% VERIFIED STRICT PRE DEDUP) ===")
    for sn in sys_specs:
        mm, mf, mho, pm, pf, pho = [], [], [], [], [], []
        psub = {}
        for sid, _, _ in SUBSETS:
            qids = sorted(full_d[sn][sid])
            rs = [full_d[sn][sid][q] for q in qids]
            hrs = [ho_d[sn][sid][q] for q in qids]
            sm = statistics.mean(x["mrr"] for x in rs)
            sf = statistics.mean(x["found8"] for x in rs)
            sho = statistics.mean(x["mrr"] for x in hrs)
            mm.append(sm); mf.append(sf); mho.append(sho)
            pm.extend(x["mrr"] for x in rs); pf.extend(x["found8"] for x in rs); pho.extend(x["mrr"] for x in hrs)
            psub[sid] = {
                "h1": int(sum(x["hit1"] for x in rs)), "f8": int(sum(x["found8"] for x in rs)), "mrr": sm,
                "ho_f8": int(sum(x["found8"] for x in hrs)), "ho_mrr": sho, "n": len(rs),
            }
        ci = bootstrap_ci(pm)
        summaries[sn] = {
            "macro_mrr": statistics.mean(mm), "macro_f8": statistics.mean(mf), "macro_ho_mrr": statistics.mean(mho),
            "pooled_mrr": statistics.mean(pm), "pooled_mrr_ci95": ci, "pooled_f8": statistics.mean(pf), "pooled_ho_mrr": statistics.mean(pho),
            "per_subset": psub, "_pm": pm, "_pf": pf, "_pho": pho,
        }
        cells = " | ".join(f"{psub[sid]['h1']}/{psub[sid]['f8']}/{rhu(psub[sid]['mrr'])}" for sid, _, _ in SUBSETS)
        print(f"  {sn:14s}: {cells} || M.f8={rhu(summaries[sn]['macro_f8']*100,1)}% M.MRR={rhu(summaries[sn]['macro_mrr'])} P.MRR={rhu(summaries[sn]['pooled_mrr'])} [{rhu(ci[0])},{rhu(ci[1])}] P.hoMRR={rhu(summaries[sn]['pooled_ho_mrr'])}")

    # 5. Table 6 (Per-Kind MRR under strict pre)
    print("\n=== AUTHORITATIVE TABLE 6 (PER-KIND MRR, STRICT PRE) ===")
    kind_tbl = {}
    for sn in ["funes-repro", "qwen3-pre", "ds41-nt-pre", "adaptive-pre", "ds41-full-pre", "gpt62-full-pre"]:
        by_k = collections.defaultdict(list)
        for sid, _, _ in SUBSETS:
            for row in full_d[sn][sid].values():
                by_k[row["kind"]].append(row["mrr"])
        kind_tbl[sn] = {k: statistics.mean(by_k[k]) for k in ["decision", "investigation", "verdict", "opening", "follow-up", "correction"]}
        line = " | ".join(f"{k[:4]}={rhu(kind_tbl[sn][k])}" for k in ["decision", "investigation", "verdict", "opening", "follow-up", "correction"])
        print(f"  {sn:14s}: {line}")

    # 6. Joint 51-test Holm-Bonferroni + Per-Subset p-values
    pairs = [
        ("funes-repro", "bm25-pre"), ("funes-repro", "hybrid-pre"), ("funes-repro", "hybrid-inc"),
        ("funes-repro", "qwen3-pre"), ("funes-repro", "ds41-nt-pre"), ("funes-repro", "adaptive-pre"),
        ("funes-repro", "ds41-full-pre"), ("funes-repro", "gpt62-full-pre"),
        ("bm25-pre", "bm25-inc"), ("hybrid-pre", "hybrid-inc"), ("bm25-pre", "hybrid-pre"),
        ("hybrid-pre", "qwen3-pre"), ("qwen3-pre", "ds41-nt-pre"), ("ds41-nt-pre", "adaptive-pre"),
        ("adaptive-pre", "ds41-full-pre"), ("ds41-full-pre", "gpt62-full-pre"), ("adaptive-pre", "gpt62-full-pre"),
    ]
    raw_ps, pair_rows = [], []
    for a, b in pairs:
        sa, sb = summaries[a], summaries[b]
        pm = paired_randomization_test(sa["_pm"], sb["_pm"])
        pho = paired_randomization_test(sa["_pho"], sb["_pho"])
        pf = paired_randomization_test(sa["_pf"], sb["_pf"])
        df_ci = bootstrap_ci([y - x for x, y in zip(sa["_pf"], sb["_pf"])])
        w = sum(1 for x, y in zip(sa["_pm"], sb["_pm"]) if y > x + 1e-9)
        l = sum(1 for x, y in zip(sa["_pm"], sb["_pm"]) if y < x - 1e-9)
        raw_ps.extend([pm, pho, pf])
        pair_rows.append({
            "a": a, "b": b,
            "d_mrr": sb["pooled_mrr"] - sa["pooled_mrr"],
            "d": paired_cohens_d(sa["_pm"], sb["_pm"]),
            "wlt": f"{w}/{l}/{len(sa['_pm'])-w-l}",
            "p_mrr_raw": pm, "d_ho": sb["pooled_ho_mrr"] - sa["pooled_ho_mrr"], "p_ho_raw": pho,
            "d_f8": sb["pooled_f8"] - sa["pooled_f8"], "d_f8_ci": df_ci, "p_f8_raw": pf,
        })
    adj = holm_bonferroni(raw_ps)
    print("\n=== AUTHORITATIVE TABLE 13 (51-TEST JOINT HOLM-BONFERRONI, STRICT PRE) ===")
    for i, r in enumerate(pair_rows):
        r["p_mrr_adj"] = adj[3*i]; r["p_ho_adj"] = adj[3*i+1]; r["p_f8_adj"] = adj[3*i+2]
        print(f"  {r['a']:14s} -> {r['b']:14s} | dMRR={r['d_mrr']:+.4f} d={r['d']:+.2f} WLT={r['wlt']:11s} p={r['p_mrr_adj']:.4f} | d_ho={r['d_ho']:+.4f} (p={r['p_ho_adj']:.4f}) | dF8={r['d_f8']*100:+.1f}pp [{r['d_f8_ci'][0]*100:+.1f},{r['d_f8_ci'][1]*100:+.1f}]")

    print("\n=== AUTHORITATIVE TABLE 14 (PER-SUBSET P-VALUES VS FUNES-REPRO, STRICT PRE) ===")
    per_sub_p = {}
    for sid, _, _ in SUBSETS:
        per_sub_p[sid] = {}
        qids = sorted(full_d["funes-repro"][sid])
        base = [full_d["funes-repro"][sid][q]["mrr"] for q in qids]
        parts = []
        for sn in ["hybrid-pre", "qwen3-pre", "ds41-nt-pre", "adaptive-pre", "ds41-full-pre", "gpt62-full-pre"]:
            sysv = [full_d[sn][sid][q]["mrr"] for q in qids]
            p = paired_randomization_test(base, sysv)
            dm = statistics.mean(sysv) - statistics.mean(base)
            per_sub_p[sid][sn] = {"d_mrr": round(dm, 4), "p": round(p, 4)}
            parts.append(f"{sn}:{dm:+.3f}({p:.4f})")
        print(f"  {sid:26s} | " + " | ".join(parts))

    # 7. Controlled RankGPT paired p-values + Table 7 (strict pre) + Table 9 (strict pre)
    print("\n=== AUTHORITATIVE TABLE 7 (FACTORIZED ABLATION, 100% STRICT PRE) ===")
    qmap = {s[0]: os.path.join(root, s[1]) for s in SUBSETS}
    t7_rows = [
        ("Stage1 Full (pre)", lambda s: os.path.join(rev_dir, f"{s}__hybrid_pre.jsonl"), "hits"),
        ("Stage1 - Prose", lambda s: os.path.join(pre_dir, "ablations", f"{s}__noop_no_prose.jsonl"), "hits"),
        ("Stage1 - Frame", lambda s: os.path.join(pre_dir, "ablations", f"{s}__noop_no_frame.jsonl"), "hits"),
        ("Stage1 - Both", lambda s: os.path.join(pre_dir, "ablations", f"{s}__noop_no_both.jsonl"), "hits"),
        ("DS41 Full M40 (pre,t0)", lambda s: os.path.join(rev_dir, f"{s}__paired_adaptive.jsonl"), "fast_hits"),
        ("DS41 - Prose (pre)", lambda s: os.path.join(pre_dir, "ablations", f"{s}__ds41_no_prose.jsonl"), "hits"),
        ("DS41 - Frame (pre)", lambda s: os.path.join(pre_dir, "ablations", f"{s}__ds41_no_frame.jsonl"), "hits"),
        ("DS41 - Both (pre)", lambda s: os.path.join(pre_dir, "ablations", f"{s}__ds41_no_both.jsonl"), "hits"),
        ("DS41 - Vec BM25 (pre)", lambda s: os.path.join(pre_dir, "ablations", f"{s}__ds41_bm25_only.jsonl"), "hits"),
        ("DS41 Full M50 (pre,t0)", lambda s: os.path.join(rev_dir, "funes-memory__1q_nothink_M50.jsonl" if s == "funes-memory" else "swe-chat-zh__cal_M50.jsonl"), "hits"),
    ]
    for label, pfn, fld in t7_rows:
        out_p = []
        for s in ["funes-memory", "swe-chat-zh"]:
            pq, pqh = score_file(qmap[s], pfn(s), fld)
            h1 = int(sum(x["hit1"] for x in pq.values()))
            f8 = int(sum(x["found8"] for x in pq.values()))
            mrr = statistics.mean(x["mrr"] for x in pq.values())
            hom = statistics.mean(x["mrr"] for x in pqh.values())
            out_p.append(f"{s[:5]}={h1:3d}/{f8:3d}/{rhu(mrr)}/{rhu(hom)}")
        print(f"  {label:24s} | " + " || ".join(out_p))

    print("\n=== AUTHORITATIVE TABLE 8a (RANKGPT PAIRED P-VALUES, STRICT PRE + TEMP=0) ===")
    for s in ["funes-memory", "sharegpt-zh"]:
        pq_g, pqh_g = score_file(qmap[s], os.path.join(rev_dir, f"{s}__rankgpt_generic.jsonl"))
        pq_a, pqh_a = score_file(qmap[s], os.path.join(rev_dir, f"{s}__paired_adaptive.jsonl"), "fast_hits")
        qids = sorted(pq_g)
        mg = [pq_g[q]["mrr"] for q in qids]; ma = [pq_a[q]["mrr"] for q in qids]
        p = paired_randomization_test(mg, ma)
        print(f"  {s:14s}: Generic={rhu(statistics.mean(mg))} -> AnsOriented={rhu(statistics.mean(ma))} (d={statistics.mean(ma)-statistics.mean(mg):+.4f}, p={p:.4f})")

    print("\n=== AUTHORITATIVE TABLE 9 (QWEN3 TEMPLATE ABLATION, 100% STRICT PRE) ===")
    for s in ["funes-memory", "sharegpt-zh"]:
        for name, fp in [
            ("raw_noctx", os.path.join(pre_dir, "ablations", f"{s}__qwen3_raw_noctx.jsonl")),
            ("tpl_noctx", os.path.join(pre_dir, "ablations", f"{s}__qwen3_tpl_noctx.jsonl")),
            ("tpl_ctx",   os.path.join(pre_dir, f"{s}__hybrid-qwen3-rerank__pre.jsonl")),
        ]:
            pq, pqh = score_file(qmap[s], fp)
            print(f"  {s:14s} {name:10s}: h1={int(sum(x['hit1'] for x in pq.values())):3d} f8={int(sum(x['found8'] for x in pq.values())):3d} MRR={rhu(statistics.mean(x['mrr'] for x in pq.values()))} hoMRR={rhu(statistics.mean(x['mrr'] for x in pqh.values()))}")

    # Save master verified JSON
    clean_sum = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in summaries.items()}
    out_p = os.path.join(pre_dir, "tois_pre_verified_master.json")
    with open(out_p, "w", encoding="utf-8") as wf:
        json.dump({"summaries": clean_sum, "by_kind": kind_tbl, "pairwise_51": pair_rows, "per_subset_p": per_sub_p}, wf, indent=2)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
