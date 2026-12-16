#!/usr/bin/env python3
"""Paired randomization tests (Smucker et al., CIKM 2007; 10,000 permutations),
95% bootstrap confidence intervals, Holm-Bonferroni multiple-testing correction,
and per-question-kind breakdowns across all 6 recall-eval subsets (676 questions).

Usage:
  python3 eval/significance.py <recall_eval_root> <results_dir> [--funes-dir <funes_hits_dir>]
"""
import argparse
import collections
import json
import os
import random
import statistics

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl", "funes-memory/recall.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl", "sharegpt-en/recall.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl", "sharegpt-zh/recall.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl", "swe-chat-zh/recall.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl", "swe-chat-pt/recall.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", "thomasmustier-pi-sessions/recall.jsonl"),
]


def load_per_question(q_path: str, h_path: str, hit_only: bool = False):
    qs = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(h_path, encoding="utf-8") if l.strip()}
    out = {}
    for q in qs:
        gold = {(g["session_id"], g["message"]) for g in q["gold"]}
        rank = None
        for i, hit in enumerate(hs[q["id"]]["hits"][:8]):
            chk = hit[:1] if hit_only else hit
            if any((x["session_id"], x["message"]) in gold for x in chk):
                rank = i
                break
        rr = 0.0 if rank is None else 1.0 / (rank + 1)
        out[q["id"]] = {
            "kind": q.get("kind", "unknown"),
            "hit1": 1.0 if rank == 0 else 0.0,
            "hit5": 1.0 if (rank is not None and rank < 5) else 0.0,
            "found8": 1.0 if rank is not None else 0.0,
            "mrr": rr,
            "chars": hs[q["id"]].get("chars", 0),
        }
    return out


def paired_randomization_test(xs: list[float], ys: list[float], n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided paired Fisher randomization test (Smucker et al., CIKM 2007)."""
    assert len(xs) == len(ys)
    diffs = [y - x for x, y in zip(xs, ys)]
    obs = abs(sum(diffs)) / len(diffs)
    if obs == 0.0:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    nonzero = [d for d in diffs if d != 0.0]
    n = len(diffs)
    for _ in range(n_perm):
        s = 0.0
        for d in nonzero:
            s += d if rng.getrandbits(1) else -d
        if abs(s) / n >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def bootstrap_ci(vals: list[float], n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("results_dir")
    ap.add_argument("--funes-dir", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    configs = [
        "bm25-noop",
        "hybrid-noop",
        "hybrid-qwen3-rerank",
        "hybrid-ds41flash-nothink",
        "hybrid-ds41flash-full",
        "hybrid-gpt62sol-full",
    ]
    if os.path.exists(os.path.join(args.results_dir, "funes-memory__hybrid-adaptive.jsonl")):
        configs.append("hybrid-adaptive")

    # Load all per-question scores
    data = collections.defaultdict(dict)  # data[sys][subset] = {qid: dict}
    for sid, qrel, funes_file in SUBSETS:
        qpath = os.path.join(args.data_root, qrel)
        if args.funes_dir:
            fp = os.path.join(args.funes_dir, funes_file)
            if os.path.exists(fp):
                data["funes-repro"][sid] = load_per_question(qpath, fp)
        for cfg in configs:
            hp = os.path.join(args.results_dir, f"{sid}__{cfg}.jsonl")
            if os.path.exists(hp):
                data[cfg][sid] = load_per_question(qpath, hp)

    # Pooled (676 Qs) metrics + 95% bootstrap CI
    systems = (["funes-repro"] if "funes-repro" in data else []) + configs
    pooled = {}
    print("=== POOLED 676-QUESTION METRICS WITH 95% BOOTSTRAP CI ===")
    for sys_name in systems:
        mrrs, h1s, f8s = [], [], []
        for sid, _, _ in SUBSETS:
            if sid not in data[sys_name]:
                continue
            for qid in sorted(data[sys_name][sid].keys()):
                row = data[sys_name][sid][qid]
                mrrs.append(row["mrr"])
                h1s.append(row["hit1"])
                f8s.append(row["found8"])
        if not mrrs:
            continue
        m_mean = statistics.mean(mrrs)
        m_ci = bootstrap_ci(mrrs)
        h_mean = statistics.mean(h1s)
        f_mean = statistics.mean(f8s)
        pooled[sys_name] = {
            "n": len(mrrs),
            "mrr": round(m_mean, 4),
            "mrr_ci95": m_ci,
            "hit1": round(h_mean, 4),
            "found8": round(f_mean, 4),
            "_mrrs": mrrs,
            "_h1s": h1s,
            "_f8s": f8s,
        }
        print(f"  {sys_name:26s} | N={len(mrrs)} | MRR={m_mean:.4f} [{m_ci[0]:.4f}, {m_ci[1]:.4f}] | hit@1={h_mean*100:.1f}% | found@8={f_mean*100:.1f}%")

    # Pairwise paired randomization tests with Holm-Bonferroni correction
    pairs = []
    if "funes-repro" in pooled:
        for cfg in configs:
            if cfg in pooled and pooled[cfg]["n"] == pooled["funes-repro"]["n"]:
                pairs.append(("funes-repro", cfg))
    # Consecutive tier jumps
    tier_chain = [
        ("bm25-noop", "hybrid-noop"),
        ("hybrid-noop", "hybrid-qwen3-rerank"),
        ("hybrid-qwen3-rerank", "hybrid-ds41flash-nothink"),
        ("hybrid-ds41flash-nothink", "hybrid-ds41flash-full"),
        ("hybrid-ds41flash-full", "hybrid-gpt62sol-full"),
    ]
    if "hybrid-adaptive" in pooled:
        tier_chain.append(("hybrid-ds41flash-nothink", "hybrid-adaptive"))
        tier_chain.append(("hybrid-adaptive", "hybrid-gpt62sol-full"))
    for a, b in tier_chain:
        if a in pooled and b in pooled and pooled[a]["n"] == pooled[b]["n"]:
            pairs.append((a, b))

    raw_p_mrr, raw_p_h1, raw_p_f8 = [], [], []
    pair_rows = []
    for a, b in pairs:
        pm = paired_randomization_test(pooled[a]["_mrrs"], pooled[b]["_mrrs"])
        ph = paired_randomization_test(pooled[a]["_h1s"], pooled[b]["_h1s"])
        pf = paired_randomization_test(pooled[a]["_f8s"], pooled[b]["_f8s"])
        raw_p_mrr.append(pm)
        raw_p_h1.append(ph)
        raw_p_f8.append(pf)
        pair_rows.append({
            "baseline": a,
            "system": b,
            "delta_mrr": round(pooled[b]["mrr"] - pooled[a]["mrr"], 4),
            "p_mrr": pm,
            "delta_hit1": round(pooled[b]["hit1"] - pooled[a]["hit1"], 4),
            "p_hit1": ph,
            "delta_found8": round(pooled[b]["found8"] - pooled[a]["found8"], 4),
            "p_found8": pf,
        })

    adj_mrr = holm_bonferroni(raw_p_mrr)
    adj_h1 = holm_bonferroni(raw_p_h1)
    adj_f8 = holm_bonferroni(raw_p_f8)
    print("\n=== PAIRED RANDOMIZATION TESTS (10,000 PERMS, HOLM-BONFERRONI ADJUSTED) ===")
    for i, r in enumerate(pair_rows):
        r["p_mrr_holm"] = round(adj_mrr[i], 6)
        r["p_hit1_holm"] = round(adj_h1[i], 6)
        r["p_found8_holm"] = round(adj_f8[i], 6)
        print(f"  {r['baseline']:24s} -> {r['system']:24s} | dMRR={r['delta_mrr']:+.4f} (p_adj={r['p_mrr_holm']:.5f}) | dH1={r['delta_hit1']*100:+.1f}pp (p_adj={r['p_hit1_holm']:.5f}) | dF8={r['delta_found8']*100:+.1f}pp (p_adj={r['p_found8_holm']:.5f})")

    # Per-kind breakdown across agent-trace subsets (476 Qs) and chat subsets (200 Qs)
    kind_summary = {}
    print("\n=== PER-QUESTION-KIND MRR BREAKDOWN ===")
    for sys_name in systems:
        by_kind = collections.defaultdict(list)
        for sid, _, _ in SUBSETS:
            if sid not in data[sys_name]:
                continue
            for row in data[sys_name][sid].values():
                by_kind[row["kind"]].append(row)
        kind_summary[sys_name] = {}
        parts = []
        for k in ["decision", "investigation", "verdict", "opening", "follow-up", "correction"]:
            if k in by_kind:
                m = statistics.mean(x["mrr"] for x in by_kind[k])
                h1 = statistics.mean(x["hit1"] for x in by_kind[k])
                f8 = statistics.mean(x["found8"] for x in by_kind[k])
                kind_summary[sys_name][k] = {"n": len(by_kind[k]), "mrr": round(m, 4), "hit1": round(h1, 4), "found8": round(f8, 4)}
                parts.append(f"{k}({len(by_kind[k])})={m:.3f}")
        print(f"  {sys_name:26s} | " + " | ".join(parts))

    out_path = args.out or os.path.join(args.results_dir, "significance.json")
    clean_pooled = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in pooled.items()}
    with open(out_path, "w", encoding="utf-8") as wf:
        json.dump({"pooled": clean_pooled, "pairwise": pair_rows, "by_kind": kind_summary}, wf, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
