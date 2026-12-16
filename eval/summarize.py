#!/usr/bin/env python3
"""Summarize all traj-rec eval/results/*.jsonl files into Markdown & JSON benchmark tables."""
import json
import os
import statistics
import sys


SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl", dict(h1=117, h5=179, f8=196, mrr=0.593, p50=19.4)),
    ("sharegpt-en", "sharegpt/questions-en.jsonl", dict(h1=49, h5=99, f8=99, mrr=0.699, p50=12.5)),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl", dict(h1=23, h5=94, f8=98, mrr=0.535, p50=7.8)),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl", dict(h1=50, h5=84, f8=88, mrr=0.642, p50=10.9)),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl", dict(h1=18, h5=32, f8=33, mrr=0.660, p50=16.0)),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", dict(h1=38, h5=79, f8=87, mrr=0.543, p50=15.7)),
]


def score_hits(q_path: str, h_path: str):
    qs = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(h_path, encoding="utf-8") if l.strip()}

    def calc(hit_only: bool):
        ranks = []
        for q in qs:
            gold = {(g["session_id"], g["message"]) for g in q["gold"]}
            r = None
            for i, hit in enumerate(hs[q["id"]]["hits"][:8]):
                chk = hit[:1] if hit_only else hit
                if any((x["session_id"], x["message"]) in gold for x in chk):
                    r = i
                    break
            ranks.append(r)
        found = [r for r in ranks if r is not None]
        n = len(ranks)
        return {
            "hit1": sum(r < 1 for r in found),
            "hit5": sum(r < 5 for r in found),
            "found8": len(found),
            "mrr": round(sum(1.0 / (r + 1) for r in found) / n, 4),
            "n": n,
        }

    p50 = round(statistics.median(l["chars"] for l in hs.values()) / 1000.0, 2)
    meta = {}
    if os.path.exists(h_path + ".meta.json"):
        meta = json.load(open(h_path + ".meta.json", encoding="utf-8"))
    return {
        "full": calc(False),
        "hit_only": calc(True),
        "p50_k": p50,
        "avg_retrieve_ms": round(meta.get("avg_retrieve_ms", 0.0), 1),
        "avg_rerank_ms": round(meta.get("avg_rerank_ms", 0.0), 1),
        "elapsed_sec": round(meta.get("elapsed_sec", 0.0), 1),
    }


def main():
    if len(sys.argv) < 3:
        raise SystemExit(f"usage: {sys.argv[0]} <recall_eval_root> <results_dir> [configs...]")
    root, res_dir = sys.argv[1], sys.argv[2]
    configs = sys.argv[3:] or sorted({
        fname.split("__", 1)[1].removesuffix(".jsonl")
        for fname in os.listdir(res_dir)
        if "__" in fname and fname.endswith(".jsonl")
    })

    summary = {}
    for cfg in configs:
        summary[cfg] = {}
        h1_pcts, f8_pcts, mrrs, p50s, rrms = [], [], [], [], []
        print(f"\n### Config: `{cfg}`")
        print("| Subset | N | hit@1 | hit@5 | found@8 | MRR | hit_only f@8 / MRR | p50 | rerank ms |")
        print("|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for sid, qrel, _ in SUBSETS:
            hp = os.path.join(res_dir, f"{sid}__{cfg}.jsonl")
            if not os.path.exists(hp):
                continue
            sc = score_hits(os.path.join(root, qrel), hp)
            summary[cfg][sid] = sc
            f, o = sc["full"], sc["hit_only"]
            n = f["n"]
            h1_pcts.append(f["hit1"] / n * 100)
            f8_pcts.append(f["found8"] / n * 100)
            mrrs.append(f["mrr"])
            p50s.append(sc["p50_k"])
            rrms.append(sc["avg_rerank_ms"])
            print(f"| `{sid}` | {n} | {f['hit1']} | {f['hit5']} | {f['found8']} | {f['mrr']:.3f} | {o['found8']} / {o['mrr']:.3f} | {sc['p50_k']:.1f}k | {sc['avg_rerank_ms']:.0f} |")
        if mrrs:
            macro = {
                "hit1_pct": round(statistics.mean(h1_pcts), 1),
                "found8_pct": round(statistics.mean(f8_pcts), 1),
                "mrr": round(statistics.mean(mrrs), 3),
                "p50_k": round(statistics.mean(p50s), 1),
                "avg_rerank_ms": round(statistics.mean(rrms), 0),
            }
            summary[cfg]["_macro"] = macro
            print(f"| **6-Set Macro Avg** | 676 | **{macro['hit1_pct']:.1f}%** | — | **{macro['found8_pct']:.1f}%** | **{macro['mrr']:.3f}** | — | **{macro['p50_k']:.1f}k** | **{macro['avg_rerank_ms']:.0f}** |")

    out_json = os.path.join(res_dir, "summary.json")
    with open(out_json, "w", encoding="utf-8") as wf:
        json.dump(summary, wf, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
