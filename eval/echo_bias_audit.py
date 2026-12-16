#!/usr/bin/env python3
"""Corpus-wide empirical audit of Query-Question Echo Bias and Proposition 1
(Cross-Hit Frame Stripping Paradox) across all 676 recall-eval questions on funes v1.14.0.

Measures:
  - How often a non-gold user turn from the SAME session precedes the gold answering turn
    in funes v1.14.0's Top-8 hits (Echo Inversion Rate), stratified by question kind.
  - Exact count & average MRR loss of Proposition 1 Frame Stripping events (where a non-gold
    hit at rank r_p precedes a gold hit at rank r_a > r_p from the same session).
"""
import collections
import json
import os
import sqlite3
import sys

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl", "funes-memory/recall.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl", "sharegpt-en/recall.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl", "sharegpt-zh/recall.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl", "swe-chat-zh/recall.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl", "swe-chat-pt/recall.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", "thomasmustier-pi-sessions/recall.jsonl"),
]


def main():
    if len(sys.argv) < 5:
        raise SystemExit(f"usage: {sys.argv[0]} <recall_eval_root> <work_db_dir> <funes_dir> <out_json>")
    root, db_dir, funes_dir, out_json = sys.argv[1:5]

    summary = {"by_subset": {}, "by_group": collections.defaultdict(lambda: {"n": 0, "found_hit_only": 0, "echo_before_gold": 0, "user_echo_before_gold": 0, "prop1_rr_loss_sum": 0.0})}
    total_n = total_echo = total_user_echo = 0
    total_rr_loss = 0.0

    for sid, qrel, frel in SUBSETS:
        qs = [json.loads(l) for l in open(os.path.join(root, qrel), encoding="utf-8") if l.strip()]
        hs = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(funes_dir, frel), encoding="utf-8") if l.strip()}
        conn = sqlite3.connect(os.path.join(db_dir, f"{sid}.db"))
        role_map = {}
        for row in conn.execute("SELECT session_id, source_message_index, role FROM turns"):
            role_map[(row[0], row[1])] = row[2]
        conn.close()

        sub_echo = sub_user_echo = sub_found = 0
        sub_rr_loss = 0.0
        for q in qs:
            kind = q.get("kind", "unknown")
            grp = "sharegpt (chat)" if sid.startswith("sharegpt") else ("agent: decision" if kind == "decision" else "agent: inv/verdict")
            gold = {(g["session_id"], g["message"]) for g in q["gold"]}
            gold_sids = {g["session_id"] for g in q["gold"]}

            hits = hs[q["id"]]["hits"][:8]
            # First primary hit that is gold
            r_gold = None
            for i, h in enumerate(hits):
                if h and (h[0]["session_id"], h[0]["message"]) in gold:
                    r_gold = i
                    break
            # First non-gold primary hit from the SAME gold session before r_gold
            r_same_sess = None
            r_user_echo = None
            if r_gold is not None and r_gold > 0:
                for i in range(r_gold):
                    h0 = hits[i][0]
                    if h0["session_id"] in gold_sids and (h0["session_id"], h0["message"]) not in gold:
                        if r_same_sess is None:
                            r_same_sess = i
                        if role_map.get((h0["session_id"], h0["message"])) == "user" and r_user_echo is None:
                            r_user_echo = i

            gstat = summary["by_group"][grp]
            gstat["n"] += 1
            total_n += 1
            if r_gold is not None:
                sub_found += 1
                gstat["found_hit_only"] += 1
            if r_same_sess is not None:
                sub_echo += 1
                total_echo += 1
                gstat["echo_before_gold"] += 1
                loss = (1.0 / (r_same_sess + 1)) - (1.0 / (r_gold + 1))
                sub_rr_loss += loss
                total_rr_loss += loss
                gstat["prop1_rr_loss_sum"] += loss
            if r_user_echo is not None:
                sub_user_echo += 1
                total_user_echo += 1
                gstat["user_echo_before_gold"] += 1

        summary["by_subset"][sid] = {
            "n": len(qs),
            "found_hit_only": sub_found,
            "same_sess_non_gold_before_gold": sub_echo,
            "user_echo_before_gold": sub_user_echo,
            "avg_rr_loss": round(sub_rr_loss / len(qs), 4),
        }
        print(f"  {sid:26s} | N={len(qs):3d} | same-sess echo before gold={sub_echo:2d} (user={sub_user_echo:2d}) | avg RR loss={sub_rr_loss/len(qs):.4f}")

    print("\n=== STRATIFIED BY QUESTION GROUP ===")
    for grp, st in summary["by_group"].items():
        st["avg_rr_loss"] = round(st["prop1_rr_loss_sum"] / st["n"], 4)
        st["echo_rate"] = round(st["echo_before_gold"] / st["n"], 4)
        st["user_echo_rate"] = round(st["user_echo_before_gold"] / st["n"], 4)
        print(f"  {grp:22s} | N={st['n']:3d} | echo={st['echo_before_gold']:3d} ({st['echo_rate']*100:.1f}%) | user_echo={st['user_echo_before_gold']:3d} ({st['user_echo_rate']*100:.1f}%) | avg RR loss={st['avg_rr_loss']:.4f}")
    print(f"  {'TOTAL':22s} | N={total_n:3d} | echo={total_echo:3d} ({total_echo/total_n*100:.1f}%) | user_echo={total_user_echo:3d} ({total_user_echo/total_n*100:.1f}%) | avg RR loss={total_rr_loss/total_n:.4f}")

    summary["total"] = {
        "n": total_n,
        "echo_before_gold": total_echo,
        "user_echo_before_gold": total_user_echo,
        "avg_rr_loss": round(total_rr_loss / total_n, 4),
    }
    summary["by_group"] = dict(summary["by_group"])
    with open(out_json, "w", encoding="utf-8") as wf:
        json.dump(summary, wf, indent=2)
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
