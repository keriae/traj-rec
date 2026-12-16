#!/usr/bin/env python3
"""Inspect 100% of remaining misses of a traj-rec configuration across all 6 recall-eval
subsets, pulling verbatim gold messages and session metadata from SQLite for error taxonomy."""
import json
import os
import sqlite3
import sys

SUBSETS = [
    ("funes-memory", "funes-memory/questions.jsonl"),
    ("sharegpt-en", "sharegpt/questions-en.jsonl"),
    ("sharegpt-zh", "sharegpt/questions-zh.jsonl"),
    ("swe-chat-zh", "swe-chat/questions-zh.jsonl"),
    ("swe-chat-pt", "swe-chat/questions-pt.jsonl"),
    ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl"),
]


def main():
    if len(sys.argv) < 5:
        raise SystemExit(f"usage: {sys.argv[0]} <recall_eval_root> <work_db_dir> <results_dir> <config_name>")
    root, db_dir, res_dir, cfg = sys.argv[1:5]
    misses = []
    for sid, qrel in SUBSETS:
        qs = [json.loads(l) for l in open(os.path.join(root, qrel), encoding="utf-8") if l.strip()]
        hs = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(res_dir, f"{sid}__{cfg}.jsonl"), encoding="utf-8") if l.strip()}
        conn = sqlite3.connect(os.path.join(db_dir, f"{sid}.db"))
        for q in qs:
            gold = {(g["session_id"], g["message"]) for g in q["gold"]}
            found = False
            for hit in hs[q["id"]]["hits"][:8]:
                if any((x["session_id"], x["message"]) in gold for x in hit):
                    found = True
                    break
            if not found:
                g0 = q["gold"][0]
                row = conn.execute(
                    "SELECT role, repo, workdir, harness, blocks_json FROM turns WHERE session_id=? AND source_message_index=?",
                    (g0["session_id"], g0["message"]),
                ).fetchone()
                gold_text = ""
                meta = {}
                if row:
                    meta = {"role": row[0], "repo": row[1], "workdir": row[2], "harness": row[3]}
                    blocks = json.loads(row[4])
                    gold_text = " ".join((b.get("Text") or b.get("text") or "") for b in blocks)[:400]
                top_sids = list({h[0]["session_id"] for h in hs[q["id"]]["hits"][:8] if h})
                same_sess_in_top8 = g0["session_id"] in top_sids
                misses.append({
                    "subset": sid,
                    "id": q["id"],
                    "kind": q.get("kind"),
                    "question": q["question"],
                    "gold": g0,
                    "meta": meta,
                    "same_session_in_top8": same_sess_in_top8,
                    "gold_preview": gold_text,
                })
        conn.close()

    print(f"Total misses for {cfg} across 676 questions: {len(misses)}")
    same_sess = sum(1 for m in misses if m["same_session_in_top8"])
    print(f"  Same session hit in top-8 (wrong turn): {same_sess}")
    print(f"  Different session (session-level miss): {len(misses) - same_sess}\n")
    for i, m in enumerate(misses, 1):
        print(f"[{i:02d}] {m['subset']}/{m['id']} ({m['kind']}) | same_sess={m['same_session_in_top8']} | role={m['meta'].get('role')} workdir={m['meta'].get('workdir')}")
        print(f"     Q: {m['question']}")
        print(f"     G: {m['gold_preview'].replace(chr(10), ' ')[:220]}")
    out_p = os.path.join(res_dir, f"misses__{cfg}.json")
    with open(out_p, "w", encoding="utf-8") as wf:
        json.dump(misses, wf, indent=2, ensure_ascii=False)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
