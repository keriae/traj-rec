#!/usr/bin/env python3
"""External Validity Zero-Tune Transfer Benchmark on LongMemEval-S (Wu et al., ICLR 2025).

Exports a stratified 120-question sample (20 per question type across all 6 LongMemEval types,
seed=42) and ALL unique haystack sessions (5,424 sessions, 56,133 turns) into traj-rec's native
.funes.jsonl schema + recall-eval questions.jsonl format, then evaluates traj-rec ZERO-TUNE
(identical default parameters, identical prompts, identical tau_c=0.82) across:
  - BM25 (pre & incremental-backfill)
  - Hybrid (pre)
  - Qwen3-Reranker-4B (no-ctx & +ctx, testing Observation 1 transfer!)
  - DeepSeek-v4.1-Flash zero-thinking listwise (graded prompt)
  - Graded Adaptive Escalation (tau_c=0.82 -> GPT-6.2-Sol)
Reports both Session-level Recall@1/5/8 & MRR (standard LongMemEval retrieval metrics)
and Turn-level MRR, hoMRR, hit@1, found@8, ho-nDCG@8, and mgRec@8.
"""
import argparse
import collections
import datetime
import json
import math
import os
import random
import re
import statistics


def parse_lme_date(s: str) -> str:
    # Format e.g. "2023/05/20 (Sat) 02:21"
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})\s*(?:\([^)]*\))?\s*(\d{2}):(\d{2})", str(s or "").strip())
    if m:
        y, mo, d, hh, mm = m.groups()
        return f"{y}-{mo}-{d}T{hh}:{mm}:00Z"
    return "2023-01-01T00:00:00Z"


def export_dataset(lme_json: str, out_dir: str, per_type: int = 20, seed: int = 42):
    os.makedirs(out_dir, exist_ok=True)
    turns_dir = os.path.join(out_dir, "turns")
    os.makedirs(turns_dir, exist_ok=True)

    lm = json.load(open(lme_json, encoding="utf-8"))
    valid = [
        x for x in lm
        if not x["question_id"].endswith("_abs")
        and any(t.get("has_answer") for s in x["haystack_sessions"] for t in s)
    ]
    by_type = collections.defaultdict(list)
    for x in valid:
        by_type[x["question_type"]].append(x)

    rng = random.Random(seed)
    sampled = []
    for k in sorted(by_type):
        pool = list(by_type[k])
        rng.shuffle(pool)
        sampled.extend(pool[:per_type])

    sessions = {}
    sess_dates = {}
    questions_out = []
    for x in sampled:
        gold = []
        ans_sids = list(x.get("answer_session_ids", []))
        for sid, sdate, sess in zip(x["haystack_session_ids"], x["haystack_dates"], x["haystack_sessions"]):
            if sid not in sessions:
                sessions[sid] = sess
                sess_dates[sid] = parse_lme_date(sdate)
            for ti, turn in enumerate(sess):
                if turn.get("has_answer"):
                    gold.append({"session_id": sid, "message": ti})
        questions_out.append({
            "id": x["question_id"],
            "kind": x["question_type"],
            "question": x["question"],
            "answer": str(x.get("answer", "")),
            "answer_session_ids": ans_sids,
            "gold": gold,
        })

    q_path = os.path.join(out_dir, "questions.jsonl")
    with open(q_path, "w", encoding="utf-8") as wf:
        for q in questions_out:
            wf.write(json.dumps(q, ensure_ascii=False) + "\n")

    # Write sharded .funes.jsonl files (500 sessions per file for clean fast ingestion)
    sess_items = sorted(sessions.items())
    shard_size = 500
    total_turns = 0
    for si in range(0, len(sess_items), shard_size):
        shard = sess_items[si : si + shard_size]
        spath = os.path.join(turns_dir, f"lme_shard_{si // shard_size:02d}.funes.jsonl")
        with open(spath, "w", encoding="utf-8") as wf:
            for sid, sess in shard:
                base_ts = sess_dates[sid]
                dt0 = datetime.datetime.fromisoformat(base_ts.replace("Z", "+00:00"))
                for ti, turn in enumerate(sess):
                    ts = (dt0 + datetime.timedelta(seconds=ti * 10)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    role = turn.get("role", "user")
                    txt = str(turn.get("content", "") or "")
                    rec = {
                        "session_id": sid,
                        "turn_uuid": f"{sid}#m{ti}",
                        "parent_uuid": f"{sid}#m{ti-1}" if ti > 0 else "",
                        "seq": ti,
                        "source_message_index": ti,
                        "ts": ts,
                        "role": role,
                        "harness": "longmemeval",
                        "repo": "longmemeval-s",
                        "workdir": "/longmemeval",
                        "blocks": [{"block_type": "text", "text": txt}],
                    }
                    wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    total_turns += 1

    print(f"Exported LongMemEval-S ({len(questions_out)} qs, {len(sessions)} unique sessions, {total_turns} turns) -> {out_dir}")


def score_run(q_path: str, h_path: str):
    qs = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]
    hs = {json.loads(l)["id"]: json.loads(l) for l in open(h_path, encoding="utf-8") if l.strip()}
    mrrs, hos, h1s, f8s, hondcgs, mgrecs = [], [], [], [], [], []
    sess_r1, sess_r5, sess_r8, sess_mrr = [], [], [], []
    by_type = collections.defaultdict(list)
    for q in qs:
        gold = {(g["session_id"], g["message"]) for g in q["gold"]}
        ans_sids = set(q.get("answer_session_ids") or {g["session_id"] for g in q["gold"]})
        hits = (hs[q["id"]].get("hits") or [])[:8]

        # Turn-level metrics
        rf = rp = None
        seen_f, seen_p = set(), set()
        dcg_p = 0.0
        for i, h in enumerate(hits):
            refs = {(x["session_id"], x["message"]) for x in h}
            matched = refs & gold
            if matched and rf is None:
                rf = i
            seen_f |= matched
            if h:
                pk = (h[0]["session_id"], h[0]["message"])
                if pk in gold:
                    if rp is None:
                        rp = i
                    if pk not in seen_p:
                        dcg_p += 1.0 / math.log2(i + 2)
                        seen_p.add(pk)
        idcg = sum(1.0 / math.log2(k + 2) for k in range(min(len(gold), 8)))
        mrr = 1.0 / (rf + 1) if rf is not None else 0.0
        ho = 1.0 / (rp + 1) if rp is not None else 0.0
        mrrs.append(mrr)
        hos.append(ho)
        h1s.append(1.0 if rf == 0 else 0.0)
        f8s.append(1.0 if rf is not None else 0.0)
        hondcgs.append(dcg_p / idcg if idcg > 0 else 0.0)
        mgrecs.append(len(seen_f) / len(gold) if gold else 0.0)
        by_type[q["kind"]].append(mrr)

        # Session-level metrics (standard LongMemEval recall: unique sessions in rank order)
        ranked_sids = []
        seen_s = set()
        for h in hits:
            if h and h[0]["session_id"] not in seen_s:
                seen_s.add(h[0]["session_id"])
                ranked_sids.append(h[0]["session_id"])
        sr = None
        for i, sid in enumerate(ranked_sids):
            if sid in ans_sids:
                sr = i
                break
        sess_r1.append(1.0 if (sr is not None and sr < 1) else 0.0)
        sess_r5.append(1.0 if (sr is not None and sr < 5) else 0.0)
        sess_r8.append(1.0 if (sr is not None and sr < 8) else 0.0)
        sess_mrr.append(1.0 / (sr + 1) if sr is not None else 0.0)

    return {
        "n": len(qs),
        "turn_h1": round(100.0 * statistics.mean(h1s), 1),
        "turn_f8": round(100.0 * statistics.mean(f8s), 1),
        "turn_mrr": round(statistics.mean(mrrs), 4),
        "turn_homrr": round(statistics.mean(hos), 4),
        "turn_ho_ndcg8": round(statistics.mean(hondcgs), 4),
        "turn_mgrec8": round(100.0 * statistics.mean(mgrecs), 1),
        "sess_r1": round(100.0 * statistics.mean(sess_r1), 1),
        "sess_r5": round(100.0 * statistics.mean(sess_r5), 1),
        "sess_r8": round(100.0 * statistics.mean(sess_r8), 1),
        "sess_mrr": round(statistics.mean(sess_mrr), 4),
        "by_type_turn_mrr": {k: round(statistics.mean(v), 4) for k, v in sorted(by_type.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export")
    p_exp.add_argument("--lme-json", default="/tmp/traj-rec-r3/longmemeval/longmemeval_s_cleaned.json")
    p_exp.add_argument("--out-dir", default="/tmp/traj-rec-r3/longmemeval_s120")
    p_exp.add_argument("--per-type", type=int, default=20)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--questions", required=True)
    p_sc.add_argument("--hits", required=True)
    args = ap.parse_args()

    if args.cmd == "export":
        export_dataset(args.lme_json, args.out_dir, per_type=args.per_type)
    else:
        print(json.dumps(score_run(args.questions, args.hits), indent=2))


if __name__ == "__main__":
    main()
