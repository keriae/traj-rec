"""Score a tool's hits on one of the question files.

usage: score.py QUESTIONS HITS [--ranks]

A question's `gold` lists the messages that answer it, each a `session_id` and a `message`: the message's
position in its session's `messages`, from 0. HITS holds one JSON object a line, the hits a tool returned for
one question, in its order:

    {"id": "q001", "hits": [[{"session_id": "…", "message": 41}, {"session_id": "…", "message": 38}], …], "chars": 9120}

A hit lists the messages it shows: the one it points at and any the tool shows beside it. `chars` is the
length of the tool's reply to the question, in characters. Give it on every line or on none.

A question is found when one of its first 8 hits shows one of its gold messages, and its rank is the position
of the first such hit. hit@1, hit@5 and found@8 count the questions found within the first 1, 5 and 8 hits.
MRR is the mean of 1/rank, with 0 for a question not found. The reply size is the median of `chars`.

The hits must name sessions by the ids the session list beside QUESTIONS gives (`sessions-zh.jsonl` for
`questions-zh.jsonl`), when there is one.
"""
import argparse
import collections
import json
import os
import statistics

K = 8


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_ref(x):
    return (isinstance(x, dict) and isinstance(x.get("session_id"), str) and isinstance(x.get("message"), int)
            and not isinstance(x["message"], bool))


def load_questions(path):
    questions = read_jsonl(path)
    for q in questions:
        if not q.get("gold") or not all(is_ref(g) for g in q["gold"]):
            raise SystemExit(f"{q.get('id')}: `gold` must list messages, each a `session_id` and a `message`")
    return questions


def load_hits(path, questions):
    ids = {q["id"] for q in questions}
    lines = {}
    for line in read_jsonl(path):
        qid = line.get("id")
        if qid not in ids:
            raise SystemExit(f"{path}: {qid!r} is not a question of the file scored")
        if qid in lines:
            raise SystemExit(f"{path}: {qid} has two lines")
        hits = line.get("hits")
        if not isinstance(hits, list) or not all(isinstance(h, list) and all(is_ref(x) for x in h) for h in hits):
            raise SystemExit(f"{path}: {qid}: `hits` must be a list of hits, each a list of messages, each a "
                             "`session_id` and a `message`")
        lines[qid] = line
    missing = [q["id"] for q in questions if q["id"] not in lines]
    if missing:
        raise SystemExit(f"{path}: no line for {missing[0]}" + (f" and {len(missing) - 1} other questions"
                                                                  if len(missing) > 1 else ""))
    with_chars = [line for line in lines.values() if "chars" in line]
    if with_chars and len(with_chars) < len(lines):
        raise SystemExit(f"{path}: `chars` is on {len(with_chars)} lines of {len(lines)}")
    if not all(isinstance(line["chars"], int) and line["chars"] >= 0 for line in with_chars):
        raise SystemExit(f"{path}: `chars` must be a count of characters")
    return lines


def check_sessions(questions_path, lines):
    """Stop when the hits name a session outside the session list beside the question file."""
    head, name = os.path.split(questions_path)
    listed = os.path.join(head, name.replace("questions", "sessions", 1))
    if listed == questions_path or not os.path.exists(listed):
        return
    sessions = {s["session_id"] for s in read_jsonl(listed)}
    outside = {x["session_id"] for line in lines.values() for h in line["hits"] for x in h} - sessions
    if outside:
        raise SystemExit(f"the hits name sessions {listed} does not list, such as {min(outside)!r} "
                         f"({len(outside)} in all)")


def rank(hits, gold):
    gold = {(g["session_id"], g["message"]) for g in gold}
    for i, hit in enumerate(hits[:K]):
        if any((x["session_id"], x["message"]) in gold for x in hit):
            return i
    return None


def row(label, ranks):
    found = [r for r in ranks if r is not None]
    mrr = sum(1 / (r + 1) for r in found) / len(ranks)
    return (f"{label:18}{sum(r < 1 for r in found):6}{sum(r < 5 for r in found):6}{len(found):8}"
            f"{mrr:8.3f}{len(ranks):11}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("questions")
    ap.add_argument("hits")
    ap.add_argument("--ranks", action="store_true", help="print each question's rank")
    a = ap.parse_args()
    questions = load_questions(a.questions)
    lines = load_hits(a.hits, questions)
    check_sessions(a.questions, lines)
    ranks = {q["id"]: rank(lines[q["id"]]["hits"], q["gold"]) for q in questions}
    kinds = collections.defaultdict(list)
    for q in questions:
        kinds[q.get("kind") or "-"].append(ranks[q["id"]])
    empty = sum(1 for line in lines.values() if not line["hits"])
    print(f"{a.questions}: {len(questions)} questions, scored on their first {K} hits. "
          f"{empty} got no hits.")
    print()
    print(f"{'':18} hit@1 hit@5 found@{K}     MRR  questions")
    print(row("all", list(ranks.values())))
    for kind in sorted(kinds):
        print(row("  " + kind, kinds[kind]))
    chars = [line["chars"] for line in lines.values() if "chars" in line]
    print()
    print(f"reply size: median {statistics.median(chars):,.0f} chars" if chars else "reply size: not given")
    if a.ranks:
        print()
        print("rank of each question (- when not found):")
        for q in questions:
            r = ranks[q["id"]]
            print(f"  {q['id']}  {'-' if r is None else r + 1}")


if __name__ == "__main__":
    main()
