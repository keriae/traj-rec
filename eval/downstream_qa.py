#!/usr/bin/env python3
"""Downstream Grounded Agentic QA Evaluation (120 stratified questions x 4 retrievers = 480 answers).

For each sampled question:
  1. Reconstructs the Top-8 verbatim passage context returned by each retriever from SQLite.
  2. Prompts a fixed grounded Reader LLM (deepseek-v4.1-flash, thinking disabled) to answer
     strictly from the retrieved excerpts (or reply INSUFFICIENT CONTEXT).
  3. Grades every generated answer against the verbatim gold messages using an independent
     cross-family Judge LLM (gemini-4-neon) on a 0/1/2 factual-grounding rubric, avoiding
     self-preference bias against both DeepSeek and OpenAI retrievers.
  4. Runs paired randomization tests (10,000 permutations) on downstream QA score.
"""
import argparse
import concurrent.futures
import json
import os
import random
import sqlite3
import statistics
import time
import urllib.request

from significance import paired_randomization_test


def load_codex_creds():
    base_url = os.environ.get("TRAJ_REC_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("TRAJ_REC_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    tenant = os.environ.get("TRAJ_REC_TENANT", "")
    home = os.path.expanduser("~")
    if not api_key and os.path.exists(os.path.join(home, ".codex", "auth.json")):
        api_key = json.load(open(os.path.join(home, ".codex", "auth.json"))).get("OPENAI_API_KEY", "")
    if not base_url and os.path.exists(os.path.join(home, ".codex", "config.toml")):
        for line in open(os.path.join(home, ".codex", "config.toml")):
            s = line.strip()
            if not base_url and s.startswith("base_url") and "=" in s:
                v = s.split("=", 1)[1].strip().strip("\"'")
                if v.startswith("http"):
                    base_url = v.rstrip("/").removesuffix("/v1")
            if not tenant and "x-source" in s:
                rest = s.split("x-source", 1)[1]
                if "=" in rest:
                    val = rest.split("=", 1)[1].strip().lstrip("\"'")
                    for ch in "\"'}":
                        if ch in val:
                            val = val.split(ch, 1)[0]
                    tenant = val.strip()
    return base_url, api_key, tenant


def chat_call(base_url, api_key, tenant, model, messages, max_tokens=512, thinking_mode="disabled"):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if thinking_mode == "disabled":
        payload["thinking"] = {"type": "disabled"}
    elif thinking_mode == "low":
        payload["reasoning_effort"] = "low"
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    if tenant:
        headers["X-Source"] = tenant
    for attempt in range(6):
        try:
            req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            txt = obj["choices"][0]["message"]["content"]
            if txt and txt.strip():
                return txt.strip()
        except Exception as e:
            if attempt == 5:
                raise RuntimeError(f"chat_call({model}) failed: {e}")
            time.sleep(min(15, 2 ** attempt))
    return ""


def fetch_turn_text(conn: sqlite3.Connection, sid: str, msg_idx: int) -> str:
    row = conn.execute(
        "SELECT role, blocks_json FROM turns WHERE session_id=? AND source_message_index=?",
        (sid, msg_idx),
    ).fetchone()
    if not row:
        return ""
    role, bjson = row
    blocks = json.loads(bjson)
    parts = []
    for b in blocks:
        t = b.get("Text") or b.get("text") or ""
        bt = b.get("BlockType") or b.get("block_type") or "text"
        if t.strip():
            parts.append(f"[{bt}] {t.strip()}")
    return f"[{role} msg#{msg_idx}] " + "\n".join(parts)


def build_context(conn: sqlite3.Connection, hits: list[list[dict]], max_chars: int = 12000) -> str:
    seen = set()
    chunks = []
    total = 0
    for rank_i, hit in enumerate(hits[:8], 1):
        sub_parts = []
        for ref in hit:
            key = (ref["session_id"], ref["message"])
            if key in seen:
                continue
            seen.add(key)
            txt = fetch_turn_text(conn, ref["session_id"], ref["message"])
            if txt:
                if len(txt) > 1600:
                    txt = txt[:1150] + "\n...[truncated]...\n" + txt[-400:]
                sub_parts.append(txt)
        if not sub_parts:
            continue
        block = f"--- Hit #{rank_i} (session {hit[0]['session_id'][:10]}) ---\n" + "\n".join(sub_parts)
        if total + len(block) > max_chars and chunks:
            break
        chunks.append(block)
        total += len(block)
    return "\n\n".join(chunks)


def build_gold_evidence(conn: sqlite3.Connection, gold_refs: list[dict]) -> str:
    parts = []
    for g in gold_refs[:3]:
        # Include gold turn and immediate neighboring turn for context on ultra-short user rulings.
        for delta in (-1, 0, 1):
            t = fetch_turn_text(conn, g["session_id"], g["message"] + delta)
            if t:
                prefix = "GOLD TURN: " if delta == 0 else f"NEIGHBOR ({delta:+d}): "
                if len(t) > 1800:
                    t = t[:1300] + "\n...\n" + t[-450:]
                parts.append(prefix + t)
    return "\n\n".join(parts)


def parse_judge_json(raw: str) -> tuple[int, str]:
    s = raw.strip()
    if "```" in s:
        s = s.split("```", 1)[1]
        if "\n" in s:
            s = s.split("\n", 1)[1]
        if "```" in s:
            s = s.split("```", 1)[0]
    s = s.strip()
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            obj = json.loads(s[i : j + 1])
            sc = int(obj.get("score", 0))
            sc = max(0, min(2, sc))
            return sc, str(obj.get("reason", ""))
        except Exception:
            pass
    for ch in ("2", "1", "0"):
        if ch in s[:40]:
            return int(ch), s[:120]
    return 0, "parse_fallback"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--funes-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reader-model", default="deepseek-v4.1-flash")
    ap.add_argument("--judge-model", default="gemini-4-neon")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    base_url, api_key, tenant = load_codex_creds()
    rng = random.Random(42)

    # Stratified 120-question sample: 60 funes-memory (20 per kind) + 30 swe-chat-zh + 30 thomasmustier-pi
    plan = [
        ("funes-memory", "funes-memory/questions.jsonl", 60, True),
        ("swe-chat-zh", "swe-chat/questions-zh.jsonl", 30, False),
        ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", 30, False),
    ]
    retrievers = [
        ("funes_v1_14", lambda sid: os.path.join(args.funes_dir, sid, "recall.jsonl")),
        ("traj_qwen3_rerank", lambda sid: os.path.join(args.results, f"{sid}__hybrid-qwen3-rerank.jsonl")),
        ("traj_ds41_nothink", lambda sid: os.path.join(args.results, f"{sid}__hybrid-ds41flash-nothink.jsonl")),
        ("traj_gpt62_full", lambda sid: os.path.join(args.results, f"{sid}__hybrid-gpt62sol-full.jsonl")),
    ]

    tasks = []
    for sid, qrel, target_n, balance_kind in plan:
        qs = [json.loads(l) for l in open(os.path.join(args.data, qrel), encoding="utf-8") if l.strip()]
        if balance_kind:
            by_k = {}
            for q in qs:
                by_k.setdefault(q["kind"], []).append(q)
            sampled = []
            for k in sorted(by_k.keys()):
                pool = list(by_k[k])
                rng.shuffle(pool)
                sampled.extend(pool[: target_n // len(by_k)])
        else:
            pool = list(qs)
            rng.shuffle(pool)
            sampled = pool[:target_n]

        conn = sqlite3.connect(os.path.join(args.work, f"{sid}.db"))
        ret_hits = {}
        for rname, path_fn in retrievers:
            hp = path_fn(sid)
            ret_hits[rname] = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(hp, encoding="utf-8") if l.strip()}

        for q in sampled:
            gold_ev = build_gold_evidence(conn, q["gold"])
            for rname, _ in retrievers:
                ctx = build_context(conn, ret_hits[rname][q["id"]])
                tasks.append({
                    "subset": sid,
                    "id": q["id"],
                    "kind": q["kind"],
                    "question": q["question"],
                    "retriever": rname,
                    "context": ctx,
                    "gold_evidence": gold_ev,
                })
        conn.close()

    print(f"Running downstream grounded QA on {len(tasks)} (question, retriever) pairs (reader={args.reader_model}, judge={args.judge_model})...", flush=True)
    t0 = time.time()

    def eval_one(item):
        reader_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a grounded software engineering assistant answering a developer's question "
                    "about a past coding-agent session. Use ONLY the provided retrieved session excerpts. "
                    "Be concise and specific (cite exact decisions, root causes, numbers, flags, or PR verdicts). "
                    "If the retrieved excerpts do not contain the answer, respond strictly with: INSUFFICIENT CONTEXT."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {item['question']}\n\nRetrieved Session Excerpts:\n{item['context']}",
            },
        ]
        answer = chat_call(base_url, api_key, tenant, args.reader_model, reader_msgs, max_tokens=400, thinking_mode="disabled")

        judge_msgs = [
            {
                "role": "system",
                "content": (
                    "You are an impartial evaluator grading whether a candidate answer to a question about a "
                    "past coding-agent session is factually correct according to the verbatim Gold Session Evidence.\n"
                    "Rubric:\n"
                    "  2 = Fully Correct & Grounded: captures the core decision, diagnosis, or verdict in the Gold Evidence accurately.\n"
                    "  1 = Partially Correct: captures part of the answer or is vague/incomplete without contradicting the Gold Evidence.\n"
                    "  0 = Incorrect / Unsupported / INSUFFICIENT CONTEXT: wrong, hallucinated, about the wrong PR/session, or refused.\n"
                    "Respond ONLY with valid JSON: {\"score\": 0|1|2, \"reason\": \"one short sentence\"}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {item['question']}\n\n"
                    f"Verbatim Gold Session Evidence:\n{item['gold_evidence']}\n\n"
                    f"Candidate Answer:\n{answer}"
                ),
            },
        ]
        j_raw = chat_call(base_url, api_key, tenant, args.judge_model, judge_msgs, max_tokens=1024, thinking_mode="low")
        score, reason = parse_judge_json(j_raw)
        return {
            "subset": item["subset"],
            "id": item["id"],
            "kind": item["kind"],
            "retriever": item["retriever"],
            "answer": answer,
            "score": score,
            "reason": reason,
        }

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_one, it) for it in tasks]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            records.append(fut.result())
            if done_i % 40 == 0 or done_i == len(tasks):
                print(f"  [downstream-qa] {done_i}/{len(tasks)} done ({time.time()-t0:.1f}s)", flush=True)

    # Aggregate & run paired randomization tests vs funes_v1_14
    by_ret = {}
    for r in records:
        by_ret.setdefault(r["retriever"], {})[(r["subset"], r["id"])] = r["score"]

    q_keys = sorted(by_ret["funes_v1_14"].keys())
    summary = {}
    print("\n=== DOWNSTREAM GROUNDED QA RESULTS (N=120, JUDGE=" + args.judge_model + ") ===")
    base_scores = [by_ret["funes_v1_14"][k] for k in q_keys]
    for rname, _ in retrievers:
        sc_list = [by_ret[rname][k] for k in q_keys]
        full_ok = sum(1 for x in sc_list if x == 2)
        part_ok = sum(1 for x in sc_list if x == 1)
        mean_norm = statistics.mean(sc_list) / 2.0
        p_val = 1.0 if rname == "funes_v1_14" else paired_randomization_test(base_scores, sc_list, n_perm=10000)
        by_sub = {}
        for sub in ["funes-memory", "swe-chat-zh", "thomasmustier-pi-sessions"]:
            sub_sc = [by_ret[rname][k] for k in q_keys if k[0] == sub]
            by_sub[sub] = {
                "n": len(sub_sc),
                "strict_acc": round(sum(x == 2 for x in sub_sc) / len(sub_sc), 4),
                "mean_score": round(statistics.mean(sub_sc) / 2.0, 4),
            }
        summary[rname] = {
            "n": len(sc_list),
            "score2_count": full_ok,
            "score1_count": part_ok,
            "score0_count": len(sc_list) - full_ok - part_ok,
            "strict_acc": round(full_ok / len(sc_list), 4),
            "lenient_acc": round((full_ok + part_ok) / len(sc_list), 4),
            "mean_norm_score": round(mean_norm, 4),
            "p_vs_funes": round(p_val, 6),
            "by_subset": by_sub,
        }
        print(f"  {rname:20s} | Strict(2/2)={full_ok}/{len(sc_list)} ({full_ok/len(sc_list)*100:.1f}%) | NormScore={mean_norm*100:.1f}% | p_vs_funes={p_val:.5f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as wf:
        json.dump({"reader": args.reader_model, "judge": args.judge_model, "summary": summary, "records": records}, wf, indent=2, ensure_ascii=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
