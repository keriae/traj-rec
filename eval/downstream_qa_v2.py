#!/usr/bin/env python3
"""Downstream Grounded Agentic QA v2:
  - 120 stratified questions (60 funes-memory + 30 swe-chat-zh + 30 thomasmustier-pi)
  - 5 retrievers (funes v1.14.0, Qwen3-4B, DeepSeek-v4.1 no-think, Adaptive, GPT-6.2-Sol full)
  - Identical 10,000-char normalized context formatter across ALL retrievers (eliminating length/format confound)
  - TWO distinct cross-family Reader LLMs: DeepSeek-v4.1-Flash (temp=0) AND GPT-6.1-Sol (low)
  - Independent third-family Judge LLM: gemini-4-neon (low) with STRICT JSON validation & retries (ZERO parse_fallback!)
  - Inter-Judge Agreement Audit: 60-answer stratified sample independently re-graded by GPT-6.2-Sol (Cohen's kappa)
  - Retrieval-Rank-Conditioned QA accuracy (hit@1 vs rank 2-8 vs miss@8) + Holm-Bonferroni significance tests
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

from significance import holm_bonferroni, paired_randomization_test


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


def chat_call(base_url, api_key, tenant, model, messages, max_tokens=512, thinking_mode="disabled", json_mode=False):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if thinking_mode == "disabled":
        payload["thinking"] = {"type": "disabled"}
        payload["temperature"] = 0
    elif thinking_mode == "low":
        payload["reasoning_effort"] = "low"
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    if tenant:
        headers["X-Source"] = tenant
    for attempt in range(10):
        try:
            req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            txt = obj["choices"][0]["message"]["content"]
            if txt and txt.strip():
                return txt.strip()
        except Exception as e:
            if json_mode and attempt == 0 and "400" in str(e):
                payload.pop("response_format", None)
                data = json.dumps(payload).encode("utf-8")
                continue
            if attempt == 9:
                raise RuntimeError(f"chat_call({model}) failed: {e}")
            if "429" in str(e):
                time.sleep(min(35, 10 + 5 * attempt))
            else:
                time.sleep(min(15, 2 ** attempt))
    raise RuntimeError(f"chat_call({model}) returned empty content")


def parse_strict_judge_json(raw: str):
    """Strict parser: returns (score, reason) ONLY if valid JSON with integer score in {0,1,2}."""
    s = raw.strip()
    if "```" in s:
        s = s.split("```", 1)[1]
        if "\n" in s:
            s = s.split("\n", 1)[1]
        if "```" in s:
            s = s.split("```", 1)[0]
    s = s.strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i : j + 1])
    except Exception:
        return None
    if "score" not in obj:
        return None
    try:
        sc = int(obj["score"])
    except Exception:
        return None
    if sc not in (0, 1, 2):
        return None
    return sc, str(obj.get("reason", "")).strip()


def judge_with_strict_retry(base_url, api_key, tenant, judge_model, judge_msgs):
    last_raw = ""
    for attempt in range(8):
        use_json = attempt < 4
        max_tok = 2048 if attempt < 4 else 4096
        think = "low" if attempt < 6 else "default"
        try:
            raw = chat_call(base_url, api_key, tenant, judge_model, judge_msgs, max_tokens=max_tok, thinking_mode=think, json_mode=use_json)
            last_raw = raw
            parsed = parse_strict_judge_json(raw)
            if parsed is not None:
                return parsed
        except Exception as e:
            last_raw = f"EXC: {e}"
        time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Strict judge JSON parsing failed after 8 attempts on {judge_model}: {last_raw[:200]!r}")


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


def build_normalized_context(conn: sqlite3.Connection, hits: list[list[dict]], max_chars: int = 10000) -> str:
    """Uniform normalized context renderer (identical budget & layout for ALL retrievers)."""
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
                if len(txt) > 1400:
                    txt = txt[:1000] + "\n...[truncated]...\n" + txt[-350:]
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
        for delta in (-1, 0, 1):
            t = fetch_turn_text(conn, g["session_id"], g["message"] + delta)
            if t:
                prefix = "GOLD TURN: " if delta == 0 else f"NEIGHBOR ({delta:+d}): "
                if len(t) > 1800:
                    t = t[:1300] + "\n...\n" + t[-450:]
                parts.append(prefix + t)
    return "\n\n".join(parts)


def retrieval_rank_bucket(hits: list[list[dict]], gold_set: set[tuple[str, int]]) -> str:
    for i, hit in enumerate(hits[:8]):
        if any((x["session_id"], x["message"]) in gold_set for x in hit):
            return "hit@1" if i == 0 else "rank2_8"
    return "miss@8"


def cohen_kappa_binary(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    p1_a = sum(1 for x in a if x == 1) / n
    p1_b = sum(1 for y in b if y == 1) / n
    pe = p1_a * p1_b + (1 - p1_a) * (1 - p1_b)
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--funes-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    base_url, api_key, tenant = load_codex_creds()
    rng = random.Random(42)

    plan = [
        ("funes-memory", "funes-memory/questions.jsonl", 60, True),
        ("swe-chat-zh", "swe-chat/questions-zh.jsonl", 30, False),
        ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", 30, False),
    ]
    retrievers = [
        ("funes_v1_14", lambda sid: os.path.join(args.funes_dir, sid, "recall.jsonl")),
        ("traj_qwen3_rerank", lambda sid: os.path.join(args.results, f"{sid}__hybrid-qwen3-rerank.jsonl")),
        ("traj_ds41_nothink", lambda sid: os.path.join(args.results, f"{sid}__hybrid-ds41flash-nothink.jsonl")),
        ("traj_adaptive", lambda sid: os.path.join(args.results, f"{sid}__hybrid-adaptive.jsonl")),
        ("traj_gpt62_full", lambda sid: os.path.join(args.results, f"{sid}__hybrid-gpt62sol-full.jsonl")),
    ]
    readers = [
        ("deepseek-v4.1-flash", "disabled"),
        ("gpt-6.1-sol", "low"),
    ]
    judge_primary = "gemini-4-neon"
    judge_audit = "gpt-6.2-sol"

    # Build normalized contexts & gold evidence once per (question, retriever)
    items = []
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
            gold_set = {(g["session_id"], g["message"]) for g in q["gold"]}
            gold_ev = build_gold_evidence(conn, q["gold"])
            for rname, _ in retrievers:
                hits = ret_hits[rname][q["id"]]
                ctx = build_normalized_context(conn, hits, max_chars=10000)
                bucket = retrieval_rank_bucket(hits, gold_set)
                for reader_model, reader_think in readers:
                    items.append({
                        "subset": sid,
                        "id": q["id"],
                        "kind": q["kind"],
                        "question": q["question"],
                        "retriever": rname,
                        "rank_bucket": bucket,
                        "reader": reader_model,
                        "reader_think": reader_think,
                        "context": ctx,
                        "ctx_chars": len(ctx),
                        "gold_evidence": gold_ev,
                    })
        conn.close()

    print(f"Running v2 Downstream Grounded QA: {len(items)} total evaluations (120 Qs x 5 retrievers x 2 readers, primary judge={judge_primary})...", flush=True)
    t0 = time.time()

    def eval_one(it):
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
                "content": f"Question: {it['question']}\n\nRetrieved Session Excerpts:\n{it['context']}",
            },
        ]
        answer = chat_call(base_url, api_key, tenant, it["reader"], reader_msgs, max_tokens=2048, thinking_mode=it["reader_think"])
        judge_msgs = [
            {
                "role": "system",
                "content": (
                    "You are an impartial evaluator grading whether a candidate answer to a question about a "
                    "past coding-agent session is factually correct according to the verbatim Gold Session Evidence.\n"
                    "Rubric:\n"
                    "  2 = Fully Correct & Grounded: accurately states the core decision, diagnosis, or verdict in the Gold Evidence.\n"
                    "  1 = Partially Correct: captures part of the answer or is incomplete without contradicting the Gold Evidence.\n"
                    "  0 = Incorrect / Unsupported / INSUFFICIENT CONTEXT: wrong, hallucinated, wrong session/PR, or refused.\n"
                    "Respond ONLY with valid JSON: {\"score\": 0, \"reason\": \"short explanation\"}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {it['question']}\n\n"
                    f"Verbatim Gold Session Evidence:\n{it['gold_evidence']}\n\n"
                    f"Candidate Answer:\n{answer}"
                ),
            },
        ]
        score, reason = judge_with_strict_retry(base_url, api_key, tenant, judge_primary, judge_msgs)
        return {
            "subset": it["subset"],
            "id": it["id"],
            "kind": it["kind"],
            "retriever": it["retriever"],
            "rank_bucket": it["rank_bucket"],
            "reader": it["reader"],
            "ctx_chars": it["ctx_chars"],
            "answer": answer,
            "score": score,
            "reason": reason,
            "_judge_msgs": judge_msgs,
        }

    records = []
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    try:
        futs = [ex.submit(eval_one, it) for it in items]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                records.append(fut.result())
            except Exception as e:
                print(f"  [ERROR at {done_i}/{len(items)}]: {e}", flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                raise
            if done_i % 40 == 0 or done_i == len(items):
                print(f"  [downstream-qa-v2] {done_i}/{len(items)} done ({time.time()-t0:.1f}s)", flush=True)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    # Inter-Judge Agreement Audit on 60 stratified records from Reader 1 (deepseek-v4.1-flash)
    audit_pool = [r for r in records if r["reader"] == readers[0][0]]
    rng.shuffle(audit_pool)
    audit_sample = audit_pool[:60]
    print(f"Running Inter-Judge Agreement Audit ({len(audit_sample)} answers with second judge={judge_audit})...", flush=True)
    audit_scores_1, audit_scores_2 = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [(r, ex.submit(judge_with_strict_retry, base_url, api_key, tenant, judge_audit, r["_judge_msgs"])) for r in audit_sample]
        for r, fut in futs:
            s2, _ = fut.result()
            audit_scores_1.append(1 if r["score"] == 2 else 0)
            audit_scores_2.append(1 if s2 == 2 else 0)
    kappa = cohen_kappa_binary(audit_scores_1, audit_scores_2)
    raw_agree = sum(1 for x, y in zip(audit_scores_1, audit_scores_2) if x == y) / len(audit_scores_1)
    print(f"  [inter-judge] raw agreement={raw_agree*100:.1f}% | Cohen's kappa={kappa:.4f} (n={len(audit_scores_1)})", flush=True)

    # Strip temp judge_msgs before saving
    for r in records:
        r.pop("_judge_msgs", None)

    # Compute per-reader summaries + Holm-Bonferroni corrected p-values + retrieval-rank-conditioned accuracy
    summary = {"readers": {}, "inter_judge": {"primary": judge_primary, "secondary": judge_audit, "n": len(audit_scores_1), "raw_agreement": round(raw_agree, 4), "cohen_kappa": round(kappa, 4)}}
    for reader_model, _ in readers:
        r_recs = [r for r in records if r["reader"] == reader_model]
        by_ret = {}
        for r in r_recs:
            by_ret.setdefault(r["retriever"], {})[(r["subset"], r["id"])] = r
        q_keys = sorted(by_ret["funes_v1_14"].keys())
        base_sc = [by_ret["funes_v1_14"][k]["score"] for k in q_keys]

        ret_names = [rn for rn, _ in retrievers]
        raw_ps = []
        ret_stats = {}
        for rname in ret_names:
            sc_list = [by_ret[rname][k]["score"] for k in q_keys]
            strict = sum(x == 2 for x in sc_list)
            part = sum(x == 1 for x in sc_list)
            norm = statistics.mean(sc_list) / 2.0
            p_raw = 1.0 if rname == "funes_v1_14" else paired_randomization_test(base_sc, sc_list, n_perm=10000)
            if rname != "funes_v1_14":
                raw_ps.append(p_raw)
            by_sub = {}
            for sub in ["funes-memory", "swe-chat-zh", "thomasmustier-pi-sessions"]:
                sub_sc = [by_ret[rname][k]["score"] for k in q_keys if k[0] == sub]
                by_sub[sub] = {"n": len(sub_sc), "strict_acc": round(sum(x == 2 for x in sub_sc) / len(sub_sc), 4)}
            ret_stats[rname] = {
                "n": len(sc_list),
                "strict_count": strict,
                "partial_count": part,
                "strict_acc": round(strict / len(sc_list), 4),
                "mean_norm_score": round(norm, 4),
                "avg_ctx_chars": round(statistics.mean(by_ret[rname][k]["ctx_chars"] for k in q_keys), 0),
                "p_raw": round(p_raw, 6),
                "by_subset": by_sub,
            }
        adj_ps = holm_bonferroni(raw_ps)
        for idx, rname in enumerate(ret_names[1:]):
            ret_stats[rname]["p_holm"] = round(adj_ps[idx], 6)
        ret_stats["funes_v1_14"]["p_holm"] = 1.0

        # Retrieval-rank-conditioned QA accuracy across all 600 (question, retriever) pairs for this reader
        by_bucket = {}
        for b in ("hit@1", "rank2_8", "miss@8"):
            b_recs = [r for r in r_recs if r["rank_bucket"] == b]
            if b_recs:
                by_bucket[b] = {
                    "n": len(b_recs),
                    "strict_acc": round(sum(r["score"] == 2 for r in b_recs) / len(b_recs), 4),
                    "mean_norm_score": round(statistics.mean(r["score"] for r in b_recs) / 2.0, 4),
                }

        summary["readers"][reader_model] = {"by_retriever": ret_stats, "by_rank_bucket": by_bucket}
        print(f"\n=== READER: {reader_model} (Normalized 10k Context, ZERO parse_fallback) ===")
        for rname in ret_names:
            st = ret_stats[rname]
            print(f"  {rname:20s} | Strict={st['strict_count']}/{st['n']} ({st['strict_acc']*100:.1f}%) | Norm={st['mean_norm_score']*100:.1f}% | ctx={st['avg_ctx_chars']:.0f}c | p_holm={st['p_holm']:.5f}")
        print("  Rank-Conditioned QA:", by_bucket)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as wf:
        json.dump({"summary": summary, "records": records}, wf, indent=2, ensure_ascii=False)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
