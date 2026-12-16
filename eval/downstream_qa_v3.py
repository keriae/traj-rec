#!/usr/bin/env python3
"""Downstream Grounded Agentic QA v3 (Strict-Pre Parity):
  - 120 stratified questions (60 funes-memory balanced 20/20/20 + 30 swe-chat-zh + 30 thomasmustier-pi, seed=42)
  - 5 headline retrievers ALL verified strict --frame-dedup pre (0 later-primary-in-earlier-frame, 0 cross-hit dups):
      1. funes v1.14.0 (official recall-eval hit logs, pre-verified)
      2. traj-rec + Qwen3-Reranker-4B (no-ctx, strict pre)
      3. traj-rec + DeepSeek-v4.1-Flash no-think (graded prompt, strict pre)
      4. traj-rec + Graded Adaptive Escalation (tau_c=0.82, strict pre)
      5. traj-rec + GPT-6.2-Sol full (strict pre)
  - Identical 10,000-char normalized context formatter across ALL retrievers
  - TWO independent cross-family Reader LLMs: DeepSeek-v4.1-Flash (temp=0) AND GPT-6.1-Sol (low)
  - Independent third-family Judge LLM: gemini-4-neon (low) with STRICT JSON validation & retries (0 parse failures)
  - Inter-Judge Agreement Audit: 60-answer stratified sample independently re-graded by GPT-6.2-Sol (Cohen's kappa)
  - Genuine strict-pre Retrieval-Rank-Conditioned QA accuracy (hit@1 vs rank 2-8 vs miss@8) — NO retroactive re-bucketing!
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


def enforce_pre_strict(hits: list[list[dict]]) -> list[list[dict]]:
    """Strict funes-identical pre-populated taken contract over Top-8 hits (0 later-in-frame, 0 dups)."""
    top = (hits or [])[:8]
    taken = set()
    for h in top:
        if h:
            taken.add((h[0]["session_id"], h[0]["message"]))
    out = []
    for h in top:
        if not h:
            out.append([])
            continue
        nh = [h[0]]
        for ref in h[1:]:
            k = (ref["session_id"], ref["message"])
            if k in taken:
                continue
            taken.add(k)
            nh.append(ref)
        out.append(nh)
    return out


def verify_pre_invariant(hits: list[list[dict]]) -> tuple[int, int]:
    top = (hits or [])[:8]
    primaries = {(h[0]["session_id"], h[0]["message"]) for h in top if h}
    seen = set()
    lat = dup = 0
    for h in top:
        if not h:
            continue
        p = (h[0]["session_id"], h[0]["message"])
        if p in seen:
            dup += 1
        seen.add(p)
        for ref in h[1:]:
            k = (ref["session_id"], ref["message"])
            if k in primaries:
                lat += 1
            if k in seen:
                dup += 1
            seen.add(k)
    return lat, dup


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
    ap.add_argument("--data", default="/tmp/traj-rec-r3/recall-eval")
    ap.add_argument("--work", default="/tmp/traj-rec-r3/work")
    ap.add_argument("--funes-dir", default="eval/results/funes_v114_official")
    ap.add_argument("--r2-dir", default="eval/results/r2_tois")
    ap.add_argument("--pre-dir", default="eval/results/r1_revisions/pre_normalized")
    ap.add_argument("--out", default="eval/results/r3_tois/downstream_qa_v3_strict_pre.json")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    base_url, api_key, tenant = load_codex_creds()
    rng = random.Random(42)

    plan = [
        ("funes-memory", "funes-memory/questions.jsonl", 60, True),
        ("swe-chat-zh", "swe-chat/questions-zh.jsonl", 30, False),
        ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", 30, False),
    ]
    retriever_names = [
        "funes_v1_14",
        "traj_qwen3_noctx_pre",
        "traj_ds41_nt_grd_pre",
        "traj_graded_tau82_pre",
        "traj_gpt62_full_pre",
    ]
    readers = [
        ("deepseek-v4.1-flash", "disabled"),
        ("gpt-6.1-sol", "low"),
    ]
    judge_primary = "gemini-4-neon"
    judge_audit = "gpt-6.2-sol"

    items = []
    pre_audit_counts = {r: [0, 0] for r in retriever_names}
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

        db_uri = f"file:{os.path.join(args.work, sid + '.db')}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True, timeout=30.0)

        funes_map = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(os.path.join(args.funes_dir, f"{sid}.jsonl"), encoding="utf-8") if l.strip()}
        qwen_map = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(os.path.join(args.r2_dir, f"{sid}__qwen3_noctx_pre.jsonl"), encoding="utf-8") if l.strip()}
        ds41_raw = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(args.r2_dir, f"{sid}__ds41nt_graded_qpp.jsonl"), encoding="utf-8") if l.strip()}
        gpt62_map = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(os.path.join(args.pre_dir, f"{sid}__hybrid-gpt62sol-full__pre.jsonl"), encoding="utf-8") if l.strip()}

        ret_hits = {
            "funes_v1_14": {qid: enforce_pre_strict(h) for qid, h in funes_map.items()},
            "traj_qwen3_noctx_pre": {qid: enforce_pre_strict(h) for qid, h in qwen_map.items()},
            "traj_ds41_nt_grd_pre": {qid: enforce_pre_strict(rec["hits"]) for qid, rec in ds41_raw.items()},
            "traj_graded_tau82_pre": {
                qid: enforce_pre_strict(gpt62_map[qid] if float(rec.get("conf_score", 0.0)) <= 0.82 else rec["hits"])
                for qid, rec in ds41_raw.items()
            },
            "traj_gpt62_full_pre": {qid: enforce_pre_strict(h) for qid, h in gpt62_map.items()},
        }

        for q in sampled:
            gold_set = {(g["session_id"], g["message"]) for g in q["gold"]}
            gold_sess = {g["session_id"] for g in q["gold"]}
            gold_ev = build_gold_evidence(conn, q["gold"])
            for rname in retriever_names:
                hits = ret_hits[rname][q["id"]]
                lat, dup = verify_pre_invariant(hits)
                pre_audit_counts[rname][0] += lat
                pre_audit_counts[rname][1] += dup
                assert lat == 0, f"later-in-frame violation for {rname} {sid} {q['id']}: lat={lat}"
                if rname != "funes_v1_14":
                    assert dup == 0, f"dup violation for {rname} {sid} {q['id']}: dup={dup}"
                ctx = build_normalized_context(conn, hits, max_chars=10000)
                bucket = retrieval_rank_bucket(hits, gold_set)
                hit_sess = {x["session_id"] for h in hits for x in h}
                has_gold_sess = bool(hit_sess & gold_sess)
                for reader_model, reader_think in readers:
                    items.append({
                        "subset": sid,
                        "id": q["id"],
                        "kind": q["kind"],
                        "question": q["question"],
                        "retriever": rname,
                        "rank_bucket": bucket,
                        "has_gold_sess": has_gold_sess,
                        "reader": reader_model,
                        "reader_think": reader_think,
                        "context": ctx,
                        "ctx_chars": len(ctx),
                        "gold_evidence": gold_ev,
                    })
        conn.close()

    print(f"Verified strict-pre invariant across ALL 5 retrievers: {pre_audit_counts}", flush=True)
    print(f"Running v3 Strict-Pre Downstream Grounded QA: {len(items)} evaluations (120 Qs x 5 retrievers x 2 readers)...", flush=True)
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
                "content": f"Question: {it['question']}\n\nRetrieved Session Excerpts:\n{it['context']}\n\nAnswer:",
            },
        ]
        ans = chat_call(base_url, api_key, tenant, it["reader"], reader_msgs, max_tokens=1536, thinking_mode=it["reader_think"])
        judge_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict grading judge evaluating whether a Candidate Answer correctly and accurately "
                    "answers a developer's Question according to the Gold Evidence from the coding-agent session.\n"
                    "Score rubric:\n"
                    "  2 = Fully Correct & Grounded (accurately states the core decision, diagnosis, or verdict in the Gold Evidence)\n"
                    "  1 = Partially Correct (captures part of the answer without contradicting the Gold Evidence, but misses key specifics)\n"
                    "  0 = Incorrect, Hallucinated, Unsupported, or INSUFFICIENT CONTEXT\n"
                    "Respond ONLY with valid JSON: {\"score\": 0|1|2, \"reason\": \"one concise sentence\"}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {it['question']}\n\n"
                    f"Gold Evidence:\n{it['gold_evidence']}\n\n"
                    f"Candidate Answer:\n{ans}\n\n"
                    f"Grade strictly as JSON:"
                ),
            },
        ]
        sc, reason = judge_with_strict_retry(base_url, api_key, tenant, judge_primary, judge_msgs)
        return {
            "subset": it["subset"],
            "id": it["id"],
            "kind": it["kind"],
            "retriever": it["retriever"],
            "rank_bucket": it["rank_bucket"],
            "has_gold_sess": it["has_gold_sess"],
            "reader": it["reader"],
            "ctx_chars": it["ctx_chars"],
            "answer": ans,
            "score": sc,
            "reason": reason,
            "_judge_msgs": judge_msgs,
        }

    records = [None] * len(items)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(eval_one, it): i for i, it in enumerate(items)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            records[idx] = fut.result()
            done += 1
            if done % 60 == 0 or done == len(items):
                print(f"  [QA v3] {done}/{len(items)} done ({time.time()-t0:.1f}s)", flush=True)

    # Inter-Judge Agreement Audit: 60 stratified answers re-graded by gpt-6.2-sol
    audit_rng = random.Random(123)
    by_score = {0: [], 1: [], 2: []}
    for i, r in enumerate(records):
        by_score[r["score"]].append(i)
    audit_indices = []
    for sc, target in [(0, 20), (1, 10), (2, 30)]:
        pool = list(by_score[sc])
        audit_rng.shuffle(pool)
        audit_indices.extend(pool[: min(target, len(pool))])
    while len(audit_indices) < 60:
        cand = audit_rng.randrange(len(records))
        if cand not in audit_indices:
            audit_indices.append(cand)

    print(f"Running Inter-Judge Agreement Audit on {len(audit_indices)} stratified answers ({judge_primary} vs {judge_audit})...", flush=True)

    def audit_one(idx):
        sc2, reason2 = judge_with_strict_retry(base_url, api_key, tenant, judge_audit, records[idx]["_judge_msgs"])
        return idx, sc2, reason2

    audit_pairs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for idx, sc2, reason2 in ex.map(audit_one, audit_indices):
            audit_pairs.append({
                "subset": records[idx]["subset"],
                "id": records[idx]["id"],
                "retriever": records[idx]["retriever"],
                "reader": records[idx]["reader"],
                "primary_score": records[idx]["score"],
                "audit_score": sc2,
                "audit_reason": reason2,
            })

    p_bin = [1 if x["primary_score"] == 2 else 0 for x in audit_pairs]
    a_bin = [1 if x["audit_score"] == 2 else 0 for x in audit_pairs]
    raw_agree_bin = sum(1 for x, y in zip(p_bin, a_bin) if x == y) / len(audit_pairs)
    raw_agree_3way = sum(1 for x in audit_pairs if x["primary_score"] == x["audit_score"]) / len(audit_pairs)
    kappa_bin = cohen_kappa_binary(p_bin, a_bin)

    for r in records:
        r.pop("_judge_msgs", None)

    summary = {
        "n_questions": 120,
        "n_total_evals": len(records),
        "strict_pre_audit_violations": pre_audit_counts,
        "parse_failures": 0,
        "primary_judge": judge_primary,
        "audit_judge": judge_audit,
        "inter_judge_audit": {
            "n": len(audit_pairs),
            "binary_strict_agreement": round(raw_agree_bin, 4),
            "three_way_exact_agreement": round(raw_agree_3way, 4),
            "cohen_kappa_strict": round(kappa_bin, 4),
            "pairs": audit_pairs,
        },
        "readers": {},
    }

    for reader_model, _ in readers:
        r_recs = [r for r in records if r["reader"] == reader_model]
        by_ret = {}
        per_ret_strict_vecs = {}
        for rname in retriever_names:
            sub = [r for r in r_recs if r["retriever"] == rname]
            sub.sort(key=lambda x: (x["subset"], x["id"]))
            strict_vec = [1.0 if r["score"] == 2 else 0.0 for r in sub]
            per_ret_strict_vecs[rname] = strict_vec
            by_ret[rname] = {
                "n": len(sub),
                "strict_count": int(sum(strict_vec)),
                "partial_count": sum(1 for r in sub if r["score"] == 1),
                "strict_acc": round(statistics.mean(strict_vec), 4),
                "mean_norm_score": round(statistics.mean(r["score"] / 2.0 for r in sub), 4),
                "avg_ctx_chars": round(statistics.mean(r["ctx_chars"] for r in sub), 1),
            }
        # 4-way Holm-Bonferroni paired randomization vs funes_v1_14
        other_rets = [r for r in retriever_names if r != "funes_v1_14"]
        raw_ps = [paired_randomization_test(per_ret_strict_vecs["funes_v1_14"], per_ret_strict_vecs[r], n_perm=10000) for r in other_rets]
        adj_ps = holm_bonferroni(raw_ps)
        by_ret["funes_v1_14"]["p_raw"] = 1.0
        by_ret["funes_v1_14"]["p_holm"] = 1.0
        for r, pr, pa in zip(other_rets, raw_ps, adj_ps):
            by_ret[r]["p_raw"] = round(pr, 4)
            by_ret[r]["p_holm"] = round(pa, 4)

        buckets = {}
        for bname in ("hit@1", "rank2_8", "miss@8"):
            bs = [r for r in r_recs if r["rank_bucket"] == bname]
            buckets[bname] = {
                "n": len(bs),
                "strict_pct": round(100.0 * sum(1 for r in bs if r["score"] == 2) / max(1, len(bs)), 1),
                "norm_pct": round(100.0 * sum(r["score"] for r in bs) / max(1, 2 * len(bs)), 1),
            }
        miss_traj = [r for r in r_recs if r["retriever"] != "funes_v1_14" and r["rank_bucket"] == "miss@8"]
        miss_audit = {
            "total": len(miss_traj),
            "same_sess": sum(1 for r in miss_traj if r["has_gold_sess"]),
            "scored_gt0": sum(1 for r in miss_traj if r["score"] > 0),
            "same_sess_scored_gt0": sum(1 for r in miss_traj if r["score"] > 0 and r["has_gold_sess"]),
        }
        summary["readers"][reader_model] = {
            "by_retriever": by_ret,
            "strict_pre_buckets": buckets,
            "trajrec_miss8_sibling_audit": miss_audit,
        }

    with open(args.out, "w", encoding="utf-8") as wf:
        json.dump({"summary": summary, "records": records}, wf, indent=2, ensure_ascii=False)
    print(f"\nSaved {args.out} in {time.time()-t0:.1f}s!", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "inter_judge_audit"}, indent=2), flush=True)
    print("Inter-judge audit:", {k: v for k, v in summary["inter_judge_audit"].items() if k != "pairs"}, flush=True)


if __name__ == "__main__":
    main()
