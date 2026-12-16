#!/usr/bin/env python3
"""Causal Audit Suite for Downstream Grounded QA:
  1. Exact in-context vs. 10k-char truncation decomposition + within-question paired rank analysis
     over all 1,200 strict-pre answers in downstream_qa_v3_strict_pre.json.
  2. Controlled Causal Position-Permutation Experiment (Hit #1 <-> Hit #5 within IDENTICAL rendered
     10k-char contexts, zero truncation difference, zero query/retriever confound) across both Readers.
  3. Add missing headline methods to Table 13:
     - traj-rec + Qwen3-4B (asym-asst, strict pre) across all 120 questions x 2 Readers
     - traj-rec + Live Graded Adaptive (AdaptiveRecallService, tau_c=0.82, strict pre) across all 120 x 2
       (reusing exact cached identical-context answers from downstream_qa_v3_strict_pre.json where hits match).
  4. Independent 4th-family Judge Audit (grok-4.6, zero family overlap with DeepSeek Reader A,
     GPT-6.1 Reader B, Gemini-4 primary judge, or GPT-6.2 retriever) on BOTH:
     - the 60-item stratified sample (20/10/30 explicitly disclosed), AND
     - a 60-item unstratified simple random sample (natural prevalence; reporting raw agreement,
       binary Cohen's kappa, and Gwet's AC1).
"""
import argparse
import collections
import concurrent.futures
import json
import os
import random
import sqlite3
import statistics
import time

from downstream_qa_v3 import (
    build_gold_evidence,
    build_normalized_context,
    chat_call,
    cohen_kappa_binary,
    enforce_pre_strict,
    judge_with_strict_retry,
    load_codex_creds,
    retrieval_rank_bucket,
    verify_pre_invariant,
)
from significance import holm_bonferroni, paired_randomization_test


def gwet_ac1_binary(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pi1 = (sum(a) + sum(b)) / (2.0 * n)
    pe = 2.0 * pi1 * (1.0 - pi1)
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def reader_prompt(question: str, context: str):
    """100% verbatim Reader prompt from eval/downstream_qa_v3.py."""
    return [
        {
            "role": "system",
            "content": (
                "You are a grounded software engineering assistant answering a developer's question "
                "about a past coding-agent session. Use ONLY the provided retrieved session excerpts. "
                "Be concise and specific "
                "(cite exact decisions, root causes, numbers, flags, or PR verdicts). "
                "If the retrieved excerpts do not contain the answer, respond strictly with: INSUFFICIENT CONTEXT."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nRetrieved Session Excerpts:\n{context}\n\nAnswer:",
        },
    ]


def judge_prompt(question: str, gold_ev: str, answer: str):
    """100% verbatim Judge prompt from eval/downstream_qa_v3.py."""
    return [
        {
            "role": "system",
            "content": (
                "You are a strict grading judge evaluating whether a Candidate Answer correctly and accurately "
                "answers a developer's Question according to the Gold Evidence from the coding-agent session.\n"
                "Score rubric:\n"
                "  2 = Fully Correct & Grounded (accurately states the core decision, diagnosis, or verdict in the Gold Evidence)\n"
                "  1 = Partially Correct (captures part of the answer without contradicting the Gold Evidence, but misses key specifics)\n"
                "  0 = Incorrect, Hallucinated, Unsupported, or INSUFFICIENT CONTEXT\n"
                'Respond ONLY with valid JSON: {"score": 0|1|2, "reason": "one concise sentence"}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Gold Evidence:\n{gold_ev}\n\n"
                f"Candidate Answer:\n{answer}\n\n"
                f"Grade strictly as JSON:"
            ),
        },
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/traj-rec-r3/recall-eval")
    ap.add_argument("--work", default="/tmp/traj-rec-r3/work")
    ap.add_argument("--v3-json", default="eval/results/r3_tois/downstream_qa_v3_strict_pre.json")
    ap.add_argument("--out", default="eval/results/r4_tois/downstream_qa_m2_audit.json")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    base_url, api_key, tenant = load_codex_creds()

    v3 = json.load(open(args.v3_json, encoding="utf-8"))
    v3_recs = v3["records"]

    plan = [
        ("funes-memory", "funes-memory/questions.jsonl", 60, True),
        ("swe-chat-zh", "swe-chat/questions-zh.jsonl", 30, False),
        ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", 30, False),
    ]
    readers = [
        ("deepseek-v4.1-flash", "disabled"),
        ("gpt-6.1-sol", "low"),
    ]
    judge_primary = "gemini-4-neon"
    judge_4th = "grok-4.6"

    rng = random.Random(42)
    sampled_all = []
    conns = {}
    ret_maps = {}
    gold_sets = {}
    gold_evs = {}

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

        conn = sqlite3.connect(f"file:{os.path.join(args.work, sid + '.db')}?mode=ro", uri=True, timeout=30.0)
        conns[sid] = conn

        funes_map = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"eval/results/funes_v114_official/{sid}.jsonl") if l.strip()}
        qwen_nc_map = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"eval/results/r2_tois/{sid}__qwen3_noctx_pre.jsonl") if l.strip()}
        qwen_as_map = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"eval/results/r3_tois/{sid}__qwen3_asym_pre.jsonl") if l.strip()}
        ds41_raw = {json.loads(l)["id"]: json.loads(l) for l in open(f"eval/results/r2_tois/{sid}__ds41nt_graded_qpp.jsonl") if l.strip()}
        live_map = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"eval/results/r3_tois/{sid}__live_graded_tau82.jsonl") if l.strip()}
        gpt62_map = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"eval/results/r1_revisions/pre_normalized/{sid}__hybrid-gpt62sol-full__pre.jsonl") if l.strip()}

        ret_maps[sid] = {
            "funes_v1_14": {qid: enforce_pre_strict(h) for qid, h in funes_map.items()},
            "traj_qwen3_noctx_pre": {qid: enforce_pre_strict(h) for qid, h in qwen_nc_map.items()},
            "traj_qwen3_asym_pre": {qid: enforce_pre_strict(h) for qid, h in qwen_as_map.items()},
            "traj_ds41_nt_grd_pre": {qid: enforce_pre_strict(rec["hits"]) for qid, rec in ds41_raw.items()},
            "traj_graded_tau82_pre": {
                qid: enforce_pre_strict(gpt62_map[qid] if float(rec.get("conf_score", 0.0)) <= 0.82 else rec["hits"])
                for qid, rec in ds41_raw.items()
            },
            "traj_live_graded_tau82_pre": {qid: enforce_pre_strict(h) for qid, h in live_map.items()},
            "traj_gpt62_full_pre": {qid: enforce_pre_strict(h) for qid, h in gpt62_map.items()},
        }
        for q in sampled:
            sampled_all.append((sid, q))
            gold_sets[(sid, q["id"])] = {(g["session_id"], g["message"]) for g in q["gold"]}
            gold_evs[(sid, q["id"])] = build_gold_evidence(conn, q["gold"])

    # Index existing v3 records by (subset, id, retriever, reader) and also by (subset, id, reader, context)
    v3_by_key = {}
    v3_by_ctx = {}
    for r in v3_recs:
        hits = ret_maps[r["subset"]][r["retriever"]][r["id"]]
        ctx = build_normalized_context(conns[r["subset"]], hits, max_chars=10000)
        r["_context"] = ctx
        gs = gold_sets[(r["subset"], r["id"])]
        blocks = ctx.split("--- Hit #")
        r["_in_ctx"] = any(f"session {s[:10]}" in blk and f"msg#{m}]" in blk for blk in blocks[1:] for s, m in gs)
        v3_by_key[(r["subset"], r["id"], r["retriever"], r["reader"])] = r
        v3_by_ctx[(r["subset"], r["id"], r["reader"], ctx)] = r

    # 1. Exact decomposition & within-question paired stats on existing 1,200 v3 records
    decomp = {}
    within_q = {}
    for reader_model, _ in readers:
        rd_recs = [r for r in v3_recs if r["reader"] == reader_model]
        b_out = {}
        for bname, fn in [
            ("hit@1", lambda r: r["rank_bucket"] == "hit@1"),
            ("rank2_8_all", lambda r: r["rank_bucket"] == "rank2_8"),
            ("rank2_8_in_ctx", lambda r: r["rank_bucket"] == "rank2_8" and r["_in_ctx"]),
            ("rank2_8_truncated", lambda r: r["rank_bucket"] == "rank2_8" and not r["_in_ctx"]),
            ("miss@8", lambda r: r["rank_bucket"] == "miss@8"),
        ]:
            sub = [r for r in rd_recs if fn(r)]
            n = len(sub)
            s2 = sum(1 for r in sub if r["score"] == 2)
            ns = sum(r["score"] / 2.0 for r in sub)
            b_out[bname] = {
                "n": n,
                "strict_2_of_2": s2,
                "strict_acc": round(s2 / n, 4) if n else 0.0,
                "norm_score": round(ns / n, 4) if n else 0.0,
            }
        decomp[reader_model] = b_out

        by_q = collections.defaultdict(list)
        for r in rd_recs:
            by_q[(r["subset"], r["id"])].append(r)
        p_h1_in, p_r28_in, p_h1_all, p_r28_all = [], [], [], []
        for grp in by_q.values():
            h1s = [1.0 if x["score"] == 2 else 0.0 for x in grp if x["rank_bucket"] == "hit@1" and x["_in_ctx"]]
            r_in = [1.0 if x["score"] == 2 else 0.0 for x in grp if x["rank_bucket"] == "rank2_8" and x["_in_ctx"]]
            r_all = [1.0 if x["score"] == 2 else 0.0 for x in grp if x["rank_bucket"] == "rank2_8"]
            if h1s and r_in:
                p_h1_in.append(statistics.mean(h1s))
                p_r28_in.append(statistics.mean(r_in))
            if h1s and r_all:
                p_h1_all.append(statistics.mean(h1s))
                p_r28_all.append(statistics.mean(r_all))
        within_q[reader_model] = {
            "in_ctx_n_questions": len(p_h1_in),
            "in_ctx_hit1": round(statistics.mean(p_h1_in), 4),
            "in_ctx_rank2_8": round(statistics.mean(p_r28_in), 4),
            "in_ctx_diff_pp": round(100.0 * (statistics.mean(p_r28_in) - statistics.mean(p_h1_in)), 2),
            "in_ctx_p": round(paired_randomization_test(p_h1_in, p_r28_in, n_perm=10000), 5),
            "all_r28_n_questions": len(p_h1_all),
            "all_r28_hit1": round(statistics.mean(p_h1_all), 4),
            "all_r28_rank2_8": round(statistics.mean(p_r28_all), 4),
            "all_r28_diff_pp": round(100.0 * (statistics.mean(p_r28_all) - statistics.mean(p_h1_all)), 2),
            "all_r28_p": round(paired_randomization_test(p_h1_all, p_r28_all, n_perm=10000), 5),
        }

    # 2. Controlled Causal Position-Permutation Experiment (Hit #1 <-> Hit #5 within IDENTICAL rendered 10k blocks!)
    perm_tasks = []
    for sid, q in sampled_all:
        hits = ret_maps[sid]["traj_gpt62_full_pre"][q["id"]]
        gs = gold_sets[(sid, q["id"])]
        if retrieval_rank_bucket(hits, gs) != "hit@1":
            continue
        ctx_orig = build_normalized_context(conns[sid], hits, max_chars=10000)
        blocks = ctx_orig.split("\n\n--- Hit #")
        if len(blocks) < 5:
            continue
        # Re-add delimiter to blocks[1:]
        norm_blocks = [blocks[0]] + ["--- Hit #" + b for b in blocks[1:]]
        # Swap Hit #1 (index 0) with Hit #5 (index 4), updating ONLY the "--- Hit #k" header numbers
        # so the passage texts and total character budget are 100% IDENTICAL!
        swapped = list(norm_blocks)
        b0 = norm_blocks[0].replace("--- Hit #1 ", "--- Hit #5 ", 1)
        b4 = norm_blocks[4].replace("--- Hit #5 ", "--- Hit #1 ", 1)
        swapped[0] = b4
        swapped[4] = b0
        ctx_perm = "\n\n".join(swapped)
        assert len(ctx_perm) == len(ctx_orig), "Permuted context length mismatch!"
        for reader_model, reader_think in readers:
            orig_rec = v3_by_key[(sid, q["id"], "traj_gpt62_full_pre", reader_model)]
            perm_tasks.append({
                "subset": sid, "id": q["id"], "kind": q["kind"], "question": q["question"],
                "reader": reader_model, "reader_think": reader_think,
                "orig_score": orig_rec["score"], "context": ctx_perm,
                "gold_evidence": gold_evs[(sid, q["id"])],
            })

    print(f"[M2.2] Running Causal Hit#1 <-> Hit#5 Permutation on {len(perm_tasks)} evaluations...", flush=True)

    def run_reader_judge(task):
        ans = chat_call(base_url, api_key, tenant, task["reader"], reader_prompt(task["question"], task["context"]),
                        max_tokens=1536, thinking_mode=task["reader_think"])
        sc, reason = judge_with_strict_retry(base_url, api_key, tenant, judge_primary,
                                             judge_prompt(task["question"], task["gold_evidence"], ans))
        return {**{k: v for k, v in task.items() if k not in ("context", "gold_evidence")},
                "answer": ans, "score": sc, "reason": reason}

    perm_results = [None] * len(perm_tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_reader_judge, t): i for i, t in enumerate(perm_tasks)}
        for fut in concurrent.futures.as_completed(futs):
            perm_results[futs[fut]] = fut.result()

    perm_summary = {}
    for reader_model, _ in readers:
        sub = [r for r in perm_results if r["reader"] == reader_model]
        orig_s2 = [1.0 if r["orig_score"] == 2 else 0.0 for r in sub]
        perm_s2 = [1.0 if r["score"] == 2 else 0.0 for r in sub]
        orig_nm = [r["orig_score"] / 2.0 for r in sub]
        perm_nm = [r["score"] / 2.0 for r in sub]
        perm_summary[reader_model] = {
            "n": len(sub),
            "hit1_strict": round(statistics.mean(orig_s2), 4),
            "hit5_strict": round(statistics.mean(perm_s2), 4),
            "diff_strict_pp": round(100.0 * (statistics.mean(perm_s2) - statistics.mean(orig_s2)), 2),
            "p_strict": round(paired_randomization_test(orig_s2, perm_s2, n_perm=10000), 5),
            "hit1_norm": round(statistics.mean(orig_nm), 4),
            "hit5_norm": round(statistics.mean(perm_nm), 4),
            "diff_norm_pp": round(100.0 * (statistics.mean(perm_nm) - statistics.mean(orig_nm)), 2),
            "p_norm": round(paired_randomization_test(orig_nm, perm_nm, n_perm=10000), 5),
        }
        print(f"  [Perm {reader_model}] n={len(sub)} | Hit#1={perm_summary[reader_model]['hit1_strict']*100:.1f}% -> Hit#5={perm_summary[reader_model]['hit5_strict']*100:.1f}% ({perm_summary[reader_model]['diff_strict_pp']:+.2f}pp, p={perm_summary[reader_model]['p_strict']})", flush=True)

    # 3. Missing headline retrievers for Table 13: Qwen3-4B (asym-asst) AND Live Graded Adaptive (tau=0.82)
    extra_tasks = []
    extra_cached = []
    for rname in ("traj_qwen3_asym_pre", "traj_live_graded_tau82_pre"):
        for sid, q in sampled_all:
            hits = ret_maps[sid][rname][q["id"]]
            lat, dup = verify_pre_invariant(hits)
            assert lat == 0 and dup == 0, f"pre violation {rname} {sid} {q['id']}"
            ctx = build_normalized_context(conns[sid], hits, max_chars=10000)
            bucket = retrieval_rank_bucket(hits, gold_sets[(sid, q["id"])])
            for reader_model, reader_think in readers:
                hit_cached = v3_by_ctx.get((sid, q["id"], reader_model, ctx))
                if hit_cached is not None:
                    extra_cached.append({
                        "subset": sid, "id": q["id"], "kind": q["kind"], "retriever": rname,
                        "rank_bucket": bucket, "reader": reader_model, "ctx_chars": len(ctx),
                        "score": hit_cached["score"], "reason": hit_cached["reason"], "cached": True,
                    })
                else:
                    extra_tasks.append({
                        "subset": sid, "id": q["id"], "kind": q["kind"], "question": q["question"],
                        "retriever": rname, "rank_bucket": bucket, "reader": reader_model,
                        "reader_think": reader_think, "context": ctx, "ctx_chars": len(ctx),
                        "gold_evidence": gold_evs[(sid, q["id"])],
                    })

    print(f"[M2.3] Evaluating {len(extra_tasks)} new (cached {len(extra_cached)}) headline retriever QA items...", flush=True)
    extra_ran = [None] * len(extra_tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_reader_judge, t): i for i, t in enumerate(extra_tasks)}
        for fut in concurrent.futures.as_completed(futs):
            extra_ran[futs[fut]] = fut.result()

    extra_all = extra_cached + extra_ran
    extra_summary = {}
    for rname in ("traj_qwen3_asym_pre", "traj_live_graded_tau82_pre"):
        extra_summary[rname] = {}
        for reader_model, _ in readers:
            sub = [r for r in extra_all if r["retriever"] == rname and r["reader"] == reader_model]
            sub_map = {(r["subset"], r["id"]): r for r in sub}
            funes_scores = [1.0 if v3_by_key[(sid, q["id"], "funes_v1_14", reader_model)]["score"] == 2 else 0.0 for sid, q in sampled_all]
            cur_scores = [1.0 if sub_map[(sid, q["id"])]["score"] == 2 else 0.0 for sid, q in sampled_all]
            s2 = sum(int(x) for x in cur_scores)
            nm = statistics.mean(sub_map[(sid, q["id"])]["score"] / 2.0 for sid, q in sampled_all)
            avg_ctx = statistics.mean(sub_map[(sid, q["id"])]["ctx_chars"] for sid, q in sampled_all)
            p_raw = paired_randomization_test(funes_scores, cur_scores, n_perm=10000)
            extra_summary[rname][reader_model] = {
                "n": len(sampled_all),
                "strict_2_of_2": s2,
                "strict_acc": round(s2 / len(sampled_all), 4),
                "norm_score": round(nm, 4),
                "avg_ctx_chars": round(avg_ctx, 1),
                "p_raw_vs_funes": round(p_raw, 5),
            }
            print(f"  [{rname:26s} | {reader_model:19s}] strict={s2}/120 ({s2/120*100:.1f}%) norm={nm*100:.1f}% ctx={avg_ctx:.0f} p_raw={p_raw:.5f}", flush=True)

    # 4. Independent 4th-family Judge Audit (grok-4.6) on BOTH:
    #    (a) exact same 60-item stratified sample (20/10/30, seed 123) AND
    #    (b) 60-item unstratified simple random sample (natural prevalence, seed 2026)
    rng_strat = random.Random(123)
    by_sc = {0: [], 1: [], 2: []}
    for idx, r in enumerate(v3_recs):
        by_sc[r["score"]].append(idx)
    strat_idxs = []
    for s_val, take in [(0, 20), (1, 10), (2, 30)]:
        pool = list(by_sc[s_val])
        rng_strat.shuffle(pool)
        strat_idxs.extend(pool[:take])

    rng_unstrat = random.Random(2026)
    unstrat_idxs = rng_unstrat.sample(range(len(v3_recs)), 60)
    unique_audit_idxs = sorted(set(strat_idxs) | set(unstrat_idxs))
    print(f"[M2.4] Running independent 4th-family ({judge_4th}) audit on {len(unique_audit_idxs)} unique answers (60 strat + 60 unstrat)...", flush=True)

    # Build question map
    q_text_map = {(sid, q["id"]): q["question"] for sid, q in sampled_all}

    def audit_one(idx):
        r = v3_recs[idx]
        msgs = judge_prompt(q_text_map[(r["subset"], r["id"])], gold_evs[(r["subset"], r["id"])], r["answer"])
        sc, reason = judge_with_strict_retry(base_url, api_key, tenant, judge_4th, msgs)
        return idx, sc, reason

    audit_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for idx, sc, reason in ex.map(audit_one, unique_audit_idxs):
            audit_map[idx] = (sc, reason)

    def summarize_audit(idxs, name):
        p_raw = [v3_recs[i]["score"] for i in idxs]
        a_raw = [audit_map[i][0] for i in idxs]
        p_bin = [1 if s == 2 else 0 for s in p_raw]
        a_bin = [1 if s == 2 else 0 for s in a_raw]
        exact3 = sum(1 for x, y in zip(p_raw, a_raw) if x == y) / len(idxs)
        bin_agree = sum(1 for x, y in zip(p_bin, a_bin) if x == y) / len(idxs)
        kap = cohen_kappa_binary(p_bin, a_bin)
        ac1 = gwet_ac1_binary(p_bin, a_bin)
        res = {
            "n": len(idxs),
            "primary_score_dist": {str(k): p_raw.count(k) for k in (0, 1, 2)},
            "exact_3way_agreement": round(exact3, 4),
            "binary_strict_agreement": round(bin_agree, 4),
            "binary_cohen_kappa": round(kap, 4),
            "binary_gwet_ac1": round(ac1, 4),
        }
        print(f"  [Audit {judge_4th} {name:12s}] n={len(idxs)} exact3={exact3*100:.1f}% bin={bin_agree*100:.1f}% kappa={kap:.3f} AC1={ac1:.3f}", flush=True)
        return res

    audit_4th_summary = {
        "audit_judge": judge_4th,
        "stratified_20_10_30": summarize_audit(strat_idxs, "stratified"),
        "unstratified_random": summarize_audit(unstrat_idxs, "unstratified"),
    }

    for conn in conns.values():
        conn.close()

    out_obj = {
        "in_context_vs_truncation_decomp": decomp,
        "within_question_paired_rank": within_q,
        "causal_hit1_hit5_permutation": perm_summary,
        "extra_headline_retrievers": extra_summary,
        "fourth_family_judge_audit": audit_4th_summary,
    }
    with open(args.out, "w", encoding="utf-8") as wf:
        json.dump(out_obj, wf, indent=2, ensure_ascii=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
