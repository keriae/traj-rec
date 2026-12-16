#!/usr/bin/env python3
"""Export a recall-eval subset's Parquet traces into traj-rec .funes.jsonl turns files,
preserving exact `source_message_index` so RecallHit coordinates align 100% with score.py.

Usage:
  python3 eval/export_traces.py <recall_eval_root> <sessions.jsonl> <out_turns_dir>
"""
import collections
import datetime
import json
import os
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

SELF = "huggingface/recall-eval"


def normalize_ts(ts) -> str:
    if isinstance(ts, datetime.datetime):
        ts = ts.astimezone(datetime.timezone.utc)
        return ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z"
    s = str(ts or "").strip()
    if not s:
        return "1970-01-01T00:00:00Z"
    if s.endswith("+00:00"):
        return s[:-6] + "Z"
    return s


def stringify_args(val) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"))


def extract_blocks(msg: dict, call_names: dict) -> list[dict]:
    role = msg.get("role") or "assistant"
    blocks = []

    if role == "tool":
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if content:
            call_id = msg.get("tool_call_id") or ""
            name = call_names.get(call_id) or msg.get("name") or ""
            blocks.append({
                "block_type": "tool_result",
                "text": content,
                "tool_name": name,
                "tool_use_id": call_id,
            })
        return blocks

    rc = msg.get("reasoning_content")
    if isinstance(rc, str) and rc.strip():
        blocks.append({"block_type": "thinking", "text": rc})

    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        blocks.append({"block_type": "text", "text": content})
    elif content is not None and not isinstance(content, str):
        s = json.dumps(content, ensure_ascii=False)
        if s.strip():
            blocks.append({"block_type": "text", "text": s})

    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = fn.get("name") or tc.get("name") or ""
        args = stringify_args(fn.get("arguments") if "arguments" in fn else tc.get("arguments"))
        cid = tc.get("id") or ""
        if cid and name:
            call_names[cid] = name
        blocks.append({
            "block_type": "tool_use",
            "text": args,
            "tool_name": name,
            "tool_use_id": cid,
        })
    return blocks


def main():
    if len(sys.argv) != 4:
        raise SystemExit(f"usage: {sys.argv[0]} <recall_eval_root> <sessions.jsonl> <out_dir>")
    root, sessions_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)

    with open(sessions_path, encoding="utf-8") as f:
        listed = [json.loads(l) for l in f if l.strip()]

    by_file = collections.defaultdict(set)
    for entry in listed:
        by_file[(entry["repo"], entry["revision"], entry["path"])].add(entry["session_id"])

    exported_sessions = 0
    exported_turns = 0
    for (repo, rev, path), want_ids in by_file.items():
        if repo == SELF and rev is None:
            local = os.path.join(root, path)
        else:
            local = hf_hub_download(repo, path, revision=rev, repo_type="dataset")
        schema_names = set(pq.read_schema(local).names)
        cols = [c for c in ["session_id", "harness", "messages", "metadata", "sent_at"] if c in schema_names]
        pf = pq.ParquetFile(local)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            sids = tbl.column("session_id").to_pylist()
            for row_i, sid in enumerate(sids):
                if sid not in want_ids:
                    continue
                harness = tbl.column("harness")[row_i].as_py() if "harness" in cols else "hf-traces"
                harness = harness or "hf-traces"
                sent_at = normalize_ts(tbl.column("sent_at")[row_i].as_py() if "sent_at" in cols else None)
                meta_raw = tbl.column("metadata")[row_i].as_py() if "metadata" in cols else None
                meta = json.loads(meta_raw) if isinstance(meta_raw, str) else (meta_raw or {})
                cwd = meta.get("cwd") or "" if isinstance(meta, dict) else ""
                repo_name = meta.get("repo") or "" if isinstance(meta, dict) else ""

                raw_msgs = tbl.column("messages")[row_i].as_py() or []
                call_names = {}
                turns_out = []
                seq = 0
                prev_uuid = ""
                for msg_idx, raw_m in enumerate(raw_msgs):
                    m = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
                    if not isinstance(m, dict):
                        continue
                    blocks = extract_blocks(m, call_names)
                    if not blocks:
                        continue
                    role = m.get("role") or "assistant"
                    if role not in ("user", "assistant", "tool", "system"):
                        role = "assistant"
                    tuuid = f"{sid}-{seq}"
                    turns_out.append({
                        "format": 1,
                        "session_id": sid,
                        "turn_uuid": tuuid,
                        "parent_uuid": prev_uuid,
                        "seq": seq,
                        "source_message_index": msg_idx,
                        "ts": sent_at,
                        "role": role,
                        "harness": harness,
                        "repo": repo_name,
                        "cwd": cwd,
                        "blocks": blocks,
                    })
                    prev_uuid = tuuid
                    seq += 1

                if not turns_out:
                    continue
                safe_sid = sid.replace("/", "_")
                out_file = os.path.join(out_dir, f"{safe_sid}.funes.jsonl")
                with open(out_file, "w", encoding="utf-8") as wf:
                    for t in turns_out:
                        wf.write(json.dumps(t, ensure_ascii=False) + "\n")
                exported_sessions += 1
                exported_turns += len(turns_out)

    print(f"Exported {exported_sessions} sessions ({exported_turns} turns) -> {out_dir}")


if __name__ == "__main__":
    main()
