#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-./data/recall-eval}"
mkdir -p "$OUT_DIR"

python3 - "$OUT_DIR" <<'EOF'
import json, os, sys
from huggingface_hub import snapshot_download, hf_hub_download

out_dir = sys.argv[1]
print(f"Downloading huggingface/recall-eval into {out_dir} ...")
snapshot_download(repo_id="huggingface/recall-eval", repo_type="dataset", local_dir=out_dir)

ext = set()
for rel in ["swe-chat/sessions-zh.jsonl", "thomasmustier-pi-sessions/sessions.jsonl"]:
    p = os.path.join(out_dir, rel)
    if not os.path.exists(p):
        continue
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["repo"] != "huggingface/recall-eval":
                ext.add((row["repo"], row["revision"], row["path"]))

print(f"Caching {len(ext)} external referenced Parquet files ...")
for repo, rev, path in sorted(ext):
    local = hf_hub_download(repo, path, revision=rev, repo_type="dataset")
    print(f"  cached {repo}@{rev[:8]}:{path} -> {local}")
print("All datasets ready.")
EOF
