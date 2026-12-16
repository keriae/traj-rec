# Evaluation Datasets

`traj-rec` is evaluated on the complete [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval) benchmark (**6 subsets, 676 questions, 3 languages, 357,307 messages**).

Large Parquet trace files are **not** committed to this Git repository. Instead, [manifest.json](manifest.json) pins every dataset source and [download.sh](download.sh) fetches all required files directly from the Hugging Face Hub.

## Subsets

| Subset | Language | Questions | Sessions | Messages | Harnesses | Source |
|---|---|---:|---:|---:|---|---|
| `funes-memory` | EN | 240 | 139 | 38,703 | Claude Code, Codex, pi | [`huggingface/funes-memory`](https://huggingface.co/datasets/huggingface/funes-memory) |
| `sharegpt-en` | EN | 100 | 2,000 | 6,738 | ShareGPT (parallel) | [`shareAI/ShareGPT-Chinese-English-90k`](https://huggingface.co/datasets/shareAI/ShareGPT-Chinese-English-90k) |
| `sharegpt-zh` | ZH | 100 | 2,000 | 6,738 | ShareGPT (parallel) | [`shareAI/ShareGPT-Chinese-English-90k`](https://huggingface.co/datasets/shareAI/ShareGPT-Chinese-English-90k) |
| `swe-chat-zh` | ZH | 100 | 635 | 104,646 | Claude Code, OpenCode, Cursor, Codex, pi | [`SALT-NLP/SWE-chat`](https://huggingface.co/datasets/SALT-NLP/SWE-chat) + [`woxQAQ/pi-web`](https://huggingface.co/datasets/woxQAQ/pi-web) |
| `swe-chat-pt` | PT | 36 | 153 | 39,414 | Claude Code, Gemini CLI | [`SALT-NLP/SWE-chat`](https://huggingface.co/datasets/SALT-NLP/SWE-chat) |
| `thomasmustier-pi-sessions` | EN | 100 | 715 | 161,068 | pi (16 repos) | [`thomasmustier/*-sessions`](https://huggingface.co/thomasmustier) |

## Downloading

```bash
# Download recall-eval + external referenced Parquet files into ./data/recall-eval
./data/download.sh ./data/recall-eval

# Optionally use a Hugging Face mirror:
HF_ENDPOINT=https://hf-mirror.com ./data/download.sh ./data/recall-eval
```

## Licenses & Citation

- Questions, session lists, and `score.py`: Apache-2.0 (`huggingface/recall-eval`).
- `swe-chat/traces.parquet`: ODC-BY 1.0 (`SALT-NLP/SWE-chat`, Baumann et al., COLM 2026, arXiv:2604.20779).
- `woxQAQ/pi-web` and `thomasmustier/*-sessions`: MIT.
