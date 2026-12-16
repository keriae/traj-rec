#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures (Figs. 2-7) with a unified colorblind-safe academic palette.

Unified Paper Color Theme (identical to figures/fig1_architecture.svg):
  - Accent (#C83E2B / #FDF2F0): Exclusively Ours / core innovation / optimal highlights
  - Primary (#2A6F72 / #EEF6F6): GPT-6.2 full, Exact Vec / Raw L1 Vec, funes-mem (EN), Reader B, Teal Heatmap
  - Secondary (#3B6EA5 / #EEF4FA): Qwen3 (no-ctx), FTS5 BM25, LOSO Hybrid, swe-zh (ZH), Reader A, Rank-1 Error
  - Tertiary (#B8832D / #FBF6EC): DS-v4.1 nt, Binary Conf, Frame Load, User-Role Echo
  - Neutrals (#1F2937, #5A6577, #8D99AE, #CBD5E0, #F8FAFC): Baselines, axes, grids, uncertainty bands
"""
import json
import os
import random
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np

# ---------- Publication Style ----------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Nimbus Sans", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "grid.color": "#CBD5E0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42,
})

# ---------- Unified Colorblind-Safe Palette ----------
C_ACCENT = "#C83E2B"
C_ACCENT_SOFT = "#FDF2F0"
C_PRIMARY = "#2A6F72"
C_PRIMARY_SOFT = "#EEF6F6"
C_SECONDARY = "#3B6EA5"
C_TERTIARY = "#B8832D"
C_BASE_DARK = "#5A6577"
C_BASE_MID = "#8D99AE"
C_BASE_LIGHT = "#CBD5E0"
C_INK = "#1F2937"

TEAL_CMAP = LinearSegmentedColormap.from_list(
    "tois_teal",
    ["#F8FAFC", "#E3F1F1", "#8ABDC0", "#2A6F72", "#163F42"],
)

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, name):
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    png_path = os.path.join("/tmp/paper_pages", f"{name}.png")
    os.makedirs("/tmp/paper_pages", exist_ok=True)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pdf_path} & {png_path}")


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(color="#475569", labelcolor=C_INK)


def bootstrap_ci_half(vals, n_boot=4000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    m = statistics.mean(vals)
    return max(0.0, m - means[int(0.025 * n_boot)]), max(0.0, means[int(0.975 * n_boot)] - m)


# =====================================================================
# FIG 2: Controlled 6-Subset MRR + Pooled (N=676) with 95% Bootstrap CIs
# =====================================================================
def make_fig2(master):
    r4 = load_json("eval/results/r3_tois/tois_verified_r4.json")
    sys_r4 = r4["systems"]
    DATA = os.environ.get("RECALL_EVAL_DATA", "/tmp/traj-rec-r3/recall-eval")
    REV = "eval/results/r1_revisions"
    PRE = "eval/results/r1_revisions/pre_normalized"
    R2 = "eval/results/r2_tois"
    R3 = "eval/results/r3_tois"
    FUNES = "eval/results/funes_v114_official"
    subs_info = [
        ("funes-memory", "funes-memory/questions.jsonl", "FM\n(240)"),
        ("sharegpt-en", "sharegpt/questions-en.jsonl", "SG-EN\n(100)"),
        ("sharegpt-zh", "sharegpt/questions-zh.jsonl", "SG-ZH\n(100)"),
        ("swe-chat-zh", "swe-chat/questions-zh.jsonl", "SW-ZH\n(100)"),
        ("swe-chat-pt", "swe-chat/questions-pt.jsonl", "SW-PT\n(36)"),
        ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl", "PI\n(100)"),
    ]

    def rr_of(hits, gold):
        for i, h in enumerate((hits or [])[:8]):
            if any((x["session_id"], x["message"]) in gold for x in h):
                return 1.0 / (i + 1)
        return 0.0

    pooled_rrs = {k: [] for k in ["funes", "hyb", "qctx", "qasym", "ds41", "gpt62"]}
    g82_by_sub = {sid: [] for sid, _, _ in subs_info}
    g82_pooled = []
    for sid, qrel, _ in subs_info:
        qs = [json.loads(l) for l in open(f"{DATA}/{qrel}", encoding="utf-8") if l.strip()]
        maps = {
            "funes": {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"{FUNES}/{sid}.jsonl")},
            "hyb": {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"{REV}/{sid}__hybrid_pre.jsonl")},
            "qctx": {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"{PRE}/{sid}__hybrid-qwen3-rerank__pre.jsonl")},
            "qasym": {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"{R3}/{sid}__qwen3_asym_pre.jsonl")},
            "ds41": {json.loads(l)["id"]: json.loads(l)["fast_hits"] for l in open(f"{REV}/{sid}__paired_adaptive.jsonl")},
            "gpt62": {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"{PRE}/{sid}__hybrid-gpt62sol-full__pre.jsonl")},
        }
        gp = {json.loads(l)["id"]: json.loads(l) for l in open(f"{R2}/{sid}__ds41nt_graded_qpp.jsonl")}
        for q in qs:
            gold = {(g["session_id"], g["message"]) for g in q["gold"]}
            for k in pooled_rrs:
                pooled_rrs[k].append(rr_of(maps[k][q["id"]], gold))
            g_rec = gp[q["id"]]
            conf = float(g_rec.get("conf_score", 0.0))
            v = rr_of(maps["gpt62"][q["id"]], gold) if conf <= 0.82 else rr_of(g_rec["hits"], gold)
            g82_by_sub[sid].append(v)
            g82_pooled.append(v)

    g82_sub_mrr = {sid: statistics.mean(v) for sid, v in g82_by_sub.items()}
    pooled_rrs["g82"] = g82_pooled
    ci_map = {k: bootstrap_ci_half(v) for k, v in pooled_rrs.items()}

    series = [
        ("funes v1.14.0 (base)", C_BASE_DARK, None, "funes",
         [sys_r4["funes-official"]["per_sub"][s]["mrr"] for s, _, _ in subs_info] + [sys_r4["funes-official"]["pooled"]["mrr"]]),
        ("Hybrid (pre)", C_BASE_LIGHT, None, "hyb",
         [sys_r4["hybrid-pre"]["per_sub"][s]["mrr"] for s, _, _ in subs_info] + [sys_r4["hybrid-pre"]["pooled"]["mrr"]]),
        ("Qwen3 (+ctx)", C_BASE_MID, "///", "qctx",
         [sys_r4["qwen3-ctx-pre"]["per_sub"][s]["mrr"] for s, _, _ in subs_info] + [sys_r4["qwen3-ctx-pre"]["pooled"]["mrr"]]),
        ("Qwen3 (asym)", C_SECONDARY, None, "qasym",
         [sys_r4["qwen3-asym-pre"]["per_sub"][s]["mrr"] for s, _, _ in subs_info] + [sys_r4["qwen3-asym-pre"]["pooled"]["mrr"]]),
        ("DS-v4.1 nt (1q)", C_TERTIARY, None, "ds41",
         [sys_r4["ds41-nt-bin"]["per_sub"][s]["mrr"] for s, _, _ in subs_info] + [sys_r4["ds41-nt-bin"]["pooled"]["mrr"]]),
        ("Graded τ=0.82 (Ours)", C_ACCENT, None, "g82",
         [g82_sub_mrr[s] for s, _, _ in subs_info] + [statistics.mean(g82_pooled)]),
        ("GPT-6.2 full (Ours)", C_PRIMARY, None, "gpt62",
         [sys_r4["gpt62-full-pre"]["per_sub"][s]["mrr"] for s, _, _ in subs_info] + [sys_r4["gpt62-full-pre"]["pooled"]["mrr"]]),
    ]
    labels = [lbl for _, _, lbl in subs_info] + ["Pooled\n(676 ±CI)"]
    x = np.arange(len(labels))
    n_s = len(series)
    w = 0.116

    fig, ax = plt.subplots(figsize=(5.60, 2.52), constrained_layout=True)
    for idx, (name, color, hatch, ck, vals) in enumerate(series):
        offset = (idx - (n_s - 1) / 2.0) * w
        edge = "#FFFFFF" if hatch is None else "#475569"
        bars = ax.bar(x + offset, vals, width=w * 0.89, label=name, color=color,
                      edgecolor=edge, linewidth=0.35, hatch=hatch, zorder=3)
        lo_e, hi_e = ci_map[ck]
        ax.errorbar(6 + offset, vals[-1], yerr=[[lo_e], [hi_e]], fmt="none",
                    ecolor=C_INK, elinewidth=0.75, capsize=1.6, zorder=4)
        if idx in (0, 5, 6):
            for bi, b in enumerate(bars):
                h = b.get_height()
                if bi == len(labels) - 1 or idx in (0, 6) or (idx == 5 and bi == 5):
                    extra = hi_e + 0.015 if bi == len(labels) - 1 else 0.014
                    ax.text(b.get_x() + b.get_width() / 2.0, h + extra, f"{h:.2f}",
                            ha="center", va="bottom", fontsize=5.6, rotation=90,
                            color=C_ACCENT if idx == 5 else (C_PRIMARY if idx == 6 else C_BASE_DARK),
                            fontweight="bold" if idx >= 5 else "normal")

    # Clean callout inside upper margin above Pooled column; left spine cleanly capped at 1.0
    ax.annotate("+0.338 pooled MRR", xy=(6.06, 1.185), xytext=(6.06, 1.185),
                fontsize=5.4, fontweight="bold", color=C_ACCENT, ha="center", va="center",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc=C_ACCENT_SOFT, ec=C_ACCENT, lw=0.65))

    ax.axvline(5.5, color="#94A3B8", linestyle=":", linewidth=0.95, zorder=2)
    ax.axvspan(5.5, 6.62, color="#F8FAFC", zorder=0)
    ax.set_ylabel("MRR (strict pre) ↑")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.6)
    ax.set_xlim(-0.55, 6.62)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.spines["left"].set_bounds(0, 1.0)
    ax.yaxis.grid(True, zorder=1)
    clean_axes(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4,
              frameon=False, columnspacing=0.85, handletextpad=0.35,
              labelspacing=0.30, borderpad=0.0)
    save_fig(fig, "fig2_main_mrr")


# =====================================================================
# FIG 3 (display Fig 4): (a) Echo Bias  (b) Per-Kind MRR Heatmap
# =====================================================================
def make_fig3():
    r4 = load_json("eval/results/r3_tois/tois_verified_r4.json")
    echo = load_json("eval/results/r1_revisions/echo_bias_audit.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.60, 2.40),
                                   gridspec_kw={"width_ratios": [0.98, 1.44]},
                                   constrained_layout=True)

    groups = ["Inv/Verd\n(321)", "Decis.\n(155)", "SGPT\n(200)", "All\n(676)"]
    bg = echo["by_group"]
    same_echo = [
        round(100.0 * bg["agent: inv/verdict"]["echo_rate"], 1),
        round(100.0 * bg["agent: decision"]["echo_rate"], 1),
        round(100.0 * bg["sharegpt (chat)"]["echo_rate"], 1),
        round(100.0 * echo["total"]["echo_before_gold"] / echo["total"]["n"], 1),
    ]
    user_echo = [
        round(100.0 * bg["agent: inv/verdict"]["user_echo_rate"], 1),
        round(100.0 * bg["agent: decision"]["user_echo_rate"], 1),
        round(100.0 * bg["sharegpt (chat)"]["user_echo_rate"], 1),
        round(100.0 * echo["total"]["user_echo_before_gold"] / echo["total"]["n"], 1),
    ]
    rr_loss = [
        -bg["agent: inv/verdict"]["avg_rr_loss"],
        -bg["agent: decision"]["avg_rr_loss"],
        -bg["sharegpt (chat)"]["avg_rr_loss"],
        -echo["total"]["avg_rr_loss"],
    ]
    xg = np.arange(len(groups))
    bw = 0.35
    ax1.bar(xg - bw / 2, same_echo, bw, label="Same-Session", color=C_ACCENT, alpha=0.90, edgecolor="white", lw=0.4, zorder=3)
    ax1.bar(xg + bw / 2, user_echo, bw, label="User-Role", color=C_TERTIARY, alpha=0.88, edgecolor="white", lw=0.4, hatch="///", zorder=3)
    for bi, loss in enumerate(rr_loss):
        ax1.text(xg[bi], max(same_echo[bi], user_echo[bi]) + 2.2, f"−{abs(loss):.3f}",
                 ha="center", va="bottom", fontsize=5.6, color=C_ACCENT, fontweight="bold")
    ax1.text(0.03, 0.69, "Red labels:\navg. hoMRR loss", transform=ax1.transAxes,
             fontsize=5.2, color=C_ACCENT, style="italic", va="top", linespacing=1.15)
    ax1.set_title("(a) Primary Inversion & Echo", loc="left", pad=6)
    ax1.set_ylabel("Affected Queries (%) ↓")
    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups, fontsize=6.4)
    ax1.set_ylim(0, 82)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.yaxis.grid(True, zorder=1)
    clean_axes(ax1)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.96), ncol=1, fontsize=5.7,
               frameon=False, handlelength=1.0, handletextpad=0.40,
               labelspacing=0.28, borderpad=0.1)

    kind_keys = ["decision", "investigation", "verdict", "opening", "follow-up", "correction"]
    kinds = ["Decis.\n(155)", "Invest.\n(214)", "Verd.\n(107)", "Open.\n(60)", "Follow\n(94)", "Corr.\n(46)"]
    sys_labels = [
        "funes v1.14.0",
        "Qwen3 (+ctx)",
        "Qwen3 (no-ctx)",
        "Qwen3 (asym)",
        "DS-v4.1 nt",
        "Graded τ=0.82",
        "GPT-6.2 full",
    ]
    def kind_row(sys_key):
        return [r4["systems"][sys_key]["by_kind"][k]["mrr"] for k in kind_keys]
    mat = np.array([
        kind_row("funes-official"),
        kind_row("qwen3-ctx-pre"),
        kind_row("qwen3-noctx-pre"),
        kind_row("qwen3-asym-pre"),
        kind_row("ds41-nt-bin"),
        kind_row("adap-grd-tau82"),
        kind_row("gpt62-full-pre"),
    ])
    im = ax2.imshow(mat, cmap=TEAL_CMAP, vmin=0.48, vmax=1.01, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_c = "#FFFFFF" if v >= 0.81 else C_INK
            ax2.text(j, i, f"{v:.3f}", ha="center", va="center",
                     fontsize=5.4, color=txt_c, fontweight="bold" if i >= 5 else "normal")
    ax2.set_title("(b) Per-Kind MRR ↑", loc="left", pad=6)
    ax2.set_xticks(np.arange(len(kinds)))
    ax2.set_xticklabels(kinds, fontsize=6.3)
    ax2.set_yticks(np.arange(len(sys_labels)))
    ax2.set_yticklabels(sys_labels, fontsize=6.1)
    for tick_i in (5, 6):
        ax2.get_yticklabels()[tick_i].set_fontweight("bold")
        ax2.get_yticklabels()[tick_i].set_color(C_ACCENT if tick_i == 5 else C_PRIMARY)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.025)
    cbar.set_label("MRR ↑", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.1)

    save_fig(fig, "fig3_kind_and_echo")


# =====================================================================
# FIG 4 (display Fig 5): 3-Panel Sensitivity Suite
# =====================================================================
def make_fig4(master):
    mrl = master["mrl_strict_pre"]
    pool = master["pool_strict_pre"]
    r23 = load_json("eval/results/r2_tois/r2_stage23.json")["expC_quota_and_fwd"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(5.62, 2.22), constrained_layout=True)

    # (a) MRL Prefix Dim d
    dims = ["0", "64", "128", "256", "512"]
    xd = np.arange(len(dims))
    fm_mrr = [mrl["funes-memory"][d]["mrr"] for d in dims]
    sz_mrr = [mrl["swe-chat-zh"][d]["mrr"] for d in dims]
    ax1.plot(xd, fm_mrr, "-o", color=C_PRIMARY, markersize=4.0, linewidth=1.5, label="FM (EN)")
    ax1.plot(xd, sz_mrr, "--s", color=C_SECONDARY, markersize=3.8, linewidth=1.5, label="SW-ZH (ZH)")
    ax1.axvline(2, color=C_ACCENT, linestyle=":", linewidth=1.15)
    ax1.text(2.14, 0.485, "128d\n(32×)", fontsize=6.0, color=C_ACCENT, fontweight="bold")
    ax1.set_title("(a) MRL Dim $d$", loc="left")
    ax1.set_xlabel("Prefix Dim $d$")
    ax1.set_ylabel("Stage-1 MRR ↑")
    ax1.set_xticks(xd)
    ax1.set_xticklabels(dims)
    ax1.set_xlim(-0.25, 4.35)
    ax1.set_ylim(0.30, 0.62)
    ax1.grid(True)
    clean_axes(ax1)
    ax1.legend(loc="lower right", bbox_to_anchor=(1.01, 0.01), fontsize=5.4,
               frameon=False, handlelength=1.0, handletextpad=0.35,
               labelspacing=0.28, borderpad=0.1)

    # (b) Pool Depth M (explicitly labeled funes-mem, strictly monotonic reading-order s-nDCG)
    ms = [16, 24, 32, 40, 50]
    p_mrr = [pool[str(m)]["mrr"] for m in ms]
    p_ho = [pool[str(m)]["ho_mrr"] for m in ms]
    # Compute exact strictly monotonic reading-order s-nDCG directly from archived strict-pre JSONLs
    import sys as _sys
    if "eval" not in _sys.path:
        _sys.path.insert(0, "eval")
    from tois_r3_verify import score_hits_single as _score_single
    fm_qs = [json.loads(l) for l in open(os.path.join(os.environ.get("RECALL_EVAL_DATA", "/tmp/traj-rec-r3/recall-eval"), "funes-memory/questions.jsonl"), encoding="utf-8") if l.strip()]
    p_sndcg = []
    for m in ms:
        hm = {json.loads(l)["id"]: json.loads(l)["hits"] for l in open(f"eval/results/r1_revisions/pre_normalized/ablations/funes-memory__pool_M{m}.jsonl", encoding="utf-8") if l.strip()}
        vals = [_score_single(hm[q["id"]], {(g["session_id"], g["message"]) for g in q["gold"]})["stream_ndcg"] for q in fm_qs]
        p_sndcg.append(sum(vals) / len(vals))
    ax2.plot(ms, p_mrr, "-o", color=C_PRIMARY, markersize=4.0, linewidth=1.6, label="MRR")
    ax2.plot(ms, p_ho, "--^", color=C_ACCENT, markersize=4.0, linewidth=1.45, label="hoMRR")
    ax2.plot(ms, p_sndcg, ":s", color=C_SECONDARY, markersize=3.6, linewidth=1.35, label="s-nDCG")
    ax2.set_title("(b) Pool $M$ (FM)", loc="left")
    ax2.set_xlabel("Pool Size $M$")
    ax2.set_ylabel("Score ↑")
    ax2.set_xticks(ms)
    ax2.set_ylim(0.45, 0.80)
    ax2.grid(True)
    clean_axes(ax2)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.42), fontsize=5.5,
               frameon=False, handlelength=1.2, handletextpad=0.40,
               labelspacing=0.28, borderpad=0.1)

    # (c) Hard Session Quota C_s vs Forward-Only
    cs_list = [2, 3, 4, 6, 0]
    fm_u = [r23["funes-memory"][f"ds41_Cs{c}"]["avg_u_m"] for c in cs_list]
    fm_q_mrr = [r23["funes-memory"][f"ds41_Cs{c}"]["mrr"] for c in cs_list]
    sz_u = [r23["swe-chat-zh"][f"ds41_Cs{c}"]["avg_u_m"] for c in cs_list]
    sz_q_mrr = [r23["swe-chat-zh"][f"ds41_Cs{c}"]["mrr"] for c in cs_list]
    ax3.plot(fm_u, fm_q_mrr, "-o", color=C_PRIMARY, markersize=3.6, linewidth=1.35, alpha=0.82, label="FM ($C_s$)")
    ax3.plot(sz_u, sz_q_mrr, "--s", color=C_SECONDARY, markersize=3.6, linewidth=1.35, alpha=0.88, label="SW-ZH ($C_s$)")
    fm_fwd = r23["funes-memory"]["ds41_fwdOnly_Cs0"]
    sz_fwd = r23["swe-chat-zh"]["ds41_fwdOnly_Cs0"]
    ax3.scatter([fm_fwd["avg_u_m"], sz_fwd["avg_u_m"]], [fm_fwd["mrr"], sz_fwd["mrr"]],
                marker="*", s=96, color=C_ACCENT, edgecolor="white", linewidth=0.45, zorder=5,
                label="Fwd-Only ($\\alpha_{\\mathrm{bwd}}{=}0$)")
    ax3.annotate("$C_s{=}\\infty$", (fm_u[-1], fm_q_mrr[-1]), xytext=(-1, -13), textcoords="offset points", fontsize=5.3, color=C_PRIMARY)
    ax3.annotate("$C_s{=}2$", (fm_u[0], fm_q_mrr[0]), xytext=(-8, 5), textcoords="offset points", fontsize=5.3, color=C_PRIMARY)
    ax3.annotate("$C_s{=}2$", (sz_u[0], sz_q_mrr[0]), xytext=(-10, -10), textcoords="offset points", fontsize=5.3, color=C_SECONDARY)
    ax3.annotate("+0.027", (fm_fwd["avg_u_m"], fm_fwd["mrr"]), xytext=(6, 2), textcoords="offset points",
                 fontsize=5.8, color=C_ACCENT, fontweight="bold")
    ax3.annotate("parity", (sz_fwd["avg_u_m"], sz_fwd["mrr"]), xytext=(5, 4), textcoords="offset points",
                 fontsize=5.0, color=C_ACCENT, style="italic")
    ax3.set_title("(c) Quota vs. Fwd", loc="left")
    ax3.set_xlabel("Unique Sessions $U_{40}$ ↑")
    ax3.set_ylabel("MRR ↑")
    ax3.set_ylim(0.54, 1.00)
    ax3.set_xlim(8.5, 24.0)
    ax3.grid(True)
    clean_axes(ax3)
    ax3.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=5.2,
               frameon=False, handlelength=1.05, handletextpad=0.35,
               labelspacing=0.26, borderpad=0.1)

    save_fig(fig, "fig4_sensitivity_suite")


# =====================================================================
# FIG 5 (display Fig 6): (a) Escalation Frontier + True Online Points  (b) Error AUROC
# =====================================================================
def make_fig5():
    he = load_json("eval/results/r2_tois/hybrid_escalation_eval.json")
    fast_mrr = he["calibration"]["fast_mrr"]
    deep_mrr = he["calibration"]["deep_mrr"]
    sweep = he["budget_sweep"]
    bkeys = ["36 (5.3%)", "68 (10.1%)", "81 (12.0%)", "101 (14.9%)", "115 (17.0%)", "135 (20.0%)", "169 (25.0%)"]
    ks = [36, 68, 81, 101, 115, 135, 169]
    xs = [0.0] + [sweep[k]["rate"] * 100.0 for k in bkeys]

    def curve(mname):
        return [fast_mrr] + [sweep[k]["methods"][mname]["mrr"] for k in bkeys]

    DATA = os.environ.get("RECALL_EVAL_DATA", "/tmp/traj-rec-r3/recall-eval")
    PRE = "eval/results/r1_revisions/pre_normalized"
    R2 = "eval/results/r2_tois"
    subs = [
        ("funes-memory", "funes-memory/questions.jsonl"),
        ("sharegpt-en", "sharegpt/questions-en.jsonl"),
        ("sharegpt-zh", "sharegpt/questions-zh.jsonl"),
        ("swe-chat-zh", "swe-chat/questions-zh.jsonl"),
        ("swe-chat-pt", "swe-chat/questions-pt.jsonl"),
        ("thomasmustier-pi-sessions", "thomasmustier-pi-sessions/questions.jsonl"),
    ]
    def rr_of(hits, gold):
        for i, h in enumerate((hits or [])[:8]):
            if any((x["session_id"], x["message"]) in gold for x in h):
                return 1.0 / (i + 1)
        return 0.0
    frrs, drrs = [], []
    for sid, qrel in subs:
        qs = [json.loads(l) for l in open(f"{DATA}/{qrel}", encoding="utf-8") if l.strip()]
        gp = {json.loads(l)["id"]: json.loads(l) for l in open(f"{R2}/{sid}__ds41nt_graded_qpp.jsonl")}
        fp = {json.loads(l)["id"]: json.loads(l) for l in open(f"{PRE}/{sid}__hybrid-gpt62sol-full__pre.jsonl")}
        for q in qs:
            gold = {(g["session_id"], g["message"]) for g in q["gold"]}
            frrs.append(rr_of(gp[q["id"]]["hits"], gold))
            drrs.append(rr_of(fp[q["id"]]["hits"], gold))
    rng = random.Random(42)
    rand_lo, rand_hi = [fast_mrr], [fast_mrr]
    n_q = len(frrs)
    for k in ks:
        draws = sorted(
            sum(drrs[i] if i in sel else frrs[i] for i in range(n_q)) / n_q
            for sel in (set(rng.sample(range(n_q), k)) for _ in range(400))
        )
        rand_lo.append(draws[int(0.025 * len(draws))])
        rand_hi.append(draws[int(0.975 * len(draws))])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.62, 2.48),
                                   gridspec_kw={"width_ratios": [1.34, 1.0]},
                                   constrained_layout=True)

    # Panel (a)
    ax1.axhline(deep_mrr, color=C_PRIMARY, linestyle=":", linewidth=1.15)
    ax1.plot(xs, curve("oracle"), "--", color="#94A3B8", linewidth=1.1)
    ax1.text(25.1, deep_mrr + 0.0010, "100% GPT-6.2", ha="right", va="bottom",
             fontsize=5.2, color=C_PRIMARY, fontweight="bold")
    ax1.text(25.1, curve("oracle")[-1] + 0.0009, "Oracle", ha="right", va="bottom",
             fontsize=5.2, color="#64748B", fontweight="bold")
    ax1.fill_between(xs, rand_lo, rand_hi, color=C_BASE_LIGHT, alpha=0.45, zorder=1)
    ax1.plot(xs, curve("graded_verbalized"), "-o", color=C_ACCENT, markersize=3.8, linewidth=1.9, zorder=5, label="Graded (Ours)")
    sup_key = "hybrid_5fold_comp5" if "hybrid_5fold_comp5" in sweep[bkeys[0]]["methods"] else "hybrid_5fold_cal"
    ax1.plot(xs, curve(sup_key), "-s", color=C_SECONDARY, markersize=3.2, linewidth=1.30, zorder=4, label="5F Sup. (Full)")
    if "raw_vec_std8" in sweep[bkeys[0]]["methods"]:
        ax1.plot(xs, curve("raw_vec_std8"), "-.d", color=C_PRIMARY, markersize=2.8, linewidth=1.2, label="Raw Vec $\\sigma_8$")
    ax1.plot(xs, curve("binary_verbalized"), "--^", color=C_TERTIARY, markersize=3.2, linewidth=1.15, label="Binary (pure)")
    ax1.plot(xs, curve("wig"), ":", color=C_BASE_MID, linewidth=1.2, label="Post-RRF WIG")
    ax1.plot(xs, curve("random"), "-", color="#94A3B8", linewidth=1.0, label="Random (±CI)")
    # Highlight TRUE online scalar thresholds tau_c=0.80 (12.0%, 0.9125) and tau_c=0.82 (17.0%, 0.9236)
    ax1.scatter([11.98, 17.01], [0.9125, 0.9236], marker="*", s=82, color=C_ACCENT,
                edgecolor=C_INK, linewidth=0.55, zorder=6)

    ax1.annotate("Online τ=0.82\n17.0%: 0.924",
                 xy=(17.01, 0.9236), xytext=(14.5, 0.9315),
                 fontsize=5.4, color=C_ACCENT, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc=C_ACCENT_SOFT, ec=C_ACCENT, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.85))
    ax1.annotate("τ=0.80\n(12.0%)",
                 xy=(11.98, 0.9125), xytext=(15.2, 0.9065),
                 fontsize=5.0, color=C_ACCENT, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.75))

    ax1.set_title("(a) Escalation Frontier", loc="left", pad=6)
    ax1.set_xlabel("Frontier Budget (% Queries) ↓")
    ax1.set_ylabel("Pooled MRR (pre) ↑")
    ax1.set_xlim(-0.5, 26.2)
    ax1.set_ylim(0.876, 0.970)
    ax1.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96])
    ax1.grid(True)
    clean_axes(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), fontsize=5.2, ncol=3,
               frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
               columnspacing=0.55, handlelength=1.45,
               handletextpad=0.35, labelspacing=0.24, borderpad=0.15)

    # Panel (b)
    disc = he["discrimination"]
    m_order = [
        ("entropy", "Post-RRF $H_8$"),
        ("wig", "Post-RRF WIG"),
        ("s12_top1_rank", "S1/S2 Rank"),
        ("binary_verbalized", "Binary Conf"),
        ("s2_qwen_top1", "Qwen3 Top-1 (S2)"),
        ("raw_bm25_wig", "Raw BM25 WIG"),
        ("raw_vec_std8", "Raw Vec $\\sigma_8$"),
        ("hybrid_loso_full20", "LOSO Full-20f"),
        ("hybrid_5fold_full20", "5F Full-20f"),
        ("hybrid_5fold_gbdt20", "5F GBDT-20f"),
        ("graded_verbalized", "Graded (0-train)"),
        ("graded_dequant_oof", "Graded+QPP (0-tr)"),
    ]
    m_order = [(k, lbl) for k, lbl in m_order if k in disc]
    y = np.arange(len(m_order))
    r1_auc = [disc[k]["auroc_r1"] for k, _ in m_order]
    m8_auc = [disc[k]["auroc_m8"] for k, _ in m_order]
    h = 0.36
    for i in range(len(m_order)):
        a_val = 0.95 if i >= len(m_order) - 2 else 0.45
        ax2.barh(y[i] + h / 2, r1_auc[i], h, color=C_SECONDARY, alpha=a_val, edgecolor="white", lw=0.3, zorder=3)
        ax2.barh(y[i] - h / 2, m8_auc[i], h, color=C_ACCENT, alpha=a_val, edgecolor="white", lw=0.3, hatch="///", zorder=3)
    handles = [
        Patch(facecolor=C_SECONDARY, edgecolor="white", label="Rank-1 Error"),
        Patch(facecolor=C_ACCENT, edgecolor="white", hatch="///", label="Miss@8 Error"),
    ]
    ax2.axvline(0.5, color="#94A3B8", linestyle=":", linewidth=0.85)
    for idx in (len(m_order) - 2, len(m_order) - 1):
        ax2.text(r1_auc[idx] + 0.012, y[idx] + h / 2, f"{r1_auc[idx]:.3f}", va="center",
                 fontsize=5.1, color=C_SECONDARY, fontweight="bold")
        ax2.text(m8_auc[idx] + 0.012, y[idx] - h / 2, f"{m8_auc[idx]:.3f}", va="center",
                 fontsize=5.1, color=C_ACCENT, fontweight="bold")
    ax2.set_title("(b) Error AUROC", loc="left", pad=6)
    ax2.set_xlabel("AUROC (N=676) ↑")
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in m_order], fontsize=5.6)
    for ti in (-2, -1):
        ax2.get_yticklabels()[ti].set_fontweight("bold")
        ax2.get_yticklabels()[ti].set_color(C_ACCENT)
    ax2.set_xlim(0.45, 1.09)
    ax2.xaxis.grid(True, zorder=1)
    clean_axes(ax2)
    ax2.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.98, 0.02),
               ncol=1, fontsize=5.7, frameon=False, handlelength=1.0,
               handletextpad=0.45, labelspacing=0.30, borderpad=0.1)

    save_fig(fig, "fig5_escalation_frontier")


# =====================================================================
# FIG 6 (display Fig 7): (a) Grounded QA (0-100% scale)  (b) Strict-pre Rank Cliff
# =====================================================================
def make_fig6():
    qa = load_json("eval/results/r3_tois/downstream_qa_v3_strict_pre.json")
    m2 = load_json("eval/results/r4_tois/downstream_qa_m2_audit.json")
    s_qa = qa["summary"]
    recs = qa["records"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.60, 2.48),
                                   gridspec_kw={"width_ratios": [1.34, 1.06]},
                                   constrained_layout=True)

    ret_keys = [
        ("funes_v1_14", "funes"),
        ("traj_qwen3_asym_pre", "Qwen3\nasym"),
        ("traj_ds41_nt_grd_pre", "DS-v4.1\nnt"),
        ("traj_live_graded_tau82_pre", "Live Grd.\nτ=.82"),
        ("traj_gpt62_full_pre", "GPT-6.2\nfull"),
    ]
    ra_d = s_qa["readers"]["deepseek-v4.1-flash"]["by_retriever"]
    rb_d = s_qa["readers"]["gpt-6.1-sol"]["by_retriever"]
    ex_d = m2["extra_headline_retrievers"]

    def get_stat(rd, k):
        src = ra_d if rd == "deepseek-v4.1-flash" else rb_d
        if k in src:
            return src[k]["strict_acc"], src[k]["avg_ctx_chars"]
        return ex_d[k][rd]["strict_acc"], ex_d[k][rd]["avg_ctx_chars"]

    rets = [f"{lbl}\n({get_stat('deepseek-v4.1-flash', k)[1]/1000:.1f}k)" for k, lbl in ret_keys]
    ra = np.array([100.0 * get_stat("deepseek-v4.1-flash", k)[0] for k, _ in ret_keys])
    rb = np.array([100.0 * get_stat("gpt-6.1-sol", k)[0] for k, _ in ret_keys])

    def wilson_err(p_pct, n):
        p = p_pct / 100.0
        z = 1.96
        den = 1 + z * z / n
        ctr = (p + z * z / (2 * n)) / den
        half = (z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / den
        return max(0.0, p_pct - 100.0 * (ctr - half)), max(0.0, 100.0 * (ctr + half) - p_pct)

    def ret_ci(reader, rkey):
        src = ra_d if reader == "deepseek-v4.1-flash" else rb_d
        if rkey in src:
            vals = [100.0 if r["score"] == 2 else 0.0 for r in recs if r["reader"] == reader and r["retriever"] == rkey]
            return bootstrap_ci_half(vals, n_boot=4000, seed=42)
        return wilson_err(100.0 * ex_d[rkey][reader]["strict_acc"], ex_d[rkey][reader]["n"])

    ra_lo, ra_hi = zip(*(ret_ci("deepseek-v4.1-flash", k) for k, _ in ret_keys))
    rb_lo, rb_hi = zip(*(ret_ci("gpt-6.1-sol", k) for k, _ in ret_keys))
    ra_lo, ra_hi = np.array(ra_lo), np.array(ra_hi)
    rb_lo, rb_hi = np.array(rb_lo), np.array(rb_hi)

    x = np.arange(len(rets))
    w = 0.35
    b1 = ax1.bar(x - w / 2, ra, w, yerr=[ra_lo, ra_hi], capsize=2.0, error_kw={"lw": 0.75, "color": C_INK},
                 color=C_SECONDARY, alpha=0.90, edgecolor="white", lw=0.4, label="Reader A: DS-v4.1", zorder=3)
    b2 = ax1.bar(x + w / 2, rb, w, yerr=[rb_lo, rb_hi], capsize=2.0, error_kw={"lw": 0.75, "color": C_INK},
                 color=C_PRIMARY, alpha=0.92, edgecolor="white", lw=0.4, hatch="///", label="Reader B: GPT-6.1", zorder=3)
    lbl_halo = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.90)
    for bi, (bar, val, ehi) in enumerate(zip(b1, ra, ra_hi)):
        dx = -0.06 if bi >= 1 else -0.03
        ax1.text(bar.get_x() + bar.get_width() / 2 + dx, val + ehi + 1.8, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=5.3, color=C_SECONDARY, bbox=lbl_halo, zorder=4)
    for bi, (bar, val, ehi) in enumerate(zip(b2, rb, rb_hi)):
        dx = 0.06 if bi >= 1 else 0.03
        ax1.text(bar.get_x() + bar.get_width() / 2 + dx, val + ehi + 1.8, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=5.3,
                 color=C_ACCENT if bi >= 3 else C_PRIMARY, fontweight="bold", bbox=lbl_halo, zorder=4)
    y_brk = 112.0
    ax1.plot([0.0, 0.0, 4.0, 4.0], [95.5, y_brk, y_brk, 107.8], color=C_ACCENT, lw=0.85, zorder=5)
    ax1.text(2.0, y_brk + 2.0, f"+{ra[4]-ra[0]:.1f} pp (A) / +{rb[4]-rb[0]:.1f} pp (B)", ha="center", va="bottom",
             fontsize=5.3, color=C_ACCENT, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc=C_ACCENT_SOFT, ec=C_ACCENT, lw=0.55))

    ax1.set_title("(a) Grounded QA (strict pre)", loc="left", pad=6)
    ax1.set_ylabel("Strict Accuracy 2/2 (%) ↑")
    ax1.set_xticks(x)
    ax1.set_xticklabels(rets, fontsize=5.6)
    ax1.set_ylim(0, 125)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.spines["left"].set_bounds(0, 100)
    ax1.yaxis.grid(True, zorder=1)
    clean_axes(ax1)

    # Panel (b): Genuine strict-pre rank-conditioned QA cliff (n=436 / 123 / 41)
    # Panel (b): De-confounded strict-pre mechanism decomposition (in-ctx vs 10k-char truncation vs miss@8)
    dec = m2["in_context_vs_truncation_decomp"]
    bnames = ["hit@1", "rank2_8_in_ctx", "rank2_8_truncated", "miss@8"]
    buckets = [
        f"hit@1\n(n={dec['deepseek-v4.1-flash']['hit@1']['n']})",
        f"R2–8\nin-ctx\n(n={dec['deepseek-v4.1-flash']['rank2_8_in_ctx']['n']})",
        f"R2–8\ntrunc.\n(n={dec['deepseek-v4.1-flash']['rank2_8_truncated']['n']})",
        f"miss@8\n(n={dec['deepseek-v4.1-flash']['miss@8']['n']})",
    ]
    rba = np.array([100.0 * dec["deepseek-v4.1-flash"][b]["strict_acc"] for b in bnames])
    rbb = np.array([100.0 * dec["gpt-6.1-sol"][b]["strict_acc"] for b in bnames])
    ns = [dec["deepseek-v4.1-flash"][b]["n"] for b in bnames]
    rba_e = list(zip(*(wilson_err(v, n) for v, n in zip(rba, ns))))
    rbb_e = list(zip(*(wilson_err(v, n) for v, n in zip(rbb, ns))))
    xb = np.arange(len(buckets))
    ax2.bar(xb - w / 2, rba, w, yerr=rba_e, capsize=2.0, error_kw={"lw": 0.75, "color": C_INK},
            color=C_SECONDARY, alpha=0.90, edgecolor="white", lw=0.4, zorder=3)
    ax2.bar(xb + w / 2, rbb, w, yerr=rbb_e, capsize=2.0, error_kw={"lw": 0.75, "color": C_INK},
            color=C_PRIMARY, alpha=0.92, edgecolor="white", lw=0.4, hatch="///", zorder=3)
    ax2.annotate("10k-char\ntruncation:\n12.5% / 25.0%", xy=(2.0, 29.0), xytext=(2.62, 74.0),
                 fontsize=5.1, color=C_ACCENT, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc=C_ACCENT_SOFT, ec=C_ACCENT, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.80))
    ax2.set_title("(b) Retrieval Mechanism Split", loc="left", pad=6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(buckets, fontsize=5.6)
    ax2.set_xlim(-0.55, 3.65)
    ax2.set_ylim(0, 125)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.spines["left"].set_bounds(0, 100)
    ax2.yaxis.grid(True, zorder=1)
    clean_axes(ax2)

    handles, labels_l = ax1.get_legend_handles_labels()
    ax2.legend(handles, labels_l, loc="upper right", bbox_to_anchor=(1.01, 0.99),
               ncol=1, fontsize=5.2, frameon=False, handlelength=1.0,
               handletextpad=0.35, labelspacing=0.24, borderpad=0.1)

    save_fig(fig, "fig6_downstream_qa")


# =====================================================================
# FIG 7 (display Fig 3): (a) Strictly Additive Mean Stage Latency (w=1)  (b) Memory Scaling
# =====================================================================
def make_fig7():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.60, 2.28),
                                   gridspec_kw={"width_ratios": [1.34, 1.0]},
                                   constrained_layout=True)

    configs = [
        "FM BM25", "FM Hybrid",
        "SW-ZH BM25", "SW-ZH Hybrid",
        "PI BM25", "PI Hybrid",
    ]
    # Exact arithmetic stage means from eval/results/r1_revisions/*__sys_*_w1.jsonl.meta.json
    bm25 = np.array([113.5, 116.1, 119.2, 122.1, 553.9, 557.0])
    vec = np.array([0.0, 4.3, 0.0, 17.5, 0.0, 26.5])
    frm = np.array([6.8, 6.8, 44.5, 44.5, 91.9, 102.4])
    emb = np.array([0.0, 523.5, 0.0, 476.2, 0.0, 676.6])
    tot_mean = np.array([121.1, 653.0, 164.6, 662.6, 646.5, 1364.8])
    y = np.arange(len(configs))

    ax1.barh(y, bm25, color=C_SECONDARY, label="FTS5 BM25", zorder=3)
    ax1.barh(y, vec, left=bm25, color=C_PRIMARY, label="Exact Vec (4–26 ms)", zorder=3)
    ax1.barh(y, frm, left=bm25 + vec, color=C_TERTIARY, label="Frame Load", zorder=3)
    ax1.barh(y, emb, left=bm25 + vec + frm, color=C_BASE_LIGHT, label="Query Embed RTT", zorder=3)
    for yi, tot in enumerate(tot_mean):
        ax1.text(tot + 22, yi, f"{int(round(tot))} ms", va="center", fontsize=6.0, color=C_INK,
                 fontweight="bold" if yi % 2 == 1 else "normal")
    ax1.annotate("Local BM25: 114–557 ms\nExact Vec: 4–26 ms", xy=(1370, 3.35), xytext=(1370, 3.35),
                 fontsize=5.3, color=C_ACCENT, fontweight="bold", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc=C_ACCENT_SOFT, ec=C_ACCENT, lw=0.65))
    ax1.set_title("(a) Mean Latency (w=1)", loc="left", pad=6)
    ax1.set_xlabel("Mean Stage Latency (ms) ↓")
    ax1.set_yticks(y)
    ax1.set_yticklabels(configs, fontsize=6.3)
    ax1.set_xlim(0, 1740)
    ax1.invert_yaxis()
    ax1.xaxis.grid(True, zorder=1)
    clean_axes(ax1)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=5.8, ncol=1,
               frameon=False, handlelength=1.0, handletextpad=0.45,
               labelspacing=0.30, borderpad=0.1)

    chunks_k = [71.4, 193.2, 461.0]
    raw_vec_mb = [12109 * 2048 / (1024**2), 49770 * 2048 / (1024**2), 77829 * 2048 / (1024**2)]
    heap_mb = [179, 238, 550]
    disk_mb = [277, 760, 1744]
    ax2.plot(chunks_k, disk_mb, "--s", color=C_BASE_DARK, markersize=4.0, linewidth=1.3, label="SQLite Disk")
    ax2.plot(chunks_k, heap_mb, "-o", color=C_ACCENT, markersize=4.3, linewidth=1.7, label="Live Go Heap")
    ax2.plot(chunks_k, raw_vec_mb, ":^", color=C_PRIMARY, markersize=4.0, linewidth=1.4, label="Raw L1 Vec ($4dN$)")
    offsets = [(14, 5), (8, 10), (-6, 8)]
    for (xk, hm), (dx, dy) in zip(zip(chunks_k, heap_mb), offsets):
        ax2.annotate(f"{hm}", (xk, hm), xytext=(dx, dy), textcoords="offset points",
                     ha="center", fontsize=5.8, color=C_ACCENT, fontweight="bold")
    ax2.set_title("(b) Memory Scaling", loc="left", pad=6)
    ax2.set_xlabel("Indexed Chunks (k)")
    ax2.set_ylabel("Size (MB) ↓")
    ax2.set_xlim(25, 515)
    ax2.set_ylim(0, 1950)
    ax2.grid(True)
    clean_axes(ax2)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=5.8,
               frameon=False, handlelength=1.25, handletextpad=0.45,
               labelspacing=0.30, borderpad=0.1)

    save_fig(fig, "fig7_systems_scaling")


def main():
    master = load_json("eval/results/r2_tois/tois_metrics_master.json")
    make_fig2(master)
    make_fig3()
    make_fig4(master)
    make_fig5()
    make_fig6()
    make_fig7()
    print("ALL 6 VECTOR FIGURES REGENERATED CLEANLY!")


if __name__ == "__main__":
    main()
