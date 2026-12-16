#!/usr/bin/env python3
"""Hybrid Calibrated Escalation & Classical QPP Evaluation Suite (Exp F).

Evaluates across ALL 676 recall-eval queries (strict --frame-dedup pre):
  - Classical post-retrieval IR QPP baselines (computed on post-RRF Top-40 fused scores):
      * Random (500-seed mean + 95% band)
      * WIG (Weighted Information Gain, Zhou & Croft, SIGIR 2007)
      * NQC (Normalized Query Commitment, Shtok et al., TOIS 2012)
      * SMV (Score Magnitude & Variance, Tao & Wu, CIKM 2014)
      * Top-k StdDev (sigma_8, Perez-Iglesias & Araujo, SPIRE 2010)
      * Stage-1 RRF Entropy (H_8)
      * Stage-1 RRF Score Margin (Delta_12)
  - Reranker-stage & Verbalized uncertainty signals:
      * Stage-1 / Stage-2 Rank Disagreement (s12_top1_rank, 1 - s12_jaccard8)
      * Binary Verbalized Confidence (confident=false; pure tie-averaged + explicit Binary+Margin)
      * Continuous Graded Verbalized Confidence (1 - conf_score in [0, 1], pure tie-averaged)
      * True Online Scalar Thresholds (tau_c = 0.80 at 12.0%, tau_c = 0.82 at 17.0%)
  - Principled Hybrid Calibrated Escalation (prior-calibrated L2 logistic regression) evaluated
    strictly out-of-fold via Leave-One-Subset-Out (LOSO) and 5-Fold Stratified CV.
  - Reports: exact tie-aware AUROC & AUPRC, Brier Score, 10-bin ECE, AUMC_{0..25} (up) and
    cascade risk 1 - AUMC_{0..25} (down), MRR & found@8 across budgets,
    per-subset escalation rates, and LOSO out-of-fold quantile threshold transfer.
"""
from collections import defaultdict
import json
import math
import os
import random
import statistics
import sys

from significance import paired_randomization_test

SUBSETS = [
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
            return 1.0 / (i + 1), i
    return 0.0, None


def compute_auroc(scores, labels):
    """Exact tie-aware Mann-Whitney U AUROC (invariant to input ordering)."""
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return 0.5
    tp = fp = 0
    auc = 0.0
    i = 0
    while i < len(pairs):
        j = i
        p_grp = n_grp = 0
        while j < len(pairs) and abs(pairs[j][0] - pairs[i][0]) <= 1e-12:
            if pairs[j][1] == 1:
                p_grp += 1
            else:
                n_grp += 1
            j += 1
        auc += n_grp * (tp + 0.5 * p_grp)
        tp += p_grp
        fp += n_grp
        i = j
    return auc / (pos * neg)


def compute_auprc(scores, labels):
    """Exact tie-aware Average Precision (matches sklearn.metrics.average_precision_score)."""
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    pos = sum(labels)
    if pos == 0:
        return 0.0
    tp = fp = 0
    ap = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        p_grp = n_grp = 0
        while j < n and abs(pairs[j][0] - pairs[i][0]) <= 1e-12:
            if pairs[j][1] == 1:
                p_grp += 1
            else:
                n_grp += 1
            j += 1
        tp += p_grp
        fp += n_grp
        if p_grp > 0:
            ap += (p_grp / pos) * (tp / (tp + fp))
        i = j
    return ap


def compute_ece(probs, correct_labels, n_bins=10):
    bins = [[] for _ in range(n_bins)]
    for p, y in zip(probs, correct_labels):
        b = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[b].append((p, y))
    n = len(probs)
    ece = 0.0
    for grp in bins:
        if not grp:
            continue
        avg_p = statistics.mean(x[0] for x in grp)
        avg_y = statistics.mean(x[1] for x in grp)
        ece += (len(grp) / n) * abs(avg_p - avg_y)
    return ece


def fit_logistic_l2(X, y, lr=0.2, l2=15.0, epochs=800, balanced=False):
    """Deterministic L2-regularized logistic regression (uses numpy when available, else pure Python).

    Defaults to unweighted (natural base-rate prior) for proper probability calibration.
    """
    n = len(X)
    d = len(X[0])
    try:
        import numpy as np
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        mu = Xa.mean(axis=0)
        sd = Xa.std(axis=0)
        sd[sd < 1e-9] = 1.0
        Xs = (Xa - mu) / sd
        pos = float(ya.sum())
        neg = float(n) - pos
        sw = np.where(ya == 1.0, n / (2.0 * max(1.0, pos)), n / (2.0 * max(1.0, neg))) if balanced else np.ones(n)
        w = np.zeros(d, dtype=np.float64)
        b = 0.0 if balanced else math.log(max(1.0, pos) / max(1.0, neg))
        for _ in range(epochs):
            z = np.clip(Xs @ w + b, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            diff = sw * (p - ya)
            b -= lr * float(diff.mean())
            w -= lr * ((Xs.T @ diff) / n + (l2 / n) * w)
        return w.tolist(), float(b), mu.tolist(), sd.tolist()
    except Exception:
        pass
    means = [statistics.mean(X[i][j] for i in range(n)) for j in range(d)]
    stds = []
    for j in range(d):
        s = statistics.pstdev(X[i][j] for i in range(n))
        stds.append(s if s > 1e-9 else 1.0)
    Xs = [[(X[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]
    pos = sum(y)
    neg = n - pos
    w_pos = n / (2.0 * max(1, pos)) if balanced else 1.0
    w_neg = n / (2.0 * max(1, neg)) if balanced else 1.0
    w = [0.0] * d
    b = 0.0 if balanced else math.log(max(1, pos) / max(1, neg))
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for i in range(n):
            z = b + sum(w[j] * Xs[i][j] for j in range(d))
            z = max(-20.0, min(20.0, z))
            p = 1.0 / (1.0 + math.exp(-z))
            sw = w_pos if y[i] == 1 else w_neg
            diff = sw * (p - y[i])
            gb += diff
            for j in range(d):
                gw[j] += diff * Xs[i][j]
        b -= lr * (gb / n)
        for j in range(d):
            w[j] -= lr * ((gw[j] / n) + (l2 / n) * w[j])
    return w, b, means, stds


def predict_logistic(X, model):
    w, b, means, stds = model
    out = []
    for row in X:
        z = b + sum(w[j] * ((row[j] - means[j]) / stds[j]) for j in range(len(w)))
        z = max(-20.0, min(20.0, z))
        out.append(1.0 / (1.0 + math.exp(-z)))
    return out


def nested_fit_predict_l2(X_tr, y_tr, X_te, l2_grid=(0.5, 2.0, 5.0, 15.0, 50.0, 150.0)):
    """Inner 3-fold CV L2 tuning minimizing out-of-fold log-loss before refitting on X_tr."""
    m = len(y_tr)
    best_l2, best_ll = 15.0, 1e18
    for lam in l2_grid:
        ll = 0.0
        for inf in range(3):
            itr = [j for j in range(m) if j % 3 != inf]
            ite = [j for j in range(m) if j % 3 == inf]
            mdl = fit_logistic_l2([X_tr[j] for j in itr], [y_tr[j] for j in itr], l2=lam, balanced=False)
            ps = predict_logistic([X_tr[j] for j in ite], mdl)
            for j, p in zip(ite, ps):
                p = min(1.0 - 1e-6, max(1e-6, p))
                ll -= y_tr[j] * math.log(p) + (1 - y_tr[j]) * math.log(1.0 - p)
        if ll < best_ll:
            best_ll, best_l2 = ll, lam
    mdl = fit_logistic_l2(X_tr, y_tr, l2=best_l2, balanced=False)
    return predict_logistic(X_te, mdl), best_l2


def fit_gbdt_stumps(X, y, n_trees=40, lr=0.1, l2=10.0):
    """Deterministic L2-regularized gradient-boosted decision stumps (nonlinear router baseline)."""
    m = len(y)
    d = len(X[0])
    p0 = min(1.0 - 1e-4, max(1e-4, sum(y) / m))
    f0 = math.log(p0 / (1.0 - p0))
    F = [f0] * m
    cols = [[X[i][j] for i in range(m)] for j in range(d)]
    cands = []
    for j in range(d):
        sc = sorted(cols[j])
        thrs = sorted({sc[min(m - 1, max(0, int(round(q * (m - 1)))))] for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)})
        cands.append(thrs)
    trees = []
    for _ in range(n_trees):
        ps = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, f)))) for f in F]
        gs = [ps[i] - y[i] for i in range(m)]
        hs = [max(ps[i] * (1.0 - ps[i]), 1e-4) for i in range(m)]
        G_tot = sum(gs)
        H_tot = sum(hs)
        base = (G_tot * G_tot) / (H_tot + l2)
        best_gain = 0.0
        best = None
        for j in range(d):
            col = cols[j]
            for thr in cands[j]:
                Gl = Hl = 0.0
                for i in range(m):
                    if col[i] <= thr:
                        Gl += gs[i]
                        Hl += hs[i]
                Gr, Hr = G_tot - Gl, H_tot - Hl
                gain = (Gl * Gl) / (Hl + l2) + (Gr * Gr) / (Hr + l2) - base
                if gain > best_gain:
                    best_gain = gain
                    best = (j, thr, -Gl / (Hl + l2), -Gr / (Hr + l2))
        if best is None:
            break
        j, thr, wl, wr = best
        col = cols[j]
        for i in range(m):
            F[i] += lr * (wl if col[i] <= thr else wr)
        trees.append(best)
    return f0, lr, trees


def predict_gbdt_stumps(X, mdl):
    f0, lr, trees = mdl
    out = []
    for row in X:
        f = f0
        for j, thr, wl, wr in trees:
            f += lr * (wl if row[j] <= thr else wr)
        out.append(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, f)))))
    return out


def make_dequant_scores(rows, idxs_fit, idxs_eval, eps=0.01):
    """Zero-training continuous de-quantization of discrete verbalized confidence using
    uncompressed pre-fusion raw QPP (raw_vec_std8 + raw_bm25_wig). Mean/std fit strictly
    on unlabeled idxs_fit; perturbation eps=0.01 never crosses distinct verbalized bands.
    """
    v = [rows[i]["raw_vec_std8"] for i in idxs_fit]
    b = [rows[i]["raw_bm25_wig"] for i in idxs_fit]
    mv, sv = statistics.mean(v), statistics.pstdev(v) or 1.0
    mb, sb = statistics.mean(b), statistics.pstdev(b) or 1.0
    out = {}
    for i in idxs_eval:
        z = 0.5 * ((rows[i]["raw_vec_std8"] - mv) / sv + (rows[i]["raw_bm25_wig"] - mb) / sb)
        sig = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z))))
        out[i] = rows[i]["conf_score"] + eps * (sig - 0.5)
    return out

def eval_budget_exact(rows, scores, k):
    """Exact closed-form expectation over uniform random tie-breaking (zero MC variance)."""
    n = len(rows)
    base_mrr = sum(r["fast_rr"] for r in rows)
    base_f8 = sum(r["fast_f8"] for r in rows)
    if k == 0:
        return base_mrr / n, base_f8 / n
    groups = defaultdict(list)
    for i, sc in enumerate(scores):
        groups[sc].append(i)
    rem = k
    dmrr = 0.0
    df8 = 0.0
    for sc in sorted(groups.keys(), reverse=True):
        g = groups[sc]
        if rem <= 0:
            break
        if len(g) <= rem:
            dmrr += sum(rows[i]["deep_rr"] - rows[i]["fast_rr"] for i in g)
            df8 += sum(rows[i]["deep_f8"] - rows[i]["fast_f8"] for i in g)
            rem -= len(g)
        else:
            frac = rem / len(g)
            dmrr += frac * sum(rows[i]["deep_rr"] - rows[i]["fast_rr"] for i in g)
            df8 += frac * sum(rows[i]["deep_f8"] - rows[i]["fast_f8"] for i in g)
            rem = 0
    return (base_mrr + dmrr) / n, (base_f8 + df8) / n


def eval_budget_tie_avg(rows, scores, k, n_seeds=200):
    mrr, f8 = eval_budget_exact(rows, scores, k)
    return {"mrr": round(mrr, 4), "f8": round(f8, 4)}


def main():
    if len(sys.argv) >= 5:
        root, r2_dir, pre_dir, out_json = sys.argv[1:5]
    else:
        root = os.environ.get("RECALL_EVAL_DATA", "/tmp/recall-eval")
        r2_dir = "eval/results/r2_tois"
        pre_dir = "eval/results/r1_revisions/pre_normalized"
        out_json = "eval/results/r2_tois/hybrid_escalation_eval.json"

    rows = []
    for sid, qrel in SUBSETS:
        qs = [json.loads(l) for l in open(os.path.join(root, qrel), encoding="utf-8") if l.strip()]
        gp = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(r2_dir, f"{sid}__ds41nt_graded_qpp.jsonl"), encoding="utf-8") if l.strip()}
        fp = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(pre_dir, f"{sid}__hybrid-gpt62sol-full__pre.jsonl"), encoding="utf-8") if l.strip()}
        raw_qpp_path = os.path.join("eval/results/r3_tois", f"{sid}__qwen3_noctx_rawqpp.jsonl")
        rp = {json.loads(l)["id"]: json.loads(l) for l in open(raw_qpp_path, encoding="utf-8") if l.strip()} if os.path.exists(raw_qpp_path) else {}
        for q in qs:
            gold = {(g["session_id"], g["message"]) for g in q["gold"]}
            g_rec = gp[q["id"]]
            r_rec = rp.get(q["id"], {})
            fast_rr, fast_r = rr_of(g_rec["hits"], gold)
            deep_rr, deep_r = rr_of(fp[q["id"]]["hits"], gold)
            rows.append({
                "subset": sid,
                "id": q["id"],
                "kind": q.get("kind"),
                "fast_rr": fast_rr,
                "deep_rr": deep_rr,
                "fast_h1": 1 if fast_r == 0 else 0,
                "fast_f8": 1 if fast_r is not None else 0,
                "deep_f8": 1 if deep_r is not None else 0,
                "err_r1": 0 if fast_r == 0 else 1,
                "err_m8": 0 if fast_r is not None else 1,
                "confident": bool(g_rec.get("confident", False)),
                "conf_score": float(g_rec.get("conf_score", 1.0 if g_rec.get("confident") else 0.0)),
                "s1_margin": float(g_rec.get("s1_margin", 0.0)),
                "s1_entropy": float(g_rec.get("s1_entropy", 1.0)),
                "s1_nqc": float(g_rec.get("s1_nqc", 0.0)),
                "s1_wig": float(g_rec.get("s1_wig", 0.0)),
                "s1_smv": float(g_rec.get("s1_smv", 0.0)),
                "s1_std8": float(g_rec.get("s1_std8", 0.0)),
                "s1_unique_sess": float(g_rec.get("s1_unique_sess", 0.0)),
                "s1_top_sess_share": float(g_rec.get("s1_top_sess_share", 0.0)),
                "s12_top1_rank": float(g_rec.get("s12_top1_rank", 1.0)),
                "s12_jaccard8": float(g_rec.get("s12_jaccard8", 1.0)),
                "has_raw_qpp": bool(r_rec),
                "raw_bm25_wig": float(r_rec.get("raw_bm25_wig", 0.0)),
                "raw_bm25_nqc": float(r_rec.get("raw_bm25_nqc", 0.0)),
                "raw_bm25_std8": float(r_rec.get("raw_bm25_std8", 0.0)),
                "raw_bm25_margin": float(r_rec.get("raw_bm25_margin", 0.0)),
                "raw_vec_wig": float(r_rec.get("raw_vec_wig", 0.0)),
                "raw_vec_nqc": float(r_rec.get("raw_vec_nqc", 0.0)),
                "raw_vec_std8": float(r_rec.get("raw_vec_std8", 0.0)),
                "raw_vec_margin": float(r_rec.get("raw_vec_margin", 0.0)),
                "s2_qwen_top1": float(r_rec.get("s2_top1_score", 0.0)),
                "s2_qwen_margin": float(r_rec.get("s2_margin12", 0.0)),
                "s2_qwen_entropy": float(r_rec.get("s2_entropy8", 1.0)),
            })

    n = len(rows)
    y_r1 = [r["err_r1"] for r in rows]
    y_m8 = [r["err_m8"] for r in rows]
    correct_r1 = [1 - e for e in y_r1]
    fast_rrs = [r["fast_rr"] for r in rows]
    deep_rrs = [r["deep_rr"] for r in rows]

    def feat_vec(r):
        return [
            1.0 - r["conf_score"],
            0.0 if r["confident"] else 1.0,
            -r["s1_wig"],
            -r["s1_std8"],
            -r["s1_nqc"],
            -r["s1_margin"],
            r["s1_entropy"],
            math.log1p(max(0.0, r["s12_top1_rank"] - 1.0)),
            1.0 - r["s12_jaccard8"],
        ]

    def feat_vec_full20(r):
        return feat_vec(r) + [
            -r["raw_bm25_wig"], -r["raw_bm25_nqc"], -r["raw_bm25_std8"], -r["raw_bm25_margin"],
            -r["raw_vec_wig"], -r["raw_vec_nqc"], -r["raw_vec_std8"], -r["raw_vec_margin"],
            -r["s2_qwen_top1"], -r["s2_qwen_margin"], r["s2_qwen_entropy"],
        ]

    def feat_vec_compact5(r):
        return [
            1.0 - r["conf_score"],
            -r["raw_vec_std8"],
            -r["raw_bm25_wig"],
            -r["raw_bm25_std8"],
            -r["s2_qwen_top1"],
        ]

    def feat_vec_prefusion11(r):
        return [
            -r["raw_bm25_wig"], -r["raw_bm25_nqc"], -r["raw_bm25_std8"], -r["raw_bm25_margin"],
            -r["raw_vec_wig"], -r["raw_vec_nqc"], -r["raw_vec_std8"], -r["raw_vec_margin"],
            -r["s2_qwen_top1"], -r["s2_qwen_margin"], r["s2_qwen_entropy"],
        ]

    X_all = [feat_vec(r) for r in rows]
    X_full20 = [feat_vec_full20(r) for r in rows]
    X_comp5 = [feat_vec_compact5(r) for r in rows]
    X_pre11 = [feat_vec_prefusion11(r) for r in rows]

    # 1. Calibrated (unweighted) LOSO CV + per-fold AUROC
    loso_cal = [0.0] * n
    loso_fold_aurocs = {}
    for held_out, _ in SUBSETS:
        tr_idx = [i for i, r in enumerate(rows) if r["subset"] != held_out]
        te_idx = [i for i, r in enumerate(rows) if r["subset"] == held_out]
        mdl = fit_logistic_l2([X_all[i] for i in tr_idx], [y_r1[i] for i in tr_idx], l2=15.0, balanced=False)
        preds = predict_logistic([X_all[i] for i in te_idx], mdl)
        for i, p in zip(te_idx, preds):
            loso_cal[i] = p
        te_y = [y_r1[i] for i in te_idx]
        if sum(te_y) > 0 and sum(te_y) < len(te_y):
            loso_fold_aurocs[held_out] = round(compute_auroc(preds, te_y), 4)

    # 2. Class-balanced LOSO CV (kept for transparency of prior-shift vs discrimination trade-off)
    loso_bal = [0.0] * n
    for held_out, _ in SUBSETS:
        tr_idx = [i for i, r in enumerate(rows) if r["subset"] != held_out]
        te_idx = [i for i, r in enumerate(rows) if r["subset"] == held_out]
        mdl = fit_logistic_l2([X_all[i] for i in tr_idx], [y_r1[i] for i in tr_idx], l2=15.0, balanced=True)
        for i, p in zip(te_idx, predict_logistic([X_all[i] for i in te_idx], mdl)):
            loso_bal[i] = p

    # 3. Calibrated (unweighted) 5-Fold Stratified CV
    rng = random.Random(42)
    by_stratum = {}
    for i, r in enumerate(rows):
        by_stratum.setdefault((r["subset"], r["err_r1"]), []).append(i)
    folds = [[] for _ in range(5)]
    for idxs in by_stratum.values():
        idxs = list(idxs)
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs):
            folds[pos % 5].append(idx)
    cv5_cal = [0.0] * n
    for f in range(5):
        te_set = set(folds[f])
        tr_idx = [i for i in range(n) if i not in te_set]
        te_idx = folds[f]
        mdl = fit_logistic_l2([X_all[i] for i in tr_idx], [y_r1[i] for i in tr_idx], l2=15.0, balanced=False)
        for i, p in zip(te_idx, predict_logistic([X_all[i] for i in te_idx], mdl)):
            cv5_cal[i] = p

    # 4. Fair Unhandicapped Supervised Routers with Nested Inner-CV L2 & GBDT (Full-20f, Compact-5f, PreFusion-11f)
    def run_nested_cv_lr(X_mat):
        cv5_p = [0.0] * n
        for f in range(5):
            te_set = set(folds[f])
            tr_idx = [i for i in range(n) if i not in te_set]
            ps, _ = nested_fit_predict_l2([X_mat[i] for i in tr_idx], [y_r1[i] for i in tr_idx], [X_mat[i] for i in folds[f]])
            for i, p in zip(folds[f], ps):
                cv5_p[i] = p
        loso_p = [0.0] * n
        f_aucs = {}
        for held_out, _ in SUBSETS:
            tr_idx = [i for i, r in enumerate(rows) if r["subset"] != held_out]
            te_idx = [i for i, r in enumerate(rows) if r["subset"] == held_out]
            ps, _ = nested_fit_predict_l2([X_mat[i] for i in tr_idx], [y_r1[i] for i in tr_idx], [X_mat[i] for i in te_idx])
            for i, p in zip(te_idx, ps):
                loso_p[i] = p
            te_y = [y_r1[i] for i in te_idx]
            if 0 < sum(te_y) < len(te_y):
                f_aucs[held_out] = round(compute_auroc(ps, te_y), 4)
        return cv5_p, loso_p, f_aucs

    cv5_full20, loso_full20, loso_full20_faucs = run_nested_cv_lr(X_full20)
    cv5_comp5, loso_comp5, loso_comp5_faucs = run_nested_cv_lr(X_comp5)
    cv5_pre11, loso_pre11, loso_pre11_faucs = run_nested_cv_lr(X_pre11)

    cv5_gbdt20 = [0.0] * n
    for f in range(5):
        te_set = set(folds[f])
        tr_idx = [i for i in range(n) if i not in te_set]
        mdl = fit_gbdt_stumps([X_full20[i] for i in tr_idx], [y_r1[i] for i in tr_idx])
        for i, p in zip(folds[f], predict_gbdt_stumps([X_full20[i] for i in folds[f]], mdl)):
            cv5_gbdt20[i] = p
    loso_gbdt20 = [0.0] * n
    loso_gbdt20_faucs = {}
    for held_out, _ in SUBSETS:
        tr_idx = [i for i, r in enumerate(rows) if r["subset"] != held_out]
        te_idx = [i for i, r in enumerate(rows) if r["subset"] == held_out]
        mdl = fit_gbdt_stumps([X_full20[i] for i in tr_idx], [y_r1[i] for i in tr_idx])
        ps = predict_gbdt_stumps([X_full20[i] for i in te_idx], mdl)
        for i, p in zip(te_idx, ps):
            loso_gbdt20[i] = p
        te_y = [y_r1[i] for i in te_idx]
        if 0 < sum(te_y) < len(te_y):
            loso_gbdt20_faucs[held_out] = round(compute_auroc(ps, te_y), 4)

    # 5. Zero-Training Continuous De-Quantization (unlabeled OOF standardization)
    dq_cv5 = [0.0] * n
    for f in range(5):
        te_set = set(folds[f])
        tr_idx = [i for i in range(n) if i not in te_set]
        sc_m = make_dequant_scores(rows, tr_idx, folds[f])
        for i in folds[f]:
            dq_cv5[i] = sc_m[i]
    dq_all = make_dequant_scores(rows, list(range(n)), list(range(n)))
    dq_all_list = [dq_all[i] for i in range(n)]

    selectors = {
        "random": [0.0] * n,
        "entropy": [r["s1_entropy"] for r in rows],
        "margin": [-r["s1_margin"] for r in rows],
        "nqc": [-r["s1_nqc"] for r in rows],
        "smv": [-r["s1_smv"] for r in rows],
        "std8": [-r["s1_std8"] for r in rows],
        "wig": [-r["s1_wig"] for r in rows],
        "s12_top1_rank": [r["s12_top1_rank"] for r in rows],
        "s12_disagree": [1.0 - r["s12_jaccard8"] for r in rows],
        "binary_verbalized": [0.0 if r["confident"] else 1.0 for r in rows],
        "binary_plus_margin": [(1.0 if not r["confident"] else 0.0) - 1e-3 * r["s1_margin"] for r in rows],
        "hybrid_loso_cal": loso_cal,
        "hybrid_loso_bal": loso_bal,
        "hybrid_5fold_cal": cv5_cal,
        "hybrid_5fold_full20": cv5_full20,
        "hybrid_loso_full20": loso_full20,
        "hybrid_5fold_comp5": cv5_comp5,
        "hybrid_loso_comp5": loso_comp5,
        "prefusion_5fold_11f": cv5_pre11,
        "prefusion_loso_11f": loso_pre11,
        "hybrid_5fold_gbdt20": cv5_gbdt20,
        "hybrid_loso_gbdt20": loso_gbdt20,
        "graded_verbalized": [1.0 - r["conf_score"] for r in rows],
        "graded_dequant": [1.0 - dq_all_list[i] for i in range(n)],
        "graded_dequant_oof": [1.0 - dq_cv5[i] for i in range(n)],
        "oracle": [r["deep_rr"] - r["fast_rr"] for r in rows],
    }
    if all(r["has_raw_qpp"] for r in rows):
        selectors.update({
            "raw_bm25_wig": [-r["raw_bm25_wig"] for r in rows],
            "raw_bm25_nqc": [-r["raw_bm25_nqc"] for r in rows],
            "raw_bm25_std8": [-r["raw_bm25_std8"] for r in rows],
            "raw_bm25_margin": [-r["raw_bm25_margin"] for r in rows],
            "raw_vec_wig": [-r["raw_vec_wig"] for r in rows],
            "raw_vec_nqc": [-r["raw_vec_nqc"] for r in rows],
            "raw_vec_std8": [-r["raw_vec_std8"] for r in rows],
            "raw_vec_margin": [-r["raw_vec_margin"] for r in rows],
            "s2_qwen_top1": [-r["s2_qwen_top1"] for r in rows],
            "s2_qwen_margin": [-r["s2_qwen_margin"] for r in rows],
            "s2_qwen_entropy": [r["s2_qwen_entropy"] for r in rows],
        })

    disc = {}
    for name, sc in selectors.items():
        if name in ("random", "oracle"):
            continue
        disc[name] = {
            "auroc_r1": round(compute_auroc(sc, y_r1), 4),
            "auprc_r1": round(compute_auprc(sc, y_r1), 4),
            "auroc_m8": round(compute_auroc(sc, y_m8), 4),
            "auprc_m8": round(compute_auprc(sc, y_m8), 4),
        }

    graded_probs = [r["conf_score"] for r in rows]
    cal_stats = {
        "fast_mrr": round(statistics.mean(fast_rrs), 4),
        "fast_h1": sum(r["fast_h1"] for r in rows),
        "fast_f8": round(statistics.mean(r["fast_f8"] for r in rows), 4),
        "deep_mrr": round(statistics.mean(deep_rrs), 4),
        "deep_f8": round(statistics.mean(r["deep_f8"] for r in rows), 4),
        "binary_false_count": sum(1 for r in rows if not r["confident"]),
        "graded_mean_conf": round(statistics.mean(graded_probs), 4),
        "graded_ece_r1": round(compute_ece(graded_probs, correct_r1), 4),
        "graded_brier_r1": round(statistics.mean((p - y) ** 2 for p, y in zip(graded_probs, correct_r1)), 4),
        "loso_cal_ece_r1": round(compute_ece([1.0 - p for p in loso_cal], correct_r1), 4),
        "loso_cal_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(loso_cal, correct_r1)), 4),
        "loso_cal_per_fold_auroc": loso_fold_aurocs,
        "loso_cal_mean_fold_auroc": round(statistics.mean(loso_fold_aurocs.values()), 4),
        "loso_bal_ece_r1": round(compute_ece([1.0 - p for p in loso_bal], correct_r1), 4),
        "loso_bal_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(loso_bal, correct_r1)), 4),
        "cv5_cal_ece_r1": round(compute_ece([1.0 - p for p in cv5_cal], correct_r1), 4),
        "cv5_cal_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(cv5_cal, correct_r1)), 4),
        "graded_dequant_ece_r1": round(compute_ece(dq_all_list, correct_r1), 4),
        "graded_dequant_brier_r1": round(statistics.mean((p - y) ** 2 for p, y in zip(dq_all_list, correct_r1)), 4),
        "graded_dequant_oof_ece_r1": round(compute_ece(dq_cv5, correct_r1), 4),
        "graded_dequant_oof_brier_r1": round(statistics.mean((p - y) ** 2 for p, y in zip(dq_cv5, correct_r1)), 4),
        "cv5_full20_ece_r1": round(compute_ece([1.0 - p for p in cv5_full20], correct_r1), 4),
        "cv5_full20_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(cv5_full20, correct_r1)), 4),
        "loso_full20_ece_r1": round(compute_ece([1.0 - p for p in loso_full20], correct_r1), 4),
        "loso_full20_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(loso_full20, correct_r1)), 4),
        "loso_full20_mean_fold_auroc": round(statistics.mean(loso_full20_faucs.values()), 4),
        "cv5_comp5_ece_r1": round(compute_ece([1.0 - p for p in cv5_comp5], correct_r1), 4),
        "cv5_comp5_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(cv5_comp5, correct_r1)), 4),
        "loso_comp5_ece_r1": round(compute_ece([1.0 - p for p in loso_comp5], correct_r1), 4),
        "loso_comp5_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(loso_comp5, correct_r1)), 4),
        "loso_comp5_mean_fold_auroc": round(statistics.mean(loso_comp5_faucs.values()), 4),
        "cv5_gbdt20_ece_r1": round(compute_ece([1.0 - p for p in cv5_gbdt20], correct_r1), 4),
        "cv5_gbdt20_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(cv5_gbdt20, correct_r1)), 4),
        "loso_gbdt20_ece_r1": round(compute_ece([1.0 - p for p in loso_gbdt20], correct_r1), 4),
        "loso_gbdt20_brier_r1": round(statistics.mean(((1.0 - p) - y) ** 2 for p, y in zip(loso_gbdt20, correct_r1)), 4),
        "loso_gbdt20_mean_fold_auroc": round(statistics.mean(loso_gbdt20_faucs.values()), 4),
    }

    # True Online Scalar Threshold Operating Points (exact Algorithm 2, zero tie-breaking)
    online_thresholds = {}
    for tau in (0.55, 0.72, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92, 0.95):
        sel = {i for i, r in enumerate(rows) if r["conf_score"] <= tau}
        rrs = [deep_rrs[i] if i in sel else fast_rrs[i] for i in range(n)]
        f8s = [rows[i]["deep_f8"] if i in sel else rows[i]["fast_f8"] for i in range(n)]
        per_sub_esc = {}
        for sid, _ in SUBSETS:
            idxs = [i for i, r in enumerate(rows) if r["subset"] == sid]
            scnt = sum(1 for i in idxs if i in sel)
            per_sub_esc[sid] = {"esc": scnt, "n": len(idxs), "rate": round(scnt / len(idxs), 4)}
        coding_idxs = [i for i, r in enumerate(rows) if not r["subset"].startswith("sharegpt")]
        coding_esc = sum(1 for i in coding_idxs if i in sel)
        p_vs_fast = paired_randomization_test(fast_rrs, rrs, n_perm=10000)
        online_thresholds[f"tau_{tau:.2f}"] = {
            "tau": tau,
            "k": len(sel),
            "rate": round(len(sel) / n, 4),
            "savings": round(1.0 - len(sel) / n, 4),
            "coding_only_esc": coding_esc,
            "coding_only_n": len(coding_idxs),
            "coding_only_rate": round(coding_esc / len(coding_idxs), 4),
            "mrr": round(statistics.mean(rrs), 4),
            "f8": round(statistics.mean(f8s), 4),
            "p_vs_fast": round(p_vs_fast, 5),
            "per_subset_esc": per_sub_esc,
        }

    # LOSO out-of-fold scalar quantile threshold transfer analysis
    loso_thresh_transfer = {}
    loso_dequant_transfer = {}
    for target in (0.10, 0.15):
        oof_sel = set()
        fold_taus = {}
        for held_out, _ in SUBSETS:
            tr = sorted(r["conf_score"] for r in rows if r["subset"] != held_out)
            q_idx = max(0, min(len(tr) - 1, int(round(target * len(tr))) - 1))
            tau_fold = tr[q_idx]
            fold_taus[held_out] = tau_fold
            for i, r in enumerate(rows):
                if r["subset"] == held_out and r["conf_score"] <= tau_fold:
                    oof_sel.add(i)
        rrs = [deep_rrs[i] if i in oof_sel else fast_rrs[i] for i in range(n)]
        loso_thresh_transfer[f"target_{int(target*100)}pct"] = {
            "realized_k": len(oof_sel),
            "realized_rate": round(len(oof_sel) / n, 4),
            "oof_mrr": round(statistics.mean(rrs), 4),
            "fold_taus": fold_taus,
        }
        oof_dq = set()
        for held_out, _ in SUBSETS:
            tr_idx = [i for i, r in enumerate(rows) if r["subset"] != held_out]
            te_idx = [i for i, r in enumerate(rows) if r["subset"] == held_out]
            sc_m = make_dequant_scores(rows, tr_idx, tr_idx + te_idx)
            tr_sc = sorted(sc_m[i] for i in tr_idx)
            q_idx = max(0, min(len(tr_sc) - 1, int(round(target * len(tr_sc))) - 1))
            tau_f = tr_sc[q_idx]
            for i in te_idx:
                if sc_m[i] <= tau_f:
                    oof_dq.add(i)
        rrs_dq = [deep_rrs[i] if i in oof_dq else fast_rrs[i] for i in range(n)]
        loso_dequant_transfer[f"target_{int(target*100)}pct"] = {
            "realized_k": len(oof_dq),
            "realized_rate": round(len(oof_dq) / n, 4),
            "oof_mrr": round(statistics.mean(rrs_dq), 4),
        }

    # Exact closed-form tie-averaged budget sweep (zero hidden auxiliary features, zero MC variance)
    budgets = [36, 68, 81, 101, 115, 135, 169]  # 5.3%, 10.1%, 12.0%, 14.9%, 17.0%, 20.0%, 25.0%
    sweep = {}
    for k in budgets:
        bkey = f"{k} ({k/n*100:.1f}%)"
        sweep[bkey] = {"k": k, "rate": round(k / n, 4), "methods": {}}
        for name, sc in selectors.items():
            sweep[bkey]["methods"][name] = eval_budget_tie_avg(rows, sc, k)

    # Exact closed-form AUMC_{0..25} (up) and cascade risk 1 - AUMC_{0..25} (down) on full-precision values
    grid_ks = [int(round(n * p / 100.0)) for p in range(0, 26)]
    aumc = {}
    aurc_risk = {}
    for name, sc in selectors.items():
        vals = [eval_budget_exact(rows, sc, k)[0] for k in grid_ks]
        area = sum(0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)) / (len(vals) - 1)
        aumc[name] = round(area, 4)
        aurc_risk[name] = round(1.0 - area, 4)

    # Discrete confidence quantization histogram
    conf_hist = defaultdict(int)
    for r in rows:
        conf_hist[f"{r['conf_score']:.2f}"] += 1

    # Nested 5-Fold Out-of-Fold scalar threshold selection (zero test-set tuning)
    # Standard 5-Fold OOF Threshold Validation:
    #   (a) Supervised MRR-optimal selection (uses training-fold relevance labels fast_rr/deep_rr)
    #   (b) Unsupervised budget-quantile selection (uses ONLY unlabeled conf_score on training fold)
    oof_5fold_tau_supervised = {}
    oof_5fold_tau_unsupervised = {}
    cand_taus = [round(t / 100.0, 2) for t in range(30, 96)]
    for B in (0.12, 0.15, 0.18, 0.20):
        oof_rrs, oof_f8s, oof_esc, chosen_taus_min, chosen_taus_max = [], [], 0, [], []
        u_rrs, u_f8s, u_esc, u_taus = [], [], 0, []
        for f in range(5):
            te_set = set(folds[f])
            tr_idx = [i for i in range(n) if i not in te_set]
            best_tau_min, best_tau_max, best_mrr = 0.0, 0.0, -1.0
            unsup_tau = 0.0
            for tau in cand_taus:
                rate = sum(1 for i in tr_idx if rows[i]["conf_score"] <= tau) / len(tr_idx)
                if rate <= B + 1e-9:
                    unsup_tau = tau
                    tmrr = statistics.mean(deep_rrs[i] if rows[i]["conf_score"] <= tau else fast_rrs[i] for i in tr_idx)
                    if tmrr > best_mrr + 1e-12:
                        best_mrr, best_tau_min, best_tau_max = tmrr, tau, tau
                    elif abs(tmrr - best_mrr) <= 1e-12:
                        best_tau_max = tau
            chosen_taus_min.append(best_tau_min)
            chosen_taus_max.append(best_tau_max)
            u_taus.append(unsup_tau)
            for i in folds[f]:
                if rows[i]["conf_score"] <= best_tau_min:
                    oof_rrs.append(deep_rrs[i])
                    oof_f8s.append(rows[i]["deep_f8"])
                    oof_esc += 1
                else:
                    oof_rrs.append(fast_rrs[i])
                    oof_f8s.append(rows[i]["fast_f8"])
                if rows[i]["conf_score"] <= unsup_tau:
                    u_rrs.append(deep_rrs[i])
                    u_f8s.append(rows[i]["deep_f8"])
                    u_esc += 1
                else:
                    u_rrs.append(fast_rrs[i])
                    u_f8s.append(rows[i]["fast_f8"])
        oof_5fold_tau_supervised[f"budget_{int(B*100)}pct"] = {
            "target_budget": B,
            "fold_taus_min": chosen_taus_min,
            "fold_taus_max": chosen_taus_max,
            "oof_k": oof_esc,
            "oof_rate": round(oof_esc / n, 4),
            "oof_mrr": round(statistics.mean(oof_rrs), 4),
            "oof_f8": round(statistics.mean(oof_f8s), 4),
        }
        oof_5fold_tau_unsupervised[f"budget_{int(B*100)}pct"] = {
            "target_budget": B,
            "fold_taus": u_taus,
            "oof_k": u_esc,
            "oof_rate": round(u_esc / n, 4),
            "oof_mrr": round(statistics.mean(u_rrs), 4),
            "oof_f8": round(statistics.mean(u_f8s), 4),
        }

    out = {
        "n": n,
        "calibration": cal_stats,
        "conf_histogram": dict(sorted(conf_hist.items())),
        "discrimination": disc,
        "aumc_0_25": aumc,
        "aurc_risk_0_25": aurc_risk,
        "online_thresholds": online_thresholds,
        "oof_5fold_tau_supervised": oof_5fold_tau_supervised,
        "oof_5fold_tau_unsupervised": oof_5fold_tau_unsupervised,
        "loso_threshold_transfer": loso_thresh_transfer,
        "loso_dequant_transfer": loso_dequant_transfer,
        "budget_sweep": sweep,
    }
    with open(out_json, "w", encoding="utf-8") as wf:
        json.dump(out, wf, indent=2)
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
