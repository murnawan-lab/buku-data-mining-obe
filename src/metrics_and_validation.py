#!/usr/bin/env python3
"""
Modul Validasi Anti-Leakage, Metrik Bisnis FinTech, Conformal Prediction,
Audit Fairness, dan Monitoring Data Drift (PSI & KS-Test).
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def temporal_train_val_split(df: pd.DataFrame, cutoff_date: str = "2025-07-01"):
    """Split kronologis untuk mencegah kebocoran informasi masa depan."""
    ts = pd.to_datetime(df["tx_timestamp"])
    train_mask = ts < pd.Timestamp(cutoff_date)
    return df.loc[train_mask].copy().reset_index(drop=True), df.loc[~train_mask].copy().reset_index(drop=True)


def evaluate_binary_classification(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def bootstrap_metric_ci(y_true, y_prob, metric_fn, n_boot: int = 400, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric_fn(y_true[idx], y_prob[idx]))
    scores = np.asarray(scores)
    return float(np.mean(scores)), float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def expected_net_business_value(
    y_true,
    y_prob,
    tx_amounts_idr,
    threshold: float,
    fn_loss_rate: float = 0.72,
    fp_review_cost_idr: float = 35_000.0,
) -> float:
    """
    Hitung penghematan kerugian bersih (IDR) dibanding skenario tanpa model (semua diloloskan).
    - TP (risiko tertangkap): menghemat fn_loss_rate * tx_amount - biaya verifikasi (fp_review_cost)
    - FP (nasabah baik ditinjau): menanggung biaya verifikasi + friksi (fp_review_cost)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    amt = np.asarray(tx_amounts_idr, dtype=float)
    saved = np.sum(amt[(y_true == 1) & (y_pred == 1)] * fn_loss_rate)
    review_cost = np.sum(y_pred == 1) * fp_review_cost_idr
    return float(saved - review_cost)


def optimize_business_threshold(y_true, y_prob, tx_amounts_idr, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.85, 81)
    values = [expected_net_business_value(y_true, y_prob, tx_amounts_idr, th) for th in grid]
    best_i = int(np.argmax(values))
    return float(grid[best_i]), float(values[best_i]), grid, np.asarray(values)


def split_conformal_binary(y_cal, p_cal, p_test, alpha: float = 0.05) -> dict:
    """
    Split Conformal Prediction untuk klasifikasi biner (Romano / Angelopoulos & Bates, 2023).
    Skor non-konformitas: s_i = 1 - p(y_i | x_i).
    Menghasilkan prediction set {0}, {1}, {0,1} (abstain -> human review), atau empty.
    """
    y_cal = np.asarray(y_cal, dtype=int)
    p_cal = np.asarray(p_cal, dtype=float)
    p_test = np.asarray(p_test, dtype=float)

    n = len(y_cal)
    p_true_class = np.where(y_cal == 1, p_cal, 1.0 - p_cal)
    nonconf = 1.0 - p_true_class
    q_level = np.ceil((n + 1) * (1.0 - alpha)) / n
    qhat = float(np.quantile(nonconf, min(q_level, 1.0), method="higher"))

    # Untuk setiap sampel uji, masukkan kelas c jika 1 - p(c|x) <= qhat
    inc_0 = (1.0 - (1.0 - p_test)) <= qhat  # sama dengan p_test <= qhat
    inc_1 = (1.0 - p_test) <= qhat          # sama dengan p_test >= 1 - qhat

    set_sizes = inc_0.astype(int) + inc_1.astype(int)
    return {
        "alpha": alpha,
        "qhat": qhat,
        "include_0": inc_0,
        "include_1": inc_1,
        "set_sizes": set_sizes,
        "abstain_rate": float(np.mean(set_sizes == 2)),
        "confident_0_rate": float(np.mean((inc_0) & (~inc_1))),
        "confident_1_rate": float(np.mean((~inc_0) & (inc_1))),
    }


def compute_fairness_by_group(df_eval: pd.DataFrame, y_true, y_prob, group_col: str, threshold: float) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    rows = []
    for grp, idx in df_eval.groupby(group_col).groups.items():
        yt = y_true[idx]
        yp = y_pred[idx]
        pr = np.asarray(y_prob)[idx]
        rows.append(
            {
                "group": str(grp),
                "n": int(len(idx)),
                "base_rate": float(np.mean(yt)),
                "selection_rate": float(np.mean(yp)),
                "recall_tpr": float(recall_score(yt, yp, zero_division=0)),
                "precision": float(precision_score(yt, yp, zero_division=0)),
                "pr_auc": float(average_precision_score(yt, pr)) if len(np.unique(yt)) > 1 else np.nan,
            }
        )
    res = pd.DataFrame(rows)
    max_sel = res["selection_rate"].max()
    res["disparate_impact_ratio"] = np.where(max_sel > 0, res["selection_rate"] / max_sel, 1.0)
    return res


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_cnt, _ = np.histogram(expected, bins=edges)
    a_cnt, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_cnt / len(expected), 1e-6, None)
    a_pct = np.clip(a_cnt / len(actual), 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def compute_drift_report(df_ref: pd.DataFrame, df_cur: pd.DataFrame, num_cols: list) -> pd.DataFrame:
    rows = []
    for col in num_cols:
        r = df_ref[col].dropna().to_numpy(dtype=float)
        c = df_cur[col].dropna().to_numpy(dtype=float)
        psi = compute_psi(r, c)
        ks_stat, ks_p = ks_2samp(r, c)
        status = "KRITIS (Drift Kuat)" if psi >= 0.25 else ("WASPADA (Drift Sedang)" if psi >= 0.10 else "STABIL")
        rows.append(
            {
                "feature": col,
                "ref_mean": float(np.mean(r)),
                "cur_mean": float(np.mean(c)),
                "psi": psi,
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "status": status,
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def evaluate_regression(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    smape = float(np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100.0)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "smape_pct": smape,
    }


def paired_wilcoxon_test(scores_a, scores_b) -> dict:
    stat, pval = wilcoxon(scores_a, scores_b)
    return {"statistic": float(stat), "pvalue": float(pval), "diff_mean": float(np.mean(scores_a) - np.mean(scores_b))}
