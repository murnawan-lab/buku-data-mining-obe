#!/usr/bin/env python3
"""
Eksperimen Autentik Pendalaman Bab 5 (Outlier & Scaling) dan Pendukung Detail Bab 4–13
pada dataset NusaPay (seed=42), menghasilkan:
  - artifacts/outlier_detail_results.json
  - figures/fig_05_3_outlier_methods.png (300 DPI)
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

ROOT = Path("/home/antigravity/buku-data-mining-obe")
FIG_DIR = ROOT / "figures"
ART_DIR = ROOT / "artifacts"

NAVY, TEAL, AMBER, CRIMSON, SLATE = "#1B365D", "#0D6E6E", "#B45309", "#B91C1C", "#334155"
plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "font.family": "DejaVu Sans",
    "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.labelsize": 9.2,
    "axes.labelcolor": SLATE, "grid.color": "#CBD5E1", "grid.linestyle": "--", "grid.alpha": 0.6,
})


def main():
    df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
    amt = df["tx_amount_idr"].to_numpy(dtype=float)
    y = df["is_risk_event"].to_numpy(dtype=int)

    # 1. Metode IQR (Tukey's Fences)
    q1, q3 = np.percentile(amt, [25, 75])
    iqr = q3 - q1
    upper_iqr = q3 + 1.5 * iqr
    mask_iqr = amt > upper_iqr

    # 2. Metode Z-Score Klasik (|Z| > 3)
    z = (amt - np.mean(amt)) / np.std(amt, ddof=0)
    mask_z = np.abs(z) > 3.0

    # 3. Metode Modified Z-Score berbasis Median & MAD (Iglewicz & Hoaglin, 1993: |M| > 3.5)
    med = np.median(amt)
    mad = np.median(np.abs(amt - med))
    mod_z = 0.6745 * (amt - med) / max(mad, 1e-9)
    mask_mad = np.abs(mod_z) > 3.5

    # 4. Uji Dampak Penanganan Outlier pada LogisticRegression (fitur numerik utama, temporal split)
    ts = pd.to_datetime(df["tx_timestamp"])
    tr = ts < pd.Timestamp("2025-07-01")
    va = ~tr
    num_cols = ["tx_amount_idr", "utilization_ratio", "tx_velocity_24h", "geo_distance_km", "late_payments_90d", "account_age_days"]
    X_tr_raw = df.loc[tr, num_cols].fillna(df.loc[tr, num_cols].median()).copy()
    X_va_raw = df.loc[va, num_cols].fillna(df.loc[tr, num_cols].median()).copy()
    y_tr, y_va = y[tr], y[va]

    strategies = {}
    # A. StandardScaler mentah
    sc = StandardScaler().fit(X_tr_raw)
    m = LogisticRegression(max_iter=1000, random_state=42).fit(sc.transform(X_tr_raw), y_tr)
    p = m.predict_proba(sc.transform(X_va_raw))[:, 1]
    strategies["StandardScaler (Mentah)"] = {"roc_auc": round(float(roc_auc_score(y_va, p)), 4), "pr_auc": round(float(average_precision_score(y_va, p)), 4)}

    # B. Hapus Outlier (Trimming IQR di Train — BAHAYA untuk fraud!)
    q1_t, q3_t = np.percentile(X_tr_raw["tx_amount_idr"], [25, 75])
    keep_tr = X_tr_raw["tx_amount_idr"] <= (q3_t + 1.5 * (q3_t - q1_t))
    sc_t = StandardScaler().fit(X_tr_raw[keep_tr])
    m = LogisticRegression(max_iter=1000, random_state=42).fit(sc_t.transform(X_tr_raw[keep_tr]), y_tr[keep_tr])
    p = m.predict_proba(sc_t.transform(X_va_raw))[:, 1]
    strategies["Trimming / Hapus Outlier IQR"] = {"roc_auc": round(float(roc_auc_score(y_va, p)), 4), "pr_auc": round(float(average_precision_score(y_va, p)), 4)}

    # C. Winsorizing / Capping (P99 dari Train)
    X_tr_w, X_va_w = X_tr_raw.copy(), X_va_raw.copy()
    for c in ["tx_amount_idr", "geo_distance_km", "tx_velocity_24h"]:
        cap = np.percentile(X_tr_w[c], 99)
        X_tr_w[c] = np.clip(X_tr_w[c], None, cap)
        X_va_w[c] = np.clip(X_va_w[c], None, cap)
    sc_w = StandardScaler().fit(X_tr_w)
    m = LogisticRegression(max_iter=1000, random_state=42).fit(sc_w.transform(X_tr_w), y_tr)
    p = m.predict_proba(sc_w.transform(X_va_w))[:, 1]
    strategies["Winsorizing (Capping P99)"] = {"roc_auc": round(float(roc_auc_score(y_va, p)), 4), "pr_auc": round(float(average_precision_score(y_va, p)), 4)}

    # D. Transformasi log1p + RobustScaler (Terbaik & mempertahankan sinyal!)
    X_tr_l, X_va_l = X_tr_raw.copy(), X_va_raw.copy()
    for c in ["tx_amount_idr", "geo_distance_km"]:
        X_tr_l[c] = np.log1p(np.maximum(X_tr_l[c], 0))
        X_va_l[c] = np.log1p(np.maximum(X_va_l[c], 0))
    sc_l = RobustScaler().fit(X_tr_l)
    m = LogisticRegression(max_iter=1000, random_state=42).fit(sc_l.transform(X_tr_l), y_tr)
    p = m.predict_proba(sc_l.transform(X_va_l))[:, 1]
    strategies["Transformasi log1p + RobustScaler"] = {"roc_auc": round(float(roc_auc_score(y_va, p)), 4), "pr_auc": round(float(average_precision_score(y_va, p)), 4)}

    # Grafik 300 DPI Perbandingan Deteksi & Penanganan Outlier
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))
    meths = ["IQR\n(Tukey 1,5x)", "Z-Score\n(|Z| > 3)", "Modified Z\n(MAD > 3,5)"]
    cnts = [int(mask_iqr.sum()), int(mask_z.sum()), int(mask_mad.sum())]
    risks = [float(y[mask_iqr].mean() * 100), float(y[mask_z].mean() * 100), float(y[mask_mad].mean() * 100)]

    x = np.arange(3)
    b1 = ax1.bar(x - 0.18, [c / len(amt) * 100 for c in cnts], 0.34, color=NAVY, label="Proporsi Data Terdeteksi (%)")
    b2 = ax1.bar(x + 0.18, risks, 0.34, color=CRIMSON, label="Tingkat Risiko di Dalam Outlier (%)")
    for i in range(3):
        ax1.text(i - 0.18, cnts[i] / len(amt) * 100 + 1.2, f"{cnts[i]/len(amt)*100:.1f}%", ha="center", fontsize=8, fontweight="bold", color=NAVY)
        ax1.text(i + 0.18, risks[i] + 1.2, f"{risks[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color=CRIMSON)
    ax1.set_ylim(0, max(risks) * 1.24)
    ax1.set_xticks(x); ax1.set_xticklabels(meths)
    ax1.set_title("(a) Perbandingan 3 Metode Deteksi Outlier (tx_amount_idr)", fontsize=9.8)
    ax1.set_ylabel("Persentase (%)")
    ax1.legend(loc="upper right", fontsize=7.6)
    ax1.grid(axis="y")

    s_names = ["Trimming\n(Hapus IQR)", "StandardScaler\n(Mentah)", "Winsorizing\n(Cap P99)", "log1p +\nRobustScaler"]
    s_keys = ["Trimming / Hapus Outlier IQR", "StandardScaler (Mentah)", "Winsorizing (Capping P99)", "Transformasi log1p + RobustScaler"]
    s_prs = [strategies[k]["pr_auc"] for k in s_keys]
    cols_s = [CRIMSON, SLATE, AMBER, TEAL]
    ax2.bar(s_names, s_prs, color=cols_s, width=0.52)
    for i, v in enumerate(s_prs):
        ax2.text(i, v + 0.008, f"{v:.4f}", ha="center", fontsize=8.3, fontweight="bold", color=SLATE)
    ax2.set_ylim(min(s_prs) - 0.06, max(s_prs) + 0.05)
    ax2.set_title("(b) Dampak Strategi Penanganan Outlier pada PR-AUC", fontsize=9.8)
    ax2.set_ylabel("PR-AUC Validasi Temporal")
    ax2.grid(axis="y")
    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig_05_3_outlier_methods.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    out = {
        "q1": round(float(q1), 0), "q3": round(float(q3), 0), "iqr": round(float(iqr), 0),
        "upper_iqr": round(float(upper_iqr), 0),
        "median": round(float(med), 0), "mad": round(float(mad), 0),
        "detectors": {
            "iqr": {"count": cnts[0], "pct": round(cnts[0] / len(amt) * 100, 2), "risk_rate_pct": round(risks[0], 2)},
            "zscore": {"count": cnts[1], "pct": round(cnts[1] / len(amt) * 100, 2), "risk_rate_pct": round(risks[1], 2)},
            "mad": {"count": cnts[2], "pct": round(cnts[2] / len(amt) * 100, 2), "risk_rate_pct": round(risks[2], 2)},
        },
        "strategies": strategies,
    }
    (ART_DIR / "outlier_detail_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Eksperimen Detail Outlier & Grafik fig_05_3_outlier_methods.png selesai!")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
