#!/usr/bin/env python3
"""
Eksekusi Nyata 2 Studi Kasus Mini Lintas Domain (Kesehatan & E-Commerce)
untuk melengkapi Worked Capstone FinTech NusaPay pada buku:
  'Data Mining Berbasis Project' (Murnawan)
Menghasilkan data deterministik (seed=42), hasil eksperimen autentik JSON,
serta 2 grafik publikasi 300 DPI.
"""

import json
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

ROOT = Path("/home/antigravity/buku-data-mining-obe")
DATA_CD = ROOT / "bonus_case_studies" / "data"
FIG_DIR = ROOT / "figures"
ART_DIR = ROOT / "artifacts"
DATA_CD.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, AMBER, CRIMSON, SLATE = "#1B365D", "#0D6E6E", "#B45309", "#B91C1C", "#334155"
plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "font.family": "DejaVu Sans",
    "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.labelsize": 9.2,
    "axes.labelcolor": SLATE, "grid.color": "#CBD5E1", "grid.linestyle": "--", "grid.alpha": 0.6,
})


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def run_medicare_case():
    """Studi Kasus A (Kesehatan): Prediksi 30-Day Clinical Readmission (Group-Aware Split)."""
    rng = np.random.default_rng(101)
    n_rows, n_patients = 3200, 1400
    pat_idx = rng.integers(0, n_patients, size=n_rows)
    pat_ids = np.array([f"PAT-{i:05d}" for i in range(1, n_patients + 1)])

    pat_age = rng.integers(22, 86, size=n_patients)
    pat_chronic = rng.poisson(1.6, size=n_patients)
    pat_latent = rng.normal(0, 0.5, size=n_patients)

    age = pat_age[pat_idx]
    chronic_cnt = pat_chronic[pat_idx]
    los_days = rng.integers(1, 21, size=n_rows)
    prior_er_6m = rng.poisson(0.7, size=n_rows)
    lab_hb_gdl = np.round(rng.normal(12.8 - 0.35 * chronic_cnt, 1.5, size=n_rows), 2)
    med_count = rng.integers(1, 14, size=n_rows)
    ward = rng.choice(["Internal", "Cardiology", "Pulmonology", "Surgery"], size=n_rows, p=[0.35, 0.25, 0.20, 0.20])
    insurance = rng.choice(["BPJS-PBI", "BPJS-Mandiri", "Swasta"], size=n_rows, p=[0.40, 0.42, 0.18])

    logit = (
        -3.55
        + 0.022 * (age - 45)
        + 0.42 * chronic_cnt
        + 0.08 * los_days
        + 0.58 * prior_er_6m
        - 0.24 * (lab_hb_gdl - 12.5)
        + 0.09 * med_count
        + np.where(ward == "Cardiology", 0.45, 0.0)
        + pat_latent[pat_idx]
    )
    readmitted_30d = rng.binomial(1, _sigmoid(logit))
    # Kolom jebakan leakage klinis (kode tagihan kontrol ulang pasca-masuk kembali!)
    post_readmit_bill_flag = np.where(readmitted_30d == 1, rng.binomial(1, 0.85, n_rows), rng.binomial(1, 0.01, n_rows))

    df = pd.DataFrame({
        "admission_id": [f"ADM-{i:06d}" for i in range(1, n_rows + 1)],
        "patient_id": pat_ids[pat_idx],
        "age": age,
        "chronic_conditions": chronic_cnt,
        "length_of_stay_days": los_days,
        "prior_er_visits_6m": prior_er_6m,
        "lab_hemoglobin_gdl": lab_hb_gdl,
        "medications_count": med_count,
        "ward": ward,
        "insurance_type": insurance,
        "post_readmit_bill_flag": post_readmit_bill_flag,
        "readmitted_30d": readmitted_30d,
    })
    df.loc[rng.random(n_rows) < 0.05, "lab_hemoglobin_gdl"] = np.nan
    df.to_parquet(DATA_CD / "medicare_readmission.parquet", index=False)

    # GroupShuffleSplit berdasarkan patient_id (WAJIB agar 1 pasien tidak bocor!)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_i, va_i = next(gss.split(df, df["readmitted_30d"], groups=df["patient_id"]))
    df_tr, df_va = df.iloc[tr_i], df.iloc[va_i]

    num_c = ["age", "chronic_conditions", "length_of_stay_days", "prior_er_visits_6m", "lab_hemoglobin_gdl", "medications_count"]
    cat_c = ["ward", "insurance_type"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), num_c),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_c),
    ])

    lr = Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=1000, random_state=42))]).fit(df_tr, df_tr["readmitted_30d"])
    lgbm = Pipeline([("prep", prep), ("m", lgb.LGBMClassifier(n_estimators=180, learning_rate=0.05, num_leaves=23, random_state=42, verbose=-1))]).fit(df_tr, df_tr["readmitted_30d"])

    p_lr = lr.predict_proba(df_va)[:, 1]
    p_lgb = lgbm.predict_proba(df_va)[:, 1]

    # Bukti leakage bila post_readmit_bill_flag dimasukkan
    prep_lk = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), num_c + ["post_readmit_bill_flag"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_c),
    ])
    lr_lk = Pipeline([("prep", prep_lk), ("m", LogisticRegression(max_iter=1000, random_state=42))]).fit(df_tr, df_tr["readmitted_30d"])
    p_lk = lr_lk.predict_proba(df_va)[:, 1]

    # Grafik 300 DPI Studi Kasus A
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    labs = ["LogisticReg\n(Group Split Bersih)", "LightGBM\n(Group Split Bersih)", "Model BOCOR\n(+post_bill_flag)"]
    rocs = [roc_auc_score(df_va["readmitted_30d"], p_lr), roc_auc_score(df_va["readmitted_30d"], p_lgb), roc_auc_score(df_va["readmitted_30d"], p_lk)]
    prs = [average_precision_score(df_va["readmitted_30d"], p_lr), average_precision_score(df_va["readmitted_30d"], p_lgb), average_precision_score(df_va["readmitted_30d"], p_lk)]
    x = np.arange(3)
    ax1.bar(x - 0.17, rocs, 0.34, color=NAVY, label="ROC-AUC")
    ax1.bar(x + 0.17, prs, 0.34, color=TEAL, label="PR-AUC")
    for i in range(3):
        ax1.text(i - 0.17, rocs[i] + 0.02, f"{rocs[i]:.3f}", ha="center", fontsize=8, fontweight="bold", color=NAVY)
        ax1.text(i + 0.17, prs[i] + 0.02, f"{prs[i]:.3f}", ha="center", fontsize=8, fontweight="bold", color=TEAL)
    ax1.set_ylim(0, 1.12); ax1.set_xticks(x); ax1.set_xticklabels(labs, fontsize=8.2)
    ax1.set_title("(a) MediCare Readmission: Group Split vs Leakage")
    ax1.legend(loc="upper left", fontsize=7.8); ax1.grid(axis="y")

    df_va_c = df_va.copy()
    df_va_c["age_band"] = pd.cut(df_va_c["age"], bins=[18, 45, 65, 90], labels=["18–45", "46–65", "66+"])
    df_va_c["pred_risk"] = (p_lgb >= 0.25).astype(int)
    fair = df_va_c.groupby("age_band", observed=False).agg(base=("readmitted_30d", "mean"), sel=("pred_risk", "mean")) * 100
    xb = np.arange(len(fair))
    ax2.bar(xb - 0.17, fair["base"], 0.34, color=SLATE, label="Aktual Readmisi (%)")
    ax2.bar(xb + 0.17, fair["sel"], 0.34, color=AMBER, label="Flagged Triage (%)")
    ax2.set_xticks(xb); ax2.set_xticklabels(fair.index.astype(str))
    ax2.set_title("(b) Profil Triage Klinis per Kelompok Usia Pasien")
    ax2.set_ylabel("Persentase (%)"); ax2.legend(); ax2.grid(axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_cd_1_medicare_readmission.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "n_rows": n_rows,
        "n_patients": n_patients,
        "readmission_rate": round(float(df["readmitted_30d"].mean()), 4),
        "lr_roc_auc": round(float(rocs[0]), 4),
        "lr_pr_auc": round(float(prs[0]), 4),
        "lgb_roc_auc": round(float(rocs[1]), 4),
        "lgb_pr_auc": round(float(prs[1]), 4),
        "leak_roc_auc": round(float(rocs[2]), 4),
        "leak_pr_auc": round(float(prs[2]), 4),
    }


def run_nusamart_case():
    """Studi Kasus B (E-Commerce Ritel): NusaMart Dynamic Demand & Return Forecasting."""
    rng = np.random.default_rng(202)
    n_days = 365
    n_skus = 10
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    cats = ["Fashion", "Electronics", "HomeLiving", "Beauty", "Sports"]
    for s in range(1, n_skus + 1):
        base_d = rng.uniform(25, 110)
        cat = cats[(s - 1) % len(cats)]
        base_price = rng.uniform(75_000, 650_000)
        prev_u = base_d
        for d_i, dt in enumerate(dates):
            dow = dt.dayofweek
            is_weekend = int(dow >= 5)
            is_payday = int(dt.day >= 25 or dt.day <= 3)
            promo_pct = float(rng.choice([0.0, 0.10, 0.20, 0.35], p=[0.62, 0.18, 0.12, 0.08]))
            season = 1.0 + 0.18 * np.sin(2 * np.pi * d_i / 90.0)
            mu = base_d * season * (1 + 0.22 * is_weekend + 0.18 * is_payday + 1.45 * promo_pct) * (0.7 + 0.3 * (prev_u / base_d))
            units = max(1, int(rng.poisson(max(3.0, mu))))
            rows.append({
                "date": dt,
                "sku_id": f"SKU-{s:03d}",
                "category": cat,
                "unit_price_idr": round(base_price * (1 - promo_pct), -2),
                "promo_discount_pct": promo_pct,
                "is_weekend": is_weekend,
                "is_payday_window": is_payday,
                "lag1_units": round(prev_u, 1),
                "units_sold": units,
            })
            prev_u = units
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df.to_parquet(DATA_CD / "nusamart_demand.parquet", index=False)

    num_c = ["unit_price_idr", "promo_discount_pct", "is_weekend", "is_payday_window", "lag1_units"]
    cat_c = ["sku_id", "category"]
    prep = ColumnTransformer([
        ("num", RobustScaler(), num_c),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_c),
    ])

    tscv = TimeSeriesSplit(n_splits=4)
    ridge_maes, hgb_maes = [], []
    last_y, last_pred_hgb = None, None
    for tr_i, va_i in tscv.split(df):
        dtr, dva = df.iloc[tr_i], df.iloc[va_i]
        m_r = Pipeline([("p", prep), ("m", TransformedTargetRegressor(Ridge(alpha=5.0), func=np.log1p, inverse_func=np.expm1))]).fit(dtr, dtr["units_sold"])
        m_h = Pipeline([("p", prep), ("m", TransformedTargetRegressor(HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=180, random_state=42), func=np.log1p, inverse_func=np.expm1))]).fit(dtr, dtr["units_sold"])
        pr_r = m_r.predict(dva)
        pr_h = m_h.predict(dva)
        ridge_maes.append(mean_absolute_error(dva["units_sold"], pr_r))
        hgb_maes.append(mean_absolute_error(dva["units_sold"], pr_h))
        last_y, last_pred_hgb = dva["units_sold"].to_numpy(), pr_h

    r2_last = float(r2_score(last_y, last_pred_hgb))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    f_idx = np.arange(1, 5)
    ax1.plot(f_idx, ridge_maes, "o--", color=NAVY, lw=2, label="Ridge (log1p)")
    ax1.plot(f_idx, hgb_maes, "s-", color=TEAL, lw=2.2, label="HistGB (log1p)")
    ax1.set_xticks(f_idx); ax1.set_xticklabels([f"Fold {i}" for i in f_idx])
    ax1.set_title("(a) NusaMart: Walk-Forward MAE (4-Fold)", fontsize=10.5)
    ax1.set_ylabel("MAE (Unit Terjual / Hari)"); ax1.legend(); ax1.grid(True)

    ax2.scatter(last_y[:250], last_pred_hgb[:250], alpha=0.5, s=16, color=TEAL)
    mx = max(last_y[:250].max(), last_pred_hgb[:250].max())
    ax2.plot([0, mx], [0, mx], "--", color=CRIMSON, lw=1.5, label="Ideal")
    ax2.set_title(f"(b) Aktual vs Prediksi (Fold Akhir, R²={r2_last:.3f})", fontsize=10.5)
    ax2.set_xlabel("Permintaan Aktual (Unit)"); ax2.set_ylabel("Prediksi (Unit)")
    ax2.legend(); ax2.grid(True)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig_cd_2_nusamart_ecommerce.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "n_rows": len(df),
        "n_skus": n_skus,
        "ridge_wf_mae_mean": round(float(np.mean(ridge_maes)), 2),
        "hgb_wf_mae_mean": round(float(np.mean(hgb_maes)), 2),
        "hgb_wf_maes": [round(float(v), 2) for v in hgb_maes],
        "final_fold_r2": round(r2_last, 4),
    }


def main():
    res = {
        "medicare": run_medicare_case(),
        "nusamart": run_nusamart_case(),
    }
    (ART_DIR / "cross_domain_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("2 Studi Kasus Lintas Domain (MediCare & NusaMart) selesai dieksekusi!")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
