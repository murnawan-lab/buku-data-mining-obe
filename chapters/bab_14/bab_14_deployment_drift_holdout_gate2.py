#!/usr/bin/env python3
"""Bab 14 — Evaluasi Holdout Terkunci, Monitoring Drift (PSI/KS), & Checkpoint Gate 2
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import joblib, pandas as pd
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification, compute_drift_report

df_main = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, _ = temporal_train_val_split(df_main)
df_hold = pd.read_parquet(ROOT / "data/processed/nusapay_holdout_locked.parquet")
df_drift = pd.read_parquet(ROOT / "data/processed/nusapay_q2_drift_sim.parquet")

bundle_p = ROOT / "models/nusapay_final_bundle.joblib"
if bundle_p.exists():
    b = joblib.load(bundle_p)
    m_h = evaluate_binary_classification(df_hold["is_risk_event"], b["calibrated_pipeline"].predict_proba(df_hold)[:, 1], b["business_threshold"])
    print("Evaluasi Holdout Terkunci:", m_h)

cols = ["tx_amount_idr", "utilization_ratio", "tx_velocity_24h", "geo_distance_km", "account_age_days"]
print("\nLaporan Data Drift (Train vs Produksi Q2 2026):")
print(compute_drift_report(df_tr, df_drift, cols)[["feature", "psi", "ks_stat", "status"]].round(4).to_string(index=False))
