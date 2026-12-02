#!/usr/bin/env python3
"""Bab 8 — Klasifikasi Imbalanced & Cost-Sensitive Threshold Tuning
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, optimize_business_threshold, expected_net_business_value

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
p = build_full_pipeline(LogisticRegression(max_iter=1000, random_state=42)).fit(df_tr, df_tr["is_risk_event"])
prob = p.predict_proba(df_va)[:, 1]
sav_def = expected_net_business_value(df_va["is_risk_event"], prob, df_va["tx_amount_idr"], 0.50)
th_opt, sav_opt, _, _ = optimize_business_threshold(df_va["is_risk_event"], prob, df_va["tx_amount_idr"])
print(f"Threshold 0.50 -> Net Savings Rp{sav_def:,.0f}")
print(f"Threshold {th_opt:.2f} -> Net Savings Rp{sav_opt:,.0f} (Selisih +Rp{sav_opt-sav_def:,.0f})")
