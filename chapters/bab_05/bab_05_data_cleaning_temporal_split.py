#!/usr/bin/env python3
"""Bab 5 — Pembersihan Data, Temporal Split, & Bukti Leakage
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df, cutoff_date="2025-07-01")
pipe = build_full_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
pipe.fit(df_tr, df_tr["is_risk_event"])
prob = pipe.predict_proba(df_va)[:, 1]
print("Train:", len(df_tr), "| Val:", len(df_va))
print("Evaluasi Temporal Bersih:", evaluate_binary_classification(df_va["is_risk_event"], prob))
