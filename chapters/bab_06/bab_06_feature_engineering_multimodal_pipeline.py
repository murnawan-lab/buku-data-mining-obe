#!/usr/bin/env python3
"""Bab 6 — Feature Engineering Multi-Modal (Tabular + Teks TF-IDF/SVD)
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
df_tr, df_va = temporal_train_val_split(df)
for flag, label in [(False, "Tabular saja"), (True, "Multi-Modal (+Teks TF-IDF/SVD)")]:
    p = build_full_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), include_text=flag)
    p.fit(df_tr, df_tr["is_risk_event"])
    m = evaluate_binary_classification(df_va["is_risk_event"], p.predict_proba(df_va)[:, 1])
    print(f"{label:34s} -> ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}")
