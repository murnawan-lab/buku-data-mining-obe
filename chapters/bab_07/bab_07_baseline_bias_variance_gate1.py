#!/usr/bin/env python3
"""Bab 7 — Baseline Model, Bootstrap CI, & Checkpoint Gate 1
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification, bootstrap_metric_ci

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
for name, est in [("Dummy Prior", DummyClassifier(strategy="prior")), ("Logistic Baseline", LogisticRegression(max_iter=1000, random_state=42))]:
    p = build_full_pipeline(est).fit(df_tr, df_tr["is_risk_event"])
    prob = p.predict_proba(df_va)[:, 1]
    m = evaluate_binary_classification(df_va["is_risk_event"], prob)
    _, lo, hi = bootstrap_metric_ci(df_va["is_risk_event"], prob, average_precision_score)
    print(f"{name:18s} -> PR-AUC={m['pr_auc']:.4f} (95% CI [{lo:.4f}, {hi:.4f}]) | Brier={m['brier']:.4f}")
