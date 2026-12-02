#!/usr/bin/env python3
"""Bab 10 — Benchmark SOTA Tabular: GBDT (XGB/LGBM/CatBoost) vs Tabular MLP
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import time, pandas as pd, lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
models = [
    ("RandomForest", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)),
    ("HistGB", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=200, random_state=42)),
    ("XGBoost", xgb.XGBClassifier(n_estimators=220, max_depth=5, learning_rate=0.05, eval_metric="logloss", random_state=42)),
    ("LightGBM", lgb.LGBMClassifier(n_estimators=220, num_leaves=31, learning_rate=0.05, random_state=42, verbose=-1)),
    ("CatBoost", CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, random_seed=42, verbose=0)),
    ("TabularMLP", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.02, early_stopping=True, max_iter=80, random_state=42)),
]
for name, est in models:
    t0 = time.perf_counter()
    p = build_full_pipeline(est).fit(df_tr, df_tr["is_risk_event"])
    dt = time.perf_counter() - t0
    m = evaluate_binary_classification(df_va["is_risk_event"], p.predict_proba(df_va)[:, 1])
    print(f"{name:14s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | Brier={m['brier']:.4f} | {dt:.2f}s")
