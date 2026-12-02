#!/usr/bin/env python3
"""Bab 9 — Regresi Expected Loss (Log-Target) & Walk-Forward Validation
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_regression

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
reg = build_full_pipeline(TransformedTargetRegressor(
    regressor=HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=220, random_state=42),
    func=np.log1p, inverse_func=np.expm1
))
reg.fit(df_tr, df_tr["expected_loss_idr"])
pred = reg.predict(df_va)
print("Evaluasi Regresi Expected Loss:", evaluate_regression(df_va["expected_loss_idr"], pred))
