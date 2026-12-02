#!/usr/bin/env python3
"""Bab 13 — Explainable AI (SHAP), Audit Fairness, & Model Card
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, lightgbm as lgb, shap
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, compute_fairness_by_group

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
pipe = build_full_pipeline(lgb.LGBMClassifier(n_estimators=220, learning_rate=0.05, random_state=42, verbose=-1)).fit(df_tr, df_tr["is_risk_event"])
X_mat = pipe.named_steps["prep"].transform(pipe.named_steps["domain"].transform(df_va.iloc[:300]))
names = [c.split("__")[-1] for c in pipe.named_steps["prep"].get_feature_names_out()]
sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(X_mat)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
top5 = np.argsort(np.mean(np.abs(sv), axis=0))[-5:][::-1]
print("Top 5 Fitur Global SHAP:", [(names[i], round(float(np.mean(np.abs(sv[:, i]))), 4)) for i in top5])
print("\nAudit Fairness per Region Tier:")
print(compute_fairness_by_group(df_va, df_va["is_risk_event"], pipe.predict_proba(df_va)[:, 1], "region_tier", threshold=0.20).round(3).to_string(index=False))
