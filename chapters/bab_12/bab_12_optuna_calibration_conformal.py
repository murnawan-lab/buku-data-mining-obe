#!/usr/bin/env python3
"""Bab 12 — Optuna, Kalibrasi Probabilitas, Split Conformal Prediction, & Uji Statistik
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import optuna, pandas as pd, lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification, split_conformal_binary

optuna.logging.set_verbosity(optuna.logging.WARNING)
df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
df_in, df_cal = temporal_train_val_split(df_tr, cutoff_date="2025-03-01")

def obj(trial):
    est = lgb.LGBMClassifier(
        n_estimators=trial.suggest_int("n_estimators", 120, 320),
        num_leaves=trial.suggest_int("num_leaves", 15, 55),
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
        random_state=42, verbose=-1
    )
    p = build_full_pipeline(est).fit(df_in, df_in["is_risk_event"])
    return average_precision_score(df_cal["is_risk_event"], p.predict_proba(df_cal)[:, 1])

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(obj, n_trials=12)
best_est = lgb.LGBMClassifier(**study.best_params, random_state=42, verbose=-1)
raw_p = build_full_pipeline(best_est).fit(df_in, df_in["is_risk_event"])
conf = split_conformal_binary(df_cal["is_risk_event"], raw_p.predict_proba(df_cal)[:, 1], raw_p.predict_proba(df_va)[:, 1], alpha=0.05)
print("Optuna Best PR-AUC:", round(study.best_value, 4))
print("Conformal q_hat:", round(conf["qhat"], 4), "| Abstain (Human Review):", f"{conf['abstain_rate']:.2%}")
