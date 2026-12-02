#!/usr/bin/env python3
"""Bab 11 — Unsupervised Modern: HDBSCAN+UMAP, Isolation Forest+ECOD, & FP-Growth
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, umap, hdbscan
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from pyod.models.ecod import ECOD
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
cols = ["tx_amount_idr", "utilization_ratio", "tx_velocity_24h", "late_payments_90d", "geo_distance_km", "account_age_days"]
X = df[cols].fillna(df[cols].median()).copy()
X["tx_amount_idr"] = np.log1p(X["tx_amount_idr"])
X["geo_distance_km"] = np.log1p(X["geo_distance_km"])
X_sc = StandardScaler().fit_transform(X)

iso = IsolationForest(contamination=0.05, random_state=42).fit(X_sc)
ecod = ECOD(contamination=0.05).fit(X_sc)
print(f"Anomaly AUC -> IsolationForest={roc_auc_score(df['is_risk_event'], -iso.decision_function(X_sc)):.4f} | ECOD={roc_auc_score(df['is_risk_event'], ecod.decision_scores_):.4f}")

baskets = pd.read_csv(ROOT / "data/raw/nusapay_merchant_baskets.csv").groupby("basket_id")["service_item"].apply(list).tolist()
te = TransactionEncoder()
df_te = pd.DataFrame(te.fit_transform(baskets), columns=te.columns_)
rules = association_rules(fpgrowth(df_te, min_support=0.08, use_colnames=True), metric="lift", min_threshold=1.2)
print("Top 5 FP-Growth Rules:")
print(rules.sort_values("lift", ascending=False)[["antecedents", "consequents", "support", "confidence", "lift"]].head(5))
