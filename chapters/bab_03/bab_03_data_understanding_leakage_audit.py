#!/usr/bin/env python3
"""Bab 3 — Audit Kualitas Data & Deteksi Target Leakage
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import pandas as pd
df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
print("Missing (%):")
print((df.isna().mean()*100)[lambda s: s > 0].round(2))
cols = ["chargeback_flag_post_tx", "collection_attempts_post_due", "utilization_ratio", "late_payments_90d", "is_risk_event"]
print("\nKorelasi terhadap target is_risk_event (waspadai kolom post_*):")
print(df[cols].corr()["is_risk_event"].drop("is_risk_event").round(4))
