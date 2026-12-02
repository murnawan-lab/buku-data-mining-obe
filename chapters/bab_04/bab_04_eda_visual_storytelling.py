#!/usr/bin/env python3
"""Bab 4 — Exploratory Data Analysis Visual & Hipotesis Fitur
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import pandas as pd
df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
print("Risiko per kanal (%):")
print((df.groupby("payment_channel")["is_risk_event"].mean()*100).round(2))
df["vel_bin"] = pd.cut(df["tx_velocity_24h"], bins=[0,2,4,6,9,30], labels=["1-2","3-4","5-6","7-9","10+"])
print("\nRisiko per frekuensi 24 jam (%):")
print((df.groupby("vel_bin", observed=False)["is_risk_event"].mean()*100).round(2))
