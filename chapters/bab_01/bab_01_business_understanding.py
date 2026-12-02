#!/usr/bin/env python3
"""Bab 1 — Business Understanding & Matriks Biaya NusaPay
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import pandas as pd
df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
print(f"Total transaksi : {len(df):,} | User unik: {df['user_id'].nunique():,} | Merchant: {df['merchant_id'].nunique()}")
print(f"Tingkat risiko  : {df['is_risk_event'].mean():.2%} ({int(df['is_risk_event'].sum())} kasus)")
print(f"Median nominal  : Rp{df['tx_amount_idr'].median():,.0f}")
print(f"Eksposur risiko : Rp{df.loc[df['is_risk_event']==1, 'tx_amount_idr'].sum():,.0f}")
