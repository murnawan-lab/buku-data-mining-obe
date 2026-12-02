#!/usr/bin/env python3
"""Bab 2 — Lingkungan Reproduksibel, Parquet, Polars, & DuckDB
Repositori: https://github.com/murnawan-lab/buku-data-mining-obe"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import time, pandas as pd, polars as pl, duckdb
csv_p = ROOT / "data/raw/nusapay_bnpl_transactions.csv"
pq_p  = ROOT / "data/processed/nusapay_bnpl_transactions.parquet"
t0 = time.perf_counter(); _ = pd.read_csv(csv_p); t_csv = (time.perf_counter()-t0)*1000
t0 = time.perf_counter(); _ = pl.read_parquet(pq_p); t_pl = (time.perf_counter()-t0)*1000
print(f"Ukuran: CSV={csv_p.stat().st_size/1024:.1f} KB vs Parquet={pq_p.stat().st_size/1024:.1f} KB")
print(f"Baca  : pandas CSV={t_csv:.1f} ms vs Polars Parquet={t_pl:.1f} ms")
res = duckdb.query(f"""
    SELECT payment_channel, COUNT(*) AS n_tx,
           ROUND(AVG(tx_amount_idr), 0) AS avg_idr,
           ROUND(AVG(is_risk_event)*100, 2) AS risk_pct
    FROM read_parquet('{pq_p}') GROUP BY payment_channel ORDER BY risk_pct DESC
""").df()
print(res.to_string(index=False))
