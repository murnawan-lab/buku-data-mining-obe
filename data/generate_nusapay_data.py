#!/usr/bin/env python3
"""
Generator Ekosistem Dataset Sintetis Terkontrol:
  NusaPay Digital Finance — Fraud, BNPL Credit Risk & Merchant Intelligence
Repositori Resmi: https://github.com/murnawan-lab/buku-data-mining-obe
Seed deterministik: 42 (100% reproduksibel, bebas hak cipta).
"""

from pathlib import Path
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25, 25)))


def generate_transactions(
    n_rows: int,
    start_date: str,
    end_date: str,
    seed: int,
    drift_mode: bool = False,
    n_users: int = 2400,
    n_merchants: int = 180,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Identitas entitas (multi-transaksi per user/merchant -> Group + Time split)
    user_ids = np.array([f"USR-{i:05d}" for i in range(1, n_users + 1)])
    merchant_ids = np.array([f"MRC-{i:04d}" for i in range(1, n_merchants + 1)])

    user_idx = rng.integers(0, n_users, size=n_rows)
    merchant_idx = rng.integers(0, n_merchants, size=n_rows)

    # Profil stabil per pengguna
    user_age_group = rng.choice(
        ["18-24", "25-34", "35-44", "45+"],
        size=n_users,
        p=[0.24, 0.38, 0.24, 0.14],
    )
    user_region = rng.choice(
        ["Tier-1", "Tier-2", "Tier-3"],
        size=n_users,
        p=[0.46, 0.34, 0.20] if not drift_mode else [0.36, 0.36, 0.28],
    )
    user_os = rng.choice(
        ["Android-Mid", "Android-Flagship", "iOS"],
        size=n_users,
        p=[0.55, 0.23, 0.22],
    )
    user_kyc = rng.choice(
        ["Basic", "Verified", "Premium"],
        size=n_users,
        p=[0.20, 0.56, 0.24],
    )
    user_base_limit = np.where(
        user_kyc == "Premium",
        rng.uniform(8_000_000, 25_000_000, n_users),
        np.where(
            user_kyc == "Verified",
            rng.uniform(2_500_000, 10_000_000, n_users),
            rng.uniform(500_000, 2_500_000, n_users),
        ),
    )
    user_risk_latent = rng.normal(0.0, 0.55, size=n_users)
    merchant_risk_latent = rng.normal(0.0, 0.40, size=n_merchants)

    # Timestamp terurut dalam rentang
    t0 = pd.Timestamp(start_date).value // 10**9
    t1 = pd.Timestamp(end_date).value // 10**9
    ts_sec = np.sort(rng.integers(t0, t1, size=n_rows))
    tx_timestamp = pd.to_datetime(ts_sec, unit="s")

    # Kategori & kanal pembayaran
    merchant_cats = rng.choice(
        ["Groceries", "FoodDelivery", "Electronics", "Fashion", "Travel", "DigitalGoods", "Utilities"],
        size=n_rows,
        p=[0.20, 0.22, 0.14, 0.15, 0.08, 0.13, 0.08],
    )
    pay_probs = [0.32, 0.26, 0.25, 0.17] if not drift_mode else [0.22, 0.22, 0.28, 0.28]
    payment_channel = rng.choice(
        ["QRIS", "E-Wallet", "BNPL-3M", "BNPL-6M"],
        size=n_rows,
        p=pay_probs,
    )

    age_group = user_age_group[user_idx]
    region_tier = user_region[user_idx]
    device_os = user_os[user_idx]
    kyc_level = user_kyc[user_idx]
    credit_limit_idr = np.round(user_base_limit[user_idx], -4)

    account_age_days = rng.integers(15, 1150, size=n_rows)
    if drift_mode:
        account_age_days = np.maximum(10, account_age_days - rng.integers(0, 180, size=n_rows))

    # Nilai transaksi heavy-tail (log-normal), dipengaruhi kategori & drift
    cat_scale = np.select(
        [merchant_cats == "Electronics", merchant_cats == "Travel", merchant_cats == "Fashion", merchant_cats == "DigitalGoods"],
        [13.7, 13.5, 12.6, 12.4],
        default=11.8,
    )
    tx_amount_idr = np.exp(rng.normal(cat_scale, 0.72, size=n_rows))
    if drift_mode:
        tx_amount_idr *= 1.32
    tx_amount_idr = np.clip(np.round(tx_amount_idr, -3), 15_000, 35_000_000)

    # Rasio pemakaian limit & riwayat perilaku
    avg_tx_30d_idr = np.clip(
        tx_amount_idr * rng.lognormal(0.0, 0.35, size=n_rows),
        15_000,
        25_000_000,
    )
    avg_tx_30d_idr = np.round(avg_tx_30d_idr, -3)

    utilization_ratio = np.clip(
        (tx_amount_idr / np.maximum(credit_limit_idr, 250_000)) * rng.uniform(0.6, 1.9, size=n_rows)
        + rng.beta(1.8, 4.5, size=n_rows) * 0.45,
        0.01,
        1.15,
    )
    if drift_mode:
        utilization_ratio = np.clip(utilization_ratio + 0.12, 0.01, 1.20)

    tx_velocity_24h = rng.poisson(lam=2.1 if not drift_mode else 3.1, size=n_rows) + 1
    late_payments_90d = rng.choice([0, 1, 2, 3, 4], size=n_rows, p=[0.68, 0.18, 0.08, 0.04, 0.02])
    device_change_flag = rng.binomial(1, 0.11 if not drift_mode else 0.23, size=n_rows)
    geo_distance_km = np.round(rng.exponential(scale=12.0 if not drift_mode else 26.0, size=n_rows), 2)

    # Suntik ~1.5% anomali ekstrem (untuk Bab 5 & Bab 11 Anomaly Detection)
    anomaly_idx = rng.choice(n_rows, size=int(0.015 * n_rows), replace=False)
    tx_amount_idr[anomaly_idx] = np.round(tx_amount_idr[anomaly_idx] * rng.uniform(4.5, 9.0, size=len(anomaly_idx)), -3)
    geo_distance_km[anomaly_idx] = np.round(rng.uniform(250, 1400, size=len(anomaly_idx)), 1)
    tx_velocity_24h[anomaly_idx] = rng.integers(10, 24, size=len(anomaly_idx))

    # Probabilitas laten risiko (non-linear + interaksi realistis)
    ch_effect = np.select(
        [payment_channel == "BNPL-6M", payment_channel == "BNPL-3M", payment_channel == "E-Wallet"],
        [1.15, 0.65, 0.10],
        default=-0.35,
    )
    cat_effect = np.select(
        [merchant_cats == "DigitalGoods", merchant_cats == "Electronics", merchant_cats == "Travel"],
        [0.85, 0.55, 0.30],
        default=-0.10,
    )
    reg_effect = np.select(
        [region_tier == "Tier-3", region_tier == "Tier-2"],
        [0.42, 0.15],
        default=-0.12,
    )
    age_effect = np.where(age_group == "18-24", 0.35, np.where(age_group == "45+", -0.20, 0.0))

    logit = (
        -5.05
        + 2.35 * np.clip(utilization_ratio, 0, 1.2)
        + 0.78 * late_payments_90d
        + 0.26 * np.maximum(0, tx_velocity_24h - 3)
        + 0.95 * device_change_flag
        + 0.011 * np.minimum(geo_distance_km, 400)
        + 0.008 * device_change_flag * np.minimum(geo_distance_km, 300)
        + 0.45 * np.log1p(tx_amount_idr / np.maximum(avg_tx_30d_idr, 10_000))
        - 0.0011 * account_age_days
        + ch_effect
        + cat_effect
        + reg_effect
        + age_effect
        + user_risk_latent[user_idx]
        + merchant_risk_latent[merchant_idx]
        + (0.35 if drift_mode else 0.0)
    )
    risk_prob = _sigmoid(logit)
    is_risk_event = rng.binomial(1, risk_prob)

    # Teks multi-modal (catatan transaksi / verifikasi singkat — ada sinyal halus namun realistis)
    normal_notes = [
        "pembayaran rutin merchant terverifikasi",
        "transaksi belanja harian lancar",
        "pembelian reguler perangkat utama",
        "tagihan bulanan otomatis berhasil",
        "checkout cepat qr standar",
        "pembelian kebutuhan rumah tangga",
    ]
    caution_notes = [
        "verifikasi otp ulang perangkat baru lokasi berbeda",
        "permintaan naik limit mendesak cicilan maksimal",
        "transaksi berulang nominal besar jam malam",
        "gagal otorisasi dua kali sebelum berhasil",
        "keluhan kendala pembayaran tagihan sebelumnya",
        "aktivitas login cepat beda kota",
    ]
    tx_note_text = np.empty(n_rows, dtype=object)
    for i in range(n_rows):
        if is_risk_event[i] == 1 and rng.random() < 0.62:
            tx_note_text[i] = caution_notes[rng.integers(0, len(caution_notes))]
        elif is_risk_event[i] == 0 and rng.random() < 0.09:
            tx_note_text[i] = caution_notes[rng.integers(0, len(caution_notes))]
        else:
            tx_note_text[i] = normal_notes[rng.integers(0, len(normal_notes))]

    # Target kontinu: expected_loss_idr (untuk Bab 9 Regresi & Risk Pricing)
    lgd = np.clip(0.35 + 0.30 * utilization_ratio + 0.08 * late_payments_90d + rng.normal(0, 0.08, n_rows), 0.15, 0.95)
    expected_loss_idr = np.round(
        tx_amount_idr * (0.04 + 0.96 * risk_prob) * lgd * rng.lognormal(0.0, 0.18, n_rows),
        -2,
    )
    expected_loss_idr = np.clip(expected_loss_idr, 1_000, 25_000_000)

    # DUA KOLOM JEBAKAN LEAKAGE SENGAJA (baru diketahui SETELAH transaksi/jatuh tempo!)
    chargeback_flag_post_tx = np.where(
        is_risk_event == 1,
        rng.binomial(1, 0.87, size=n_rows),
        rng.binomial(1, 0.004, size=n_rows),
    )
    collection_attempts_post_due = np.where(
        is_risk_event == 1,
        rng.integers(1, 7, size=n_rows),
        rng.choice([0, 1], size=n_rows, p=[0.97, 0.03]),
    )

    df = pd.DataFrame(
        {
            "tx_id": [f"TX-{seed % 100:02d}-{i:06d}" for i in range(1, n_rows + 1)],
            "user_id": user_ids[user_idx],
            "merchant_id": merchant_ids[merchant_idx],
            "tx_timestamp": tx_timestamp,
            "age_group": age_group,
            "region_tier": region_tier,
            "device_os": device_os,
            "kyc_level": kyc_level,
            "account_age_days": account_age_days,
            "tx_amount_idr": tx_amount_idr,
            "credit_limit_idr": credit_limit_idr,
            "utilization_ratio": np.round(utilization_ratio, 4),
            "tx_velocity_24h": tx_velocity_24h,
            "avg_tx_30d_idr": avg_tx_30d_idr,
            "merchant_category": merchant_cats,
            "payment_channel": payment_channel,
            "late_payments_90d": late_payments_90d,
            "device_change_flag": device_change_flag,
            "geo_distance_km": geo_distance_km,
            "tx_note_text": tx_note_text,
            "chargeback_flag_post_tx": chargeback_flag_post_tx,
            "collection_attempts_post_due": collection_attempts_post_due,
            "expected_loss_idr": expected_loss_idr,
            "is_risk_event": is_risk_event,
        }
    )

    # Suntik missing values terpola (MAR/MCAR) secara realistis
    miss_avg = rng.random(n_rows) < 0.045
    miss_geo = rng.random(n_rows) < np.where(df["payment_channel"] == "QRIS", 0.02, 0.065)
    miss_kyc = rng.random(n_rows) < 0.025
    miss_note = rng.random(n_rows) < 0.040
    df.loc[miss_avg, "avg_tx_30d_idr"] = np.nan
    df.loc[miss_geo, "geo_distance_km"] = np.nan
    df.loc[miss_kyc, "kyc_level"] = np.nan
    df.loc[miss_note, "tx_note_text"] = np.nan

    return df


def generate_merchant_baskets(n_baskets: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 99)
    items = [
        "QRIS_Coffee",
        "FoodDelivery_Meal",
        "Groceries_Daily",
        "Utilities_PLN_Water",
        "Telco_DataPack",
        "EWallet_TopUp",
        "BNPL_Electronics",
        "BNPL_Fashion",
        "DigitalGoods_Voucher",
        "Travel_Ticket",
        "Insurance_Micro",
        "RideHailing_Trip",
    ]
    rows = []
    for b in range(1, n_baskets + 1):
        basket = set()
        # Pola asosiasi kuat yang realistis
        if rng.random() < 0.42:
            basket.add("FoodDelivery_Meal")
            if rng.random() < 0.68:
                basket.add("QRIS_Coffee")
            if rng.random() < 0.52:
                basket.add("RideHailing_Trip")
        if rng.random() < 0.34:
            basket.add("Utilities_PLN_Water")
            if rng.random() < 0.72:
                basket.add("Telco_DataPack")
            if rng.random() < 0.58:
                basket.add("EWallet_TopUp")
        if rng.random() < 0.25:
            basket.add("BNPL_Electronics")
            if rng.random() < 0.64:
                basket.add("Insurance_Micro")
            if rng.random() < 0.48:
                basket.add("DigitalGoods_Voucher")
        if rng.random() < 0.28:
            basket.add("Groceries_Daily")
            if rng.random() < 0.55:
                basket.add("EWallet_TopUp")
        if rng.random() < 0.20:
            basket.add("BNPL_Fashion")
            if rng.random() < 0.45:
                basket.add("DigitalGoods_Voucher")
        if rng.random() < 0.14:
            basket.add("Travel_Ticket")
            if rng.random() < 0.60:
                basket.add("Insurance_Micro")
        # Tambah 1 item acak bila keranjang masih kosong/kecil
        if len(basket) < 2:
            basket.update(rng.choice(items, size=2, replace=False))
        for item in sorted(basket):
            rows.append({"basket_id": f"BSK-{b:05d}", "service_item": item})
    return pd.DataFrame(rows)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    df_main = generate_transactions(
        n_rows=8000,
        start_date="2024-01-01",
        end_date="2025-12-31",
        seed=42,
        drift_mode=False,
        n_users=2400,
        n_merchants=180,
    )
    df_holdout = generate_transactions(
        n_rows=1500,
        start_date="2026-01-01",
        end_date="2026-02-28",
        seed=142,
        drift_mode=False,
        n_users=700,
        n_merchants=120,
    )
    df_drift = generate_transactions(
        n_rows=1500,
        start_date="2026-03-01",
        end_date="2026-05-31",
        seed=242,
        drift_mode=True,
        n_users=750,
        n_merchants=120,
    )
    df_baskets = generate_merchant_baskets(n_baskets=4000, seed=42)

    df_main.to_csv(RAW_DIR / "nusapay_bnpl_transactions.csv", index=False)
    df_main.to_parquet(PROC_DIR / "nusapay_bnpl_transactions.parquet", index=False)

    df_holdout.to_csv(RAW_DIR / "nusapay_holdout_locked.csv", index=False)
    df_holdout.to_parquet(PROC_DIR / "nusapay_holdout_locked.parquet", index=False)

    df_drift.to_csv(RAW_DIR / "nusapay_q2_drift_sim.csv", index=False)
    df_drift.to_parquet(PROC_DIR / "nusapay_q2_drift_sim.parquet", index=False)

    df_baskets.to_csv(RAW_DIR / "nusapay_merchant_baskets.csv", index=False)

    print("Ekosistem dataset NusaPay berhasil dibangkitkan:")
    print(f"  Main    : {df_main.shape} | risk_rate={df_main['is_risk_event'].mean():.4f}")
    print(f"  Holdout : {df_holdout.shape} | risk_rate={df_holdout['is_risk_event'].mean():.4f}")
    print(f"  Drift Q2: {df_drift.shape} | risk_rate={df_drift['is_risk_event'].mean():.4f}")
    print(f"  Baskets : {df_baskets.shape} | unique_baskets={df_baskets['basket_id'].nunique()}")


if __name__ == "__main__":
    main()
