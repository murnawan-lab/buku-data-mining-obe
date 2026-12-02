#!/usr/bin/env python3
"""
Prototipe Aplikasi Demo Interaktif NusaPay Risk & BNPL Explorer (Bab 14).
Jalankan lokal: streamlit run app/app_streamlit.py
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "models" / "nusapay_final_bundle.joblib"

st.set_page_config(page_title="NusaPay Risk & BNPL Demo", layout="centered")
st.title("NusaPay Digital Finance — Risk & Conformal Decision Demo")
st.caption("Pendamping resmi buku *Data Mining Berbasis Project* (Murnawan) — Fase 6 CRISP-DM")

if not ARTIFACT_PATH.exists():
    st.error("Artefak model belum ditemukan. Jalankan eksperimen Bab 12 terlebih dahulu.")
    st.stop()

bundle = joblib.load(ARTIFACT_PATH)
model = bundle["calibrated_pipeline"]
th = float(bundle["business_threshold"])
qhat = float(bundle["conformal_qhat"])

with st.form("tx_form"):
    col1, col2 = st.columns(2)
    with col1:
        tx_amount = st.number_input("Nominal Transaksi (IDR)", min_value=15000, value=3250000, step=50000)
        credit_limit = st.number_input("Limit Kredit (IDR)", min_value=500000, value=5000000, step=250000)
        util_ratio = st.slider("Rasio Utilisasi Limit", 0.01, 1.15, 0.78)
        velocity = st.slider("Frekuensi Transaksi 24 Jam", 1, 20, 6)
        late_90d = st.selectbox("Keterlambatan 90 Hari Terakhir", [0, 1, 2, 3, 4], index=1)
        device_chg = st.selectbox("Perubahan Perangkat (0=Tidak, 1=Ya)", [0, 1], index=1)
    with col2:
        geo_dist = st.number_input("Jarak Lokasi dari Domisili (km)", min_value=0.0, value=180.0, step=10.0)
        channel = st.selectbox("Kanal Pembayaran", ["QRIS", "E-Wallet", "BNPL-3M", "BNPL-6M"], index=3)
        category = st.selectbox("Kategori Merchant", ["Groceries", "FoodDelivery", "Electronics", "Fashion", "Travel", "DigitalGoods", "Utilities"], index=2)
        region = st.selectbox("Wilayah", ["Tier-1", "Tier-2", "Tier-3"], index=0)
        age = st.selectbox("Kelompok Usia", ["18-24", "25-34", "35-44", "45+"], index=1)
        note = st.text_input("Catatan Transaksi", value="verifikasi otp ulang perangkat baru lokasi berbeda")

    submitted = st.form_submit_button("Evaluasi Risiko Transaksi")

if submitted:
    row = pd.DataFrame([{
        "tx_timestamp": "2026-01-15 23:15:00",
        "age_group": age,
        "region_tier": region,
        "device_os": "Android-Mid",
        "kyc_level": "Verified",
        "account_age_days": 140,
        "tx_amount_idr": float(tx_amount),
        "credit_limit_idr": float(credit_limit),
        "utilization_ratio": float(util_ratio),
        "tx_velocity_24h": int(velocity),
        "avg_tx_30d_idr": float(tx_amount * 0.4),
        "merchant_category": category,
        "payment_channel": channel,
        "late_payments_90d": int(late_90d),
        "device_change_flag": int(device_chg),
        "geo_distance_km": float(geo_dist),
        "tx_note_text": note,
    }])
    prob = float(model.predict_proba(row)[0, 1])
    inc_0, inc_1 = prob <= qhat, (1.0 - prob) <= qhat

    st.metric("Probabilitas Risiko Terkalibrasi", f"{prob:.2%}", delta=f"Threshold Bisnis: {th:.2%}")
    if inc_0 and inc_1:
        st.warning("Keputusan Conformal: Himpunan {0, 1} (ABSTAIN) -> Arahkan ke *Human Review*.")
    elif prob >= th:
        st.error("Keputusan Bisnis: RISIKO TINGGI -> Terapkan *Step-Up Verification* / Tahan Transaksi.")
    else:
        st.success("Keputusan Bisnis: RISIKO RENDAH -> Setujui Otomatis (*Auto-Approve*).")
