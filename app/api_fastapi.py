#!/usr/bin/env python3
"""
Prototipe REST API Inferensi Risiko Transaksi NusaPay (Bab 14 — Fase 6 CRISP-DM).
Menjalankan pipeline terkalibrasi + Conformal Abstention (Human-in-the-Loop).
Jalankan lokal: uvicorn app.api_fastapi:app --reload
"""

from pathlib import Path
from typing import Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "models" / "nusapay_final_bundle.joblib"

app = FastAPI(
    title="NusaPay Risk & BNPL Scoring API",
    description="Prototipe layanan inferensi untuk buku 'Data Mining Berbasis Project' (Murnawan).",
    version="1.0.0",
)


class TransactionPayload(BaseModel):
    tx_timestamp: str = Field(..., examples=["2026-01-15 21:40:00"])
    age_group: str = Field(..., examples=["25-34"])
    region_tier: str = Field(..., examples=["Tier-1"])
    device_os: str = Field(..., examples=["Android-Mid"])
    kyc_level: Optional[str] = Field("Verified", examples=["Verified"])
    account_age_days: int = Field(..., ge=0, examples=[180])
    tx_amount_idr: float = Field(..., gt=0, examples=[3200000])
    credit_limit_idr: float = Field(..., gt=0, examples=[5000000])
    utilization_ratio: float = Field(..., ge=0.0, le=2.0, examples=[0.78])
    tx_velocity_24h: int = Field(..., ge=1, examples=[6])
    avg_tx_30d_idr: Optional[float] = Field(None, examples=[650000])
    merchant_category: str = Field(..., examples=["Electronics"])
    payment_channel: str = Field(..., examples=["BNPL-6M"])
    late_payments_90d: int = Field(..., ge=0, examples=[1])
    device_change_flag: int = Field(..., ge=0, le=1, examples=[1])
    geo_distance_km: Optional[float] = Field(0.0, ge=0.0, examples=[185.0])
    tx_note_text: Optional[str] = Field("verifikasi otp ulang perangkat baru lokasi berbeda")


def _load_bundle():
    if not ARTIFACT_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Artefak model belum tersedia. Jalankan skrip eksperimen Bab 12 terlebih dahulu.",
        )
    return joblib.load(ARTIFACT_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": ARTIFACT_PATH.exists()}


@app.post("/predict")
def predict_risk(payload: TransactionPayload):
    bundle = _load_bundle()
    model = bundle["calibrated_pipeline"]
    th = float(bundle["business_threshold"])
    qhat = float(bundle["conformal_qhat"])

    row = pd.DataFrame([payload.model_dump()])
    prob = float(model.predict_proba(row)[0, 1])

    inc_0 = prob <= qhat
    inc_1 = (1.0 - prob) <= qhat
    if inc_0 and inc_1:
        conformal_set = [0, 1]
        routing = "HUMAN_REVIEW_ABSTAIN"
    elif inc_1 and not inc_0:
        conformal_set = [1]
        routing = "BLOCK_OR_STEP_UP_AUTH"
    else:
        conformal_set = [0]
        routing = "AUTO_APPROVE" if prob < th else "STEP_UP_VERIFICATION"

    return {
        "calibrated_risk_probability": round(prob, 4),
        "business_threshold": round(th, 4),
        "risk_flag": int(prob >= th),
        "conformal_prediction_set": conformal_set,
        "recommended_action": routing,
    }
