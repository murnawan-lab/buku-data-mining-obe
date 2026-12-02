#!/usr/bin/env python3
"""
Modul Rekayasa Fitur & Preprocessing Pipeline Multi-Modal NusaPay
(Numerik + Kategorikal + Teks TF-IDF/SVD + Fitur Domain Anti-Leakage).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

LEAKAGE_COLS = ["chargeback_flag_post_tx", "collection_attempts_post_due"]
ID_AND_TIME_COLS = ["tx_id", "user_id", "merchant_id", "tx_timestamp"]
TARGET_COLS = ["is_risk_event", "expected_loss_idr"]

BASE_NUM_COLS = [
    "account_age_days",
    "tx_amount_idr",
    "credit_limit_idr",
    "utilization_ratio",
    "tx_velocity_24h",
    "avg_tx_30d_idr",
    "late_payments_90d",
    "device_change_flag",
    "geo_distance_km",
]

ENGINEERED_NUM_COLS = [
    "log_tx_amount",
    "amount_to_avg30d_ratio",
    "amount_to_limit_ratio",
    "tx_hour",
    "is_night_tx",
    "device_x_geo_risk",
]

CAT_COLS = [
    "age_group",
    "region_tier",
    "device_os",
    "kyc_level",
    "merchant_category",
    "payment_channel",
]

TEXT_COL = "tx_note_text"


class NusaPayDomainFeatures(BaseEstimator, TransformerMixin):
    """Menambahkan fitur domain FinTech secara aman (stateless per baris -> 0 leakage)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        # Buang kolom jebakan leakage jika masih terbawa
        for c in LEAKAGE_COLS:
            if c in df.columns:
                df = df.drop(columns=[c])

        ts = pd.to_datetime(df["tx_timestamp"])
        df["tx_hour"] = ts.dt.hour.astype(float)
        df["is_night_tx"] = ((ts.dt.hour >= 23) | (ts.dt.hour <= 4)).astype(float)
        df["log_tx_amount"] = np.log1p(np.maximum(df["tx_amount_idr"].astype(float), 0.0))

        avg30 = df["avg_tx_30d_idr"].fillna(df["tx_amount_idr"]).clip(lower=10_000)
        df["amount_to_avg30d_ratio"] = np.log1p(df["tx_amount_idr"] / avg30)
        df["amount_to_limit_ratio"] = df["tx_amount_idr"] / df["credit_limit_idr"].clip(lower=100_000)
        df["device_x_geo_risk"] = df["device_change_flag"].fillna(0) * np.log1p(df["geo_distance_km"].fillna(0).clip(lower=0))
        df[TEXT_COL] = df[TEXT_COL].fillna("tanpa catatan")
        return df


def build_preprocessor(include_text: bool = True, scale_numeric: bool = True) -> ColumnTransformer:
    num_features = BASE_NUM_COLS + ENGINEERED_NUM_COLS
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", RobustScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = [
        ("num", Pipeline(num_steps), num_features),
        ("cat", cat_pipe, CAT_COLS),
    ]

    if include_text:
        text_pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=80, ngram_range=(1, 2))),
                ("svd", TruncatedSVD(n_components=6, random_state=42)),
            ]
        )
        transformers.append(("txt", text_pipe, TEXT_COL))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_full_pipeline(estimator, include_text: bool = True, scale_numeric: bool = True) -> Pipeline:
    return Pipeline(
        [
            ("domain", NusaPayDomainFeatures()),
            ("prep", build_preprocessor(include_text=include_text, scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )
