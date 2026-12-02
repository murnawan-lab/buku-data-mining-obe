#!/usr/bin/env python3
"""
Mesin Eksekusi Eksperimen Autentik & Pembangkit 22 Grafik 300 DPI + QR Code
untuk buku 'Data Mining Berbasis Project' (Murnawan).
Seluruh angka, tabel, output konsol, dan grafik pada buku berasal 100% dari
eksekusi nyata skrip ini pada ekosistem dataset NusaPay (seed=42).
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import duckdb
import hdbscan
import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import polars as pl
import qrcode
import seaborn as sns
import shap
import umap
import xgboost as xgb
from catboost import CatBoostClassifier
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from pyod.models.ecod import ECOD
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    learning_curve,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.generate_nusapay_data import main as generate_data
from src.features import (
    BASE_NUM_COLS,
    CAT_COLS,
    ENGINEERED_NUM_COLS,
    LEAKAGE_COLS,
    NusaPayDomainFeatures,
    build_full_pipeline,
    build_preprocessor,
)
from src.metrics_and_validation import (
    bootstrap_metric_ci,
    compute_drift_report,
    compute_fairness_by_group,
    evaluate_binary_classification,
    evaluate_regression,
    expected_net_business_value,
    optimize_business_threshold,
    paired_wilcoxon_test,
    split_conformal_binary,
    temporal_train_val_split,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Palet Editorial Seragam (Deep Navy & Teal — skill buku-ilmiah-siap-cetak)
NAVY = "#1B365D"
TEAL = "#0D6E6E"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
SLATE = "#334155"
LIGHT_BG = "#F8FAFC"
GRID_COL = "#CBD5E1"

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 9.5,
    "axes.labelcolor": SLATE,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "grid.color": GRID_COL,
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
})

FIG_DIR = ROOT / "figures"
ART_DIR = ROOT / "artifacts"
OUT_DIR = ART_DIR / "outputs"
MOD_DIR = ROOT / "models"
for d in [FIG_DIR, ART_DIR, OUT_DIR, MOD_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name: str):
    path = FIG_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [FIG] {name}")


def save_output(bab: str, text: str):
    (OUT_DIR / f"{bab}.txt").write_text(text.strip() + "\n", encoding="utf-8")


def make_qr(url: str, filename: str):
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=10,
        border=2,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color=NAVY, back_color="white")
    img.save(FIG_DIR / filename, dpi=(300, 300))


def draw_architecture_figures():
    """Gambar 1.1, 1.2, 2.1, 5.1, 6.1, 14.1 (Diagram Arsitektur & Konseptual 300 DPI)."""

    # --- FIG 1.1: Siklus 6 Fase CRISP-DM Modern + 2 Checkpoint Gate ---
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    boxes = [
        (0.3, 3.1, 1.75, 1.45, NAVY, "Fase 1\nBusiness\nUnderstanding\n(Bab 1–2)"),
        (2.35, 3.1, 1.75, 1.45, NAVY, "Fase 2\nData\nUnderstanding\n(Bab 3–4)"),
        (4.4, 3.1, 1.75, 1.45, NAVY, "Fase 3\nData\nPreparation\n(Bab 5–6)"),
        (6.45, 3.1, 1.75, 1.45, TEAL, "Fase 4\nModeling\n(Bab 7–11)"),
        (8.5, 3.1, 1.75, 1.45, TEAL, "Fase 5\nEvaluation\n& XAI\n(Bab 12–13)"),
        (10.55, 3.1, 1.25, 1.45, NAVY, "Fase 6\nDeploy\n& Drift\n(Bab 14)"),
    ]
    for x, y, w, h, col, lbl in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                                       fc=col, ec="white", lw=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", color="white",
                fontsize=8.3, fontweight="bold", linespacing=1.25)

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.04
        x2 = boxes[i + 1][0] - 0.04
        ax.annotate("", xy=(x2, 3.82), xytext=(x1, 3.82),
                    arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", color=SLATE, lw=1.8))

    # Gate 1 & Gate 2 badges
    g1 = mpatches.FancyBboxPatch((5.35, 1.55), 2.55, 0.85, boxstyle="round,pad=0.06,rounding_size=0.12",
                                 fc="#FEF3C7", ec=AMBER, lw=1.6)
    ax.add_patch(g1)
    ax.text(6.625, 1.98, "CHECKPOINT GATE 1\nDesign, Data & Baseline (Usai Bab 7)",
            ha="center", va="center", color=AMBER, fontsize=7.8, fontweight="bold")
    ax.annotate("", xy=(7.05, 3.05), xytext=(6.625, 2.45),
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5, ls="--"))

    g2 = mpatches.FancyBboxPatch((8.85, 1.55), 2.95, 0.85, boxstyle="round,pad=0.06,rounding_size=0.12",
                                 fc="#DCFCE7", ec=TEAL, lw=1.6)
    ax.add_patch(g2)
    ax.text(10.325, 1.98, "CHECKPOINT GATE 2\nHoldout, Fairness & Shipping (Usai Bab 14)",
            ha="center", va="center", color=TEAL, fontsize=7.8, fontweight="bold")
    ax.annotate("", xy=(11.15, 3.05), xytext=(10.55, 2.45),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5, ls="--"))

    # Loop iterasi CRISP-DM
    ax.annotate("", xy=(5.25, 4.65), xytext=(9.35, 4.65),
                arrowprops=dict(arrowstyle="->,head_width=0.25", color=CRIMSON, lw=1.5,
                                ls="--", connectionstyle="arc3,rad=0.22"))
    ax.text(7.3, 5.15, "Loop Iterasi: Leakage / Bias / ROI Tidak Memenuhi -> Re-engineer Data",
            ha="center", va="center", color=CRIMSON, fontsize=8.0, fontweight="bold")

    ax.annotate("", xy=(3.2, 3.02), xytext=(11.15, 1.12),
                arrowprops=dict(arrowstyle="->,head_width=0.25", color=SLATE, lw=1.3,
                                ls=":", connectionstyle="arc3,rad=-0.16"))
    ax.text(3.6, 0.72, "Loop Produksi: Data/Concept Drift (PSI >= 0,25) -> Audit Ulang Data & Retrain",
            ha="center", va="center", color=SLATE, fontsize=7.8, style="italic")

    ax.set_title("Arsitektur 6 Fase CRISP-DM Modern, Loop Iterasi, dan Dua Checkpoint Gate", pad=10, fontsize=11.5)
    save_fig(fig, "fig_01_1_crispdm_modern.png")

    # --- FIG 1.2: Matriks Biaya Keputusan FinTech NusaPay ---
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    cells = [
        (2.4, 2.5, 3.5, 1.9, "#DCFCE7", TEAL, "TRUE POSITIVE (TP)\nRisiko Tertangkap\n\nHemat 72% x Nominal\n- Biaya Review Rp35.000"),
        (6.1, 2.5, 3.5, 1.9, "#FEE2E2", CRIMSON, "FALSE NEGATIVE (FN)\nFraud / Default Lolos\n\nKerugian Penuh 72% x Nominal\n(Dampak Finansial Terbesar!)"),
        (2.4, 0.4, 3.5, 1.9, "#FEF3C7", AMBER, "FALSE POSITIVE (FP)\nNasabah Baik Ditinjau\n\nBiaya Verifikasi + Friksi\nRp35.000 / transaksi"),
        (6.1, 0.4, 3.5, 1.9, "#EFF6FF", NAVY, "TRUE NEGATIVE (TN)\nTransaksi Sah Lancar\n\nBiaya Rp0\nPengalaman Pengguna Optimal"),
    ]
    for x, y, w, h, bg, ec, txt in cells:
        r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=bg, ec=ec, lw=1.6)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=SLATE, fontsize=8.3, fontweight="bold")

    ax.text(4.15, 4.65, "Prediksi: RISIKO (Tinjau / Tahan)", ha="center", va="center", color=NAVY, fontsize=9, fontweight="bold")
    ax.text(7.85, 4.65, "Prediksi: AMAN (Lolos Otomatis)", ha="center", va="center", color=NAVY, fontsize=9, fontweight="bold")
    ax.text(1.15, 3.45, "Aktual:\nRISIKO (1)", ha="center", va="center", color=CRIMSON, fontsize=9, fontweight="bold")
    ax.text(1.15, 1.35, "Aktual:\nAMAN (0)", ha="center", va="center", color=TEAL, fontsize=9, fontweight="bold")
    ax.set_title("Matriks Biaya Keputusan Asimetris pada Ekosistem FinTech NusaPay", pad=8, fontsize=11)
    save_fig(fig, "fig_01_2_cost_matrix.png")

    # --- FIG 2.1: Arsitektur Repositori & Data Lineage ---
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    nodes = [
        (0.3, 2.7, 2.2, 1.4, "#EFF6FF", NAVY, "1. data/raw/\nCSV Sumber Mentah\n(Read-Only / Immutable)"),
        (3.0, 2.7, 2.3, 1.4, "#F0FDFA", TEAL, "2. data/processed/\nParquet Terkompresi\n(Query Polars & DuckDB)"),
        (5.8, 2.7, 2.3, 1.4, "#EFF6FF", NAVY, "3. src/ & chapters/\nPipeline & Eksperimen\n(Seed=42, Git Versioned)"),
        (8.6, 2.7, 2.1, 1.4, "#FEF3C7", AMBER, "4. models/ & app/\nBundle + FastAPI\n+ Streamlit Demo"),
        (3.0, 0.55, 5.1, 1.25, "#F8FAFC", SLATE, "Repositori Publik: github.com/murnawan-lab/buku-data-mining-obe\nMendukung Dual-Mode: Lokal (VS Code / venv) & Cloud (Google Colab)"),
    ]
    for x, y, w, h, bg, ec, txt in nodes:
        r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", fc=bg, ec=ec, lw=1.6)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=SLATE, fontsize=8.3, fontweight="bold")

    for x1, x2 in [(2.55, 2.95), (5.35, 5.75), (8.15, 8.55)]:
        ax.annotate("", xy=(x2, 3.4), xytext=(x1, 3.4),
                    arrowprops=dict(arrowstyle="->,head_width=0.25", color=NAVY, lw=1.8))
    ax.annotate("", xy=(5.55, 2.62), xytext=(5.55, 1.88),
                arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.5, ls="--"))
    ax.set_title("Arsitektur Repositori Proyek Reproduksibel dan Alur Data Lineage Modern", pad=8)
    save_fig(fig, "fig_02_1_repo_lineage.png")

    # --- FIG 5.1: Random vs Group vs Time-Based Split ---
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 4.4), sharex=True)
    titles = [
        "1. Random Split (BERISIKO LEAKAGE: transaksi masa depan & user sama bocor ke Train)",
        "2. Group-Aware Split (User/Merchant terpisah, namun urutan waktu belum terisolasi)",
        "3. Time-Based Split + Locked Holdout (STANDAR FINTECH: Latih Masa Lalu -> Uji Masa Depan)",
    ]
    rng_v = np.random.default_rng(42)
    n_blocks = 30
    for idx, ax in enumerate(axes):
        for i in range(n_blocks):
            if idx == 0:
                col = NAVY if rng_v.random() < 0.72 else TEAL
            elif idx == 1:
                col = NAVY if (i % 5) < 3 else TEAL
            else:
                col = NAVY if i < 19 else (TEAL if i < 25 else AMBER)
            ax.barh(0, 0.9, left=i, height=0.55, color=col, edgecolor="white", lw=0.8)
        ax.set_yticks([])
        ax.set_title(titles[idx], fontsize=8.8, loc="left", color=NAVY if idx == 2 else SLATE)
        ax.spines[["top", "right", "left"]].set_visible(False)

    axes[2].set_xlabel("Garis Waktu Kronologis Transaksi (Jan 2024  --->  Feb 2026)")
    patches = [
        mpatches.Patch(color=NAVY, label="Train (Pelatihan)"),
        mpatches.Patch(color=TEAL, label="Validation / Calibration"),
        mpatches.Patch(color=AMBER, label="Locked Holdout (Evaluasi Gate 2)"),
    ]
    axes[2].legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.52), ncol=3, frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig_05_1_split_strategies.png")

    # --- FIG 6.1: Diagram ColumnTransformer Multi-Modal ---
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    raw_b = mpatches.FancyBboxPatch((0.2, 1.85), 2.0, 1.5, boxstyle="round,pad=0.06,rounding_size=0.12", fc=NAVY, ec="white")
    ax.add_patch(raw_b)
    ax.text(1.2, 2.6, "Data Mentah\n+ NusaPayDomain\nFeatures\n(Drop Leakage)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")

    branches = [
        (3.0, 3.65, 3.3, 1.15, "#EFF6FF", NAVY, "Cabang Numerik (15 fitur)\nSimpleImputer(median)\n-> RobustScaler()"),
        (3.0, 2.05, 3.3, 1.15, "#F0FDFA", TEAL, "Cabang Kategorikal (6 fitur)\nSimpleImputer(most_freq)\n-> OneHotEncoder(ignore)"),
        (3.0, 0.45, 3.3, 1.15, "#FEF3C7", AMBER, "Cabang Teks (tx_note_text)\nTfidfVectorizer(1-2 gram)\n-> TruncatedSVD(6 komp.)"),
    ]
    for x, y, w, h, bg, ec, txt in branches:
        r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", fc=bg, ec=ec, lw=1.5)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=SLATE, fontsize=7.9, fontweight="bold")
        ax.annotate("", xy=(x - 0.05, y + h / 2), xytext=(2.25, 2.6),
                    arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.4))
        ax.annotate("", xy=(7.15, 2.6), xytext=(x + w + 0.05, y + h / 2),
                    arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.4))

    ct = mpatches.FancyBboxPatch((7.2, 1.85), 2.1, 1.5, boxstyle="round,pad=0.06,rounding_size=0.12", fc=TEAL, ec="white")
    ax.add_patch(ct)
    ax.text(8.25, 2.6, "ColumnTransformer\nMatriks Fitur\nTerpadu\n(Zero Leakage)", ha="center", va="center", color="white", fontsize=8.1, fontweight="bold")

    est = mpatches.FancyBboxPatch((9.85, 1.85), 1.9, 1.5, boxstyle="round,pad=0.06,rounding_size=0.12", fc=NAVY, ec="white")
    ax.add_patch(est)
    ax.text(10.8, 2.6, "Estimator /\nCalibrated\nClassifier\n(.joblib)", ha="center", va="center", color="white", fontsize=8.1, fontweight="bold")
    ax.annotate("", xy=(9.8, 2.6), xytext=(9.35, 2.6), arrowprops=dict(arrowstyle="->,head_width=0.25", color=NAVY, lw=1.8))

    ax.set_title("Arsitektur Preprocessing Pipeline Multi-Modal Anti-Leakage pada scikit-learn", pad=8)
    save_fig(fig, "fig_06_1_multimodal_pipeline.png")

    # --- FIG 14.1: Arsitektur Deployment Mini & Drift Monitoring ---
    fig, ax = plt.subplots(figsize=(9.8, 4.1))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    items = [
        (0.25, 2.2, 2.1, 1.45, "#EFF6FF", NAVY, "1. Input Transaksi\nJSON / Form\nValidasi Pydantic"),
        (2.85, 2.2, 2.4, 1.45, "#F0FDFA", TEAL, "2. Model Bundle\nPipeline Terkalibrasi\n+ Conformal q_hat"),
        (5.75, 2.2, 2.6, 1.45, "#FEF3C7", AMBER, "3. Decision Router\nApprove / Step-Up /\nHuman Review {0,1}"),
        (8.85, 2.2, 2.85, 1.45, "#FEE2E2", CRIMSON, "4. Drift & Audit Log\nPSI & KS-Test Berkala\nTrigger Retrain (PSI>=0.25)"),
        (2.85, 0.4, 5.5, 1.1, "#F8FAFC", SLATE, "Antarmuka Operasional: FastAPI (REST /predict) & Streamlit (Demo Analis Risiko)"),
    ]
    for x, y, w, h, bg, ec, txt in items:
        r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", fc=bg, ec=ec, lw=1.5)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=SLATE, fontsize=8.0, fontweight="bold")
    for x1, x2 in [(2.4, 2.8), (5.3, 5.7), (8.4, 8.8)]:
        ax.annotate("", xy=(x2, 2.92), xytext=(x1, 2.92), arrowprops=dict(arrowstyle="->,head_width=0.25", color=NAVY, lw=1.8))
    ax.annotate("", xy=(5.6, 2.12), xytext=(5.6, 1.56), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.5, ls="--"))
    ax.set_title("Arsitektur Deployment Mini (MLOps Lite) dan Pemantauan Drift NusaPay", pad=8)
    save_fig(fig, "fig_14_1_deployment_arch.png")


def run_all():
    results = {}

    print("=== 1. MEMBANGKITKAN EKOSISTEM DATASET NUSAPAY ===")
    generate_data()

    print("=== 2. MEMBANGKITKAN QR CODE & DIAGRAM ARSITEKTUR (300 DPI) ===")
    repo_url = "https://github.com/murnawan-lab/buku-data-mining-obe"
    make_qr(repo_url, "qr_github_main.png")
    make_qr(f"{repo_url}/blob/main/ERRATA.md", "qr_github_errata.png")
    for fase, ch in [(1, "bab_01"), (2, "bab_03"), (3, "bab_05"), (4, "bab_07"), (5, "bab_12"), (6, "bab_14")]:
        make_qr(f"{repo_url}/tree/main/chapters/{ch}", f"qr_fase_{fase}.png")
    draw_architecture_figures()

    # Load datasets
    csv_path = ROOT / "data" / "raw" / "nusapay_bnpl_transactions.csv"
    pq_path = ROOT / "data" / "processed" / "nusapay_bnpl_transactions.parquet"
    df_main = pd.read_parquet(pq_path)
    df_holdout = pd.read_parquet(ROOT / "data" / "processed" / "nusapay_holdout_locked.parquet")
    df_drift = pd.read_parquet(ROOT / "data" / "processed" / "nusapay_q2_drift_sim.parquet")
    df_baskets = pd.read_csv(ROOT / "data" / "raw" / "nusapay_merchant_baskets.csv")

    # =========================================================================
    # BAB 1 & BAB 2: Profiling Dasar, Benchmark CSV vs Parquet + Polars + DuckDB
    # =========================================================================
    print("=== 3. EKSPERIMEN BAB 1–2 (CRISP-DM, POLARS, DUCKDB, PARQUET) ===")
    t0 = time.perf_counter(); _ = pd.read_csv(csv_path); t_pd_csv = time.perf_counter() - t0
    t0 = time.perf_counter(); _ = pd.read_parquet(pq_path); t_pd_pq = time.perf_counter() - t0
    t0 = time.perf_counter(); pl_df = pl.read_parquet(pq_path); t_pl_pq = time.perf_counter() - t0

    con = duckdb.connect()
    duck_summary = con.execute(f"""
        SELECT payment_channel,
               COUNT(*) AS n_tx,
               ROUND(AVG(tx_amount_idr), 0) AS avg_amount_idr,
               ROUND(AVG(is_risk_event) * 100, 2) AS risk_rate_pct
        FROM read_parquet('{pq_path}')
        GROUP BY payment_channel
        ORDER BY risk_rate_pct DESC
    """).df()

    csv_kb = csv_path.stat().st_size / 1024.0
    pq_kb = pq_path.stat().st_size / 1024.0

    results["bab1_2"] = {
        "n_main": int(len(df_main)),
        "n_holdout": int(len(df_holdout)),
        "n_drift": int(len(df_drift)),
        "n_users": int(df_main["user_id"].nunique()),
        "n_merchants": int(df_main["merchant_id"].nunique()),
        "main_risk_rate": float(df_main["is_risk_event"].mean()),
        "holdout_risk_rate": float(df_holdout["is_risk_event"].mean()),
        "drift_risk_rate": float(df_drift["is_risk_event"].mean()),
        "csv_kb": round(csv_kb, 1),
        "parquet_kb": round(pq_kb, 1),
        "compression_ratio": round(csv_kb / pq_kb, 2),
        "read_pd_csv_ms": round(t_pd_csv * 1000, 2),
        "read_pd_pq_ms": round(t_pd_pq * 1000, 2),
        "read_pl_pq_ms": round(t_pl_pq * 1000, 2),
        "channel_summary": duck_summary.to_dict(orient="records"),
    }

    save_output("bab_01", (
        f"NusaPay Dataset Main     : {len(df_main):,} transaksi | {df_main['user_id'].nunique():,} user | {df_main['merchant_id'].nunique()} merchant\n"
        f"Proporsi Risiko (Main)   : {df_main['is_risk_event'].mean():.2%} ({int(df_main['is_risk_event'].sum())} kasus positif)\n"
        f"Median Nominal Transaksi : Rp{df_main['tx_amount_idr'].median():,.0f}\n"
        f"Total Eksposur Risiko    : Rp{df_main.loc[df_main['is_risk_event']==1, 'tx_amount_idr'].sum():,.0f}"
    ))
    save_output("bab_02", (
        f"Ukuran File  : CSV = {csv_kb:.1f} KB | Parquet = {pq_kb:.1f} KB (hemat {csv_kb/pq_kb:.2f}x)\n"
        f"Waktu Baca   : pandas CSV = {t_pd_csv*1000:.2f} ms | pandas Parquet = {t_pd_pq*1000:.2f} ms | Polars Parquet = {t_pl_pq*1000:.2f} ms\n\n"
        f"Ringkasan DuckDB per Kanal Pembayaran:\n{duck_summary.to_string(index=False)}"
    ))

    # =========================================================================
    # BAB 3: Audit Kualitas Data & Deteksi Kolom Leakage
    # =========================================================================
    print("=== 4. EKSPERIMEN BAB 3 (AUDIT KUALITAS & DETEKSI LEAKAGE) ===")
    miss_pct = (df_main.isna().mean() * 100).sort_values(ascending=False)
    miss_nonzero = miss_pct[miss_pct > 0]
    corr_leak = df_main[["chargeback_flag_post_tx", "collection_attempts_post_due", "utilization_ratio", "late_payments_90d", "device_change_flag", "is_risk_event"]].corr()["is_risk_event"].drop("is_risk_event")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax1.barh(miss_nonzero.index[::-1], miss_nonzero.values[::-1], color=NAVY, height=0.55)
    for i, v in enumerate(miss_nonzero.values[::-1]):
        ax1.text(v + 0.15, i, f"{v:.2f}%", va="center", fontsize=8.3, color=SLATE, fontweight="bold")
    ax1.set_xlim(0, miss_nonzero.max() + 1.5)
    ax1.set_title("(a) Persentase Missing Values per Fitur")
    ax1.set_xlabel("Persentase Hilang (%)")
    ax1.grid(axis="x")

    cols_plot = corr_leak.sort_values()
    bar_cols = [CRIMSON if "post_" in c else TEAL for c in cols_plot.index]
    ax2.barh(cols_plot.index, cols_plot.values, color=bar_cols, height=0.55)
    for i, v in enumerate(cols_plot.values):
        ax2.text(v + 0.02, i, f"r = {v:.3f}", va="center", fontsize=8.3, color=SLATE, fontweight="bold")
    ax2.set_xlim(0, 1.05)
    ax2.set_title("(b) Korelasi Fitur vs Target (Merah = Jebakan Leakage)")
    ax2.set_xlabel("Korelasi Pearson dengan is_risk_event")
    ax2.grid(axis="x")
    fig.tight_layout()
    save_fig(fig, "fig_03_1_quality_and_leakage.png")

    results["bab3"] = {
        "missing_pct": {k: round(float(v), 2) for k, v in miss_nonzero.items()},
        "duplicate_tx_id": int(df_main["tx_id"].duplicated().sum()),
        "corr_chargeback_leak": round(float(corr_leak["chargeback_flag_post_tx"]), 4),
        "corr_collection_leak": round(float(corr_leak["collection_attempts_post_due"]), 4),
        "corr_utilization": round(float(corr_leak["utilization_ratio"]), 4),
    }
    save_output("bab_03", (
        f"Duplikasi tx_id : {int(df_main['tx_id'].duplicated().sum())}\n"
        f"Missing Values  :\n" + "\n".join(f"  - {k:20s}: {v:.2f}%" for k, v in miss_nonzero.items()) + "\n\n"
        f"Audit Korelasi Terhadap Target (Deteksi Leakage):\n"
        f"  - chargeback_flag_post_tx      : r = {corr_leak['chargeback_flag_post_tx']:.4f}  [KRITIS: DROP!]\n"
        f"  - collection_attempts_post_due : r = {corr_leak['collection_attempts_post_due']:.4f}  [KRITIS: DROP!]\n"
        f"  - utilization_ratio            : r = {corr_leak['utilization_ratio']:.4f}  [SAH]"
    ))

    # =========================================================================
    # BAB 4: EDA Visual & Data Storytelling
    # =========================================================================
    print("=== 5. EKSPERIMEN BAB 4 (EDA VISUAL) ===")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax1.hist(np.log10(df_main["tx_amount_idr"]), bins=35, color=NAVY, alpha=0.85, edgecolor="white")
    ax1.axvline(np.log10(df_main["tx_amount_idr"].median()), color=AMBER, lw=2, ls="--",
                label=f"Median: Rp{df_main['tx_amount_idr'].median():,.0f}")
    ax1.set_title("(a) Distribusi Log10 Nominal Transaksi (Heavy-Tail)")
    ax1.set_xlabel("log10(tx_amount_idr)")
    ax1.set_ylabel("Frekuensi Transaksi")
    ax1.legend()
    ax1.grid(axis="y")

    ch_risk = df_main.groupby("payment_channel")["is_risk_event"].mean().sort_values() * 100
    ax2.bar(ch_risk.index, ch_risk.values, color=[TEAL, TEAL, NAVY, CRIMSON], width=0.55)
    for i, v in enumerate(ch_risk.values):
        ax2.text(i, v + 0.35, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold", color=SLATE)
    ax2.set_ylim(0, ch_risk.max() + 2.5)
    ax2.set_title("(b) Tingkat Risiko (Fraud/Default) per Kanal Pembayaran")
    ax2.set_ylabel("Tingkat Risiko (%)")
    ax2.grid(axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_04_1_eda_distributions.png")

    # Fig 4.2: Tren bulanan & hubungan velocity vs risiko
    df_tmp = df_main.copy()
    df_tmp["month"] = pd.to_datetime(df_tmp["tx_timestamp"]).dt.to_period("M").astype(str)
    m_risk = df_tmp.groupby("month")["is_risk_event"].mean() * 100
    df_tmp["vel_bin"] = pd.cut(df_tmp["tx_velocity_24h"], bins=[0, 2, 4, 6, 9, 30], labels=["1-2", "3-4", "5-6", "7-9", "10+"])
    v_risk = df_tmp.groupby("vel_bin", observed=False)["is_risk_event"].mean() * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax1.plot(range(len(m_risk)), m_risk.values, marker="o", color=NAVY, lw=2, markersize=4.5)
    ax1.axhline(df_main["is_risk_event"].mean() * 100, color=TEAL, ls="--", lw=1.3, label="Rata-rata 24 Bulan")
    ax1.set_xticks(range(0, len(m_risk), 4))
    ax1.set_xticklabels(m_risk.index[::4], rotation=30, ha="right")
    ax1.set_title("(a) Tren Tingkat Risiko Bulanan (2024–2025)")
    ax1.set_ylabel("Tingkat Risiko (%)")
    ax1.legend()
    ax1.grid(True)

    ax2.bar(v_risk.index.astype(str), v_risk.values, color=TEAL, width=0.55)
    for i, v in enumerate(v_risk.values):
        ax2.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color=SLATE)
    ax2.set_ylim(0, v_risk.max() + 5)
    ax2.set_title("(b) Lonjakan Risiko Berdasarkan Frekuensi Transaksi 24 Jam")
    ax2.set_xlabel("Jumlah Transaksi per 24 Jam (tx_velocity_24h)")
    ax2.set_ylabel("Tingkat Risiko (%)")
    ax2.grid(axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_04_2_eda_temporal_velocity.png")

    results["bab4"] = {
        "channel_risk_pct": {k: round(float(v), 2) for k, v in ch_risk.items()},
        "velocity_risk_pct": {str(k): round(float(v), 2) for k, v in v_risk.items()},
        "tx_amount_p99": float(df_main["tx_amount_idr"].quantile(0.99)),
    }
    save_output("bab_04", (
        "Tingkat Risiko per Kanal Pembayaran:\n"
        + "\n".join(f"  - {k:10s}: {v:.2f}%" for k, v in ch_risk.items())
        + "\n\nTingkat Risiko per Kelompok Velocity 24 Jam:\n"
        + "\n".join(f"  - {k:5s} tx/24j : {v:.2f}%" for k, v in v_risk.items())
    ))

    # =========================================================================
    # BAB 5 & BAB 6: Temporal Split, Bukti Inflasi Leakage, & Multi-Modal Pipeline
    # =========================================================================
    print("=== 6. EKSPERIMEN BAB 5–6 (SPLIT TEMPORAL, BUKTI LEAKAGE, PIPELINE) ===")
    df_train, df_val = temporal_train_val_split(df_main, cutoff_date="2025-07-01")
    y_train = df_train["is_risk_event"].to_numpy()
    y_val = df_val["is_risk_event"].to_numpy()
    y_hold = df_holdout["is_risk_event"].to_numpy()

    # Eksperimen Bukti Leakage:
    # (1) Bersih (Temporal Split, tanpa leakage col)
    pipe_clean = build_full_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    pipe_clean.fit(df_train, y_train)
    p_clean = pipe_clean.predict_proba(df_val)[:, 1]
    m_clean = evaluate_binary_classification(y_val, p_clean, threshold=0.5)

    # (2) Bocor Target Leakage (kolom post_tx tidak dibuang!)
    leak_cols_demo = BASE_NUM_COLS + LEAKAGE_COLS
    X_tr_l = df_train[leak_cols_demo].fillna(df_train[leak_cols_demo].median())
    X_va_l = df_val[leak_cols_demo].fillna(df_train[leak_cols_demo].median())
    sc_l = StandardScaler()
    lr_leak = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr_leak.fit(sc_l.fit_transform(X_tr_l), y_train)
    p_leak = lr_leak.predict_proba(sc_l.transform(X_va_l))[:, 1]
    m_leak = evaluate_binary_classification(y_val, p_leak, threshold=0.5)

    # (3) Tanpa Teks vs Dengan Teks Multi-Modal (Bab 6)
    pipe_notxt = build_full_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), include_text=False)
    pipe_notxt.fit(df_train, y_train)
    p_notxt = pipe_notxt.predict_proba(df_val)[:, 1]
    m_notxt = evaluate_binary_classification(y_val, p_notxt, threshold=0.5)

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    labels_lk = ["Pipeline Bersih\n(Tanpa Fitur Teks)", "Pipeline Bersih\n(Multi-Modal + Teks)", "Pipeline BOCOR\n(+Kolom Post-Tx Leakage)"]
    roc_vals = [m_notxt["roc_auc"], m_clean["roc_auc"], m_leak["roc_auc"]]
    pr_vals = [m_notxt["pr_auc"], m_clean["pr_auc"], m_leak["pr_auc"]]
    x = np.arange(len(labels_lk))
    w = 0.34
    ax.bar(x - w / 2, roc_vals, w, label="ROC-AUC", color=NAVY)
    ax.bar(x + w / 2, pr_vals, w, label="PR-AUC", color=TEAL)
    for i in range(len(x)):
        ax.text(x[i] - w / 2, roc_vals[i] + 0.015, f"{roc_vals[i]:.3f}", ha="center", fontsize=8.3, fontweight="bold", color=NAVY)
        ax.text(x[i] + w / 2, pr_vals[i] + 0.015, f"{pr_vals[i]:.3f}", ha="center", fontsize=8.3, fontweight="bold", color=TEAL)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_lk)
    ax.set_ylabel("Skor Validasi Temporal")
    ax.set_title("Bukti Eksperimen: Inflasi Skor Palsu akibat Target Leakage vs Pipeline Multi-Modal Sah")
    ax.legend(loc="upper left")
    ax.grid(axis="y")
    save_fig(fig, "fig_05_2_leakage_impact.png")

    n_feat_out = pipe_clean.named_steps["prep"].transform(
        pipe_clean.named_steps["domain"].transform(df_train.iloc[:5])
    ).shape[1]

    results["bab5_6"] = {
        "n_train": int(len(df_train)),
        "n_val": int(len(df_val)),
        "train_risk_rate": round(float(y_train.mean()), 4),
        "val_risk_rate": round(float(y_val.mean()), 4),
        "leak_roc_auc": round(m_leak["roc_auc"], 4),
        "leak_pr_auc": round(m_leak["pr_auc"], 4),
        "notxt_roc_auc": round(m_notxt["roc_auc"], 4),
        "notxt_pr_auc": round(m_notxt["pr_auc"], 4),
        "multimodal_roc_auc": round(m_clean["roc_auc"], 4),
        "multimodal_pr_auc": round(m_clean["pr_auc"], 4),
        "n_features_after_prep": int(n_feat_out),
    }
    save_output("bab_05", (
        f"Temporal Split (Cutoff 2025-07-01):\n"
        f"  Train (2024-01 s.d. 2025-06): {len(df_train):,} baris (risk={y_train.mean():.2%})\n"
        f"  Val   (2025-07 s.d. 2025-12): {len(df_val):,} baris (risk={y_val.mean():.2%})\n"
        f"  Holdout Terkunci (Jan-Feb 2026): {len(df_holdout):,} baris\n\n"
        f"Eksperimen Bukti Target Leakage:\n"
        f"  - Model BOCOR (+post_tx cols) : ROC-AUC={m_leak['roc_auc']:.4f} | PR-AUC={m_leak['pr_auc']:.4f}  <-- SEMU!\n"
        f"  - Model BERSIH (Anti-Leakage) : ROC-AUC={m_clean['roc_auc']:.4f} | PR-AUC={m_clean['pr_auc']:.4f}"
    ))
    save_output("bab_06", (
        f"Dimensi Matriks Fitur Setelah ColumnTransformer Multi-Modal : {n_feat_out} kolom\n"
        f"  - Tanpa Fitur Teks (Tabular saja)     : ROC-AUC={m_notxt['roc_auc']:.4f} | PR-AUC={m_notxt['pr_auc']:.4f}\n"
        f"  - Dengan Fitur Teks (TF-IDF + SVD 6)  : ROC-AUC={m_clean['roc_auc']:.4f} | PR-AUC={m_clean['pr_auc']:.4f}\n"
        f"  - Peningkatan PR-AUC dari Multi-Modal : +{m_clean['pr_auc'] - m_notxt['pr_auc']:.4f}"
    ))

    # =========================================================================
    # BAB 7: Baseline & Learning Curve (Checkpoint Gate 1)
    # =========================================================================
    print("=== 7. EKSPERIMEN BAB 7 (BASELINE & LEARNING CURVE) ===")
    dummy = build_full_pipeline(DummyClassifier(strategy="prior"))
    dummy.fit(df_train, y_train)
    p_dum = dummy.predict_proba(df_val)[:, 1]
    m_dum = evaluate_binary_classification(y_val, p_dum, threshold=0.5)

    lr_base = build_full_pipeline(LogisticRegression(max_iter=1000, C=1.0, random_state=42))
    lr_base.fit(df_train, y_train)
    p_lr_base = lr_base.predict_proba(df_val)[:, 1]
    m_lr_base = evaluate_binary_classification(y_val, p_lr_base, threshold=0.5)
    ci_lr_pr = bootstrap_metric_ci(y_val, p_lr_base, average_precision_score)

    train_sizes, tr_scores, va_scores = learning_curve(
        build_full_pipeline(LogisticRegression(max_iter=800, random_state=42)),
        df_train, y_train,
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=42),
        scoring="average_precision",
        train_sizes=np.linspace(0.15, 1.0, 6),
        n_jobs=1,
    )

    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    ax.plot(train_sizes, tr_scores.mean(axis=1), "o-", color=NAVY, lw=2, label="Skor Latih (Train PR-AUC)")
    ax.fill_between(train_sizes, tr_scores.mean(axis=1) - tr_scores.std(axis=1),
                    tr_scores.mean(axis=1) + tr_scores.std(axis=1), color=NAVY, alpha=0.14)
    ax.plot(train_sizes, va_scores.mean(axis=1), "s-", color=TEAL, lw=2, label="Skor Validasi Silang (CV PR-AUC)")
    ax.fill_between(train_sizes, va_scores.mean(axis=1) - va_scores.std(axis=1),
                    va_scores.mean(axis=1) + va_scores.std(axis=1), color=TEAL, alpha=0.14)
    ax.axhline(y_train.mean(), color=AMBER, ls="--", lw=1.4, label=f"Dummy Prior Baseline ({y_train.mean():.3f})")
    ax.set_title("Kurva Belajar (Learning Curve) Baseline Logistic Regression — Diagnosis Bias–Variance")
    ax.set_xlabel("Jumlah Sampel Pelatihan")
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.legend(loc="lower right")
    ax.grid(True)
    save_fig(fig, "fig_07_1_learning_curve.png")

    results["bab7"] = {
        "dummy_roc_auc": round(m_dum["roc_auc"], 4),
        "dummy_pr_auc": round(m_dum["pr_auc"], 4),
        "logreg_roc_auc": round(m_lr_base["roc_auc"], 4),
        "logreg_pr_auc": round(m_lr_base["pr_auc"], 4),
        "logreg_brier": round(m_lr_base["brier"], 4),
        "logreg_pr_ci": [round(x, 4) for x in ci_lr_pr],
    }
    save_output("bab_07", (
        f"Benchmark Baseline (Validasi Temporal, n={len(df_val):,}):\n"
        f"  1. DummyClassifier (Prior)    : ROC-AUC={m_dum['roc_auc']:.4f} | PR-AUC={m_dum['pr_auc']:.4f} | Brier={m_dum['brier']:.4f}\n"
        f"  2. LogisticRegression Baseline: ROC-AUC={m_lr_base['roc_auc']:.4f} | PR-AUC={m_lr_base['pr_auc']:.4f} | Brier={m_lr_base['brier']:.4f}\n"
        f"     Bootstrap 95% CI PR-AUC    : [{ci_lr_pr[1]:.4f}, {ci_lr_pr[2]:.4f}]"
    ))

    # =========================================================================
    # BAB 8: Klasifikasi Imbalanced & Cost-Sensitive Threshold Tuning
    # =========================================================================
    print("=== 8. EKSPERIMEN BAB 8 (IMBALANCED & THRESHOLD TUNING) ===")
    fpr_lr, tpr_lr, _ = roc_curve(y_val, p_lr_base)
    prec_lr, rec_lr, _ = precision_recall_curve(y_val, p_lr_base)

    # Bandingkan default threshold 0.5 vs optimal bisnis
    best_th_lr, best_val_lr, th_grid, net_vals_lr = optimize_business_threshold(
        y_val, p_lr_base, df_val["tx_amount_idr"].to_numpy()
    )
    val_at_05 = expected_net_business_value(y_val, p_lr_base, df_val["tx_amount_idr"].to_numpy(), 0.50)
    m_lr_opt = evaluate_binary_classification(y_val, p_lr_base, threshold=best_th_lr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax1.plot(fpr_lr, tpr_lr, color=NAVY, lw=2, label=f"ROC Curve (AUC = {m_lr_base['roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], ls="--", color=SLATE, alpha=0.6)
    ax1.set_title("(a) Kurva ROC (Terlihat Optimis pada Data Timpang)")
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(loc="lower right")
    ax1.grid(True)

    ax2.plot(rec_lr, prec_lr, color=TEAL, lw=2, label=f"PR Curve (PR-AUC = {m_lr_base['pr_auc']:.3f})")
    ax2.axhline(y_val.mean(), color=AMBER, ls="--", lw=1.4, label=f"Baseline No-Skill ({y_val.mean():.3f})")
    ax2.set_title("(b) Kurva Precision–Recall (Lebih Jujur untuk Risiko 7,5%)")
    ax2.set_xlabel("Recall (Sensitivitas)")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="upper right")
    ax2.grid(True)
    fig.tight_layout()
    save_fig(fig, "fig_08_1_roc_vs_pr.png")

    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.plot(th_grid, net_vals_lr / 1e6, color=NAVY, lw=2.2, label="Net Financial Savings (Juta IDR)")
    ax.axvline(0.50, color=CRIMSON, ls="--", lw=1.5, label=f"Threshold Default 0,50 (Rp{val_at_05/1e6:,.1f} Jt)")
    ax.axvline(best_th_lr, color=TEAL, ls="-.", lw=1.8, label=f"Threshold Optimal {best_th_lr:.2f} (Rp{best_val_lr/1e6:,.1f} Jt)")
    ax.scatter([best_th_lr], [best_val_lr / 1e6], color=TEAL, s=60, zorder=5)
    ax.set_title("Optimasi Decision Threshold Berbasis Dampak Finansial Bersih (NusaPay)")
    ax.set_xlabel("Ambang Batas Probabilitas Keputusan (Decision Threshold)")
    ax.set_ylabel("Penghematan Kerugian Bersih (Juta IDR)")
    ax.legend(loc="lower left")
    ax.grid(True)
    save_fig(fig, "fig_08_2_threshold_business.png")

    results["bab8"] = {
        "default_th_05_f1": round(m_lr_base["f1"], 4),
        "default_th_05_recall": round(m_lr_base["recall"], 4),
        "default_th_05_savings_idr": round(val_at_05, 0),
        "opt_th": round(best_th_lr, 3),
        "opt_th_f1": round(m_lr_opt["f1"], 4),
        "opt_th_recall": round(m_lr_opt["recall"], 4),
        "opt_th_precision": round(m_lr_opt["precision"], 4),
        "opt_th_savings_idr": round(best_val_lr, 0),
        "savings_gain_idr": round(best_val_lr - val_at_05, 0),
    }
    save_output("bab_08", (
        f"Perbandingan Threshold Default (0,50) vs Cost-Sensitive Optimal ({best_th_lr:.2f}):\n"
        f"  - Default (0,50) : Recall={m_lr_base['recall']:.3f} | Precision={m_lr_base['precision']:.3f} | F1={m_lr_base['f1']:.3f} | Net Savings = Rp{val_at_05:,.0f}\n"
        f"  - Optimal ({best_th_lr:.2f}) : Recall={m_lr_opt['recall']:.3f} | Precision={m_lr_opt['precision']:.3f} | F1={m_lr_opt['f1']:.3f} | Net Savings = Rp{best_val_lr:,.0f}\n"
        f"  - Tambahan Penghematan Bisnis : +Rp{best_val_lr - val_at_05:,.0f}"
    ))

    # =========================================================================
    # BAB 9: Regresi Terapan (Expected Loss IDR) & Walk-Forward Temporal
    # =========================================================================
    print("=== 9. EKSPERIMEN BAB 9 (REGRESI EXPECTED LOSS & WALK-FORWARD) ===")
    y_tr_reg = df_train["expected_loss_idr"].to_numpy()
    y_va_reg = df_val["expected_loss_idr"].to_numpy()

    reg_ridge = build_full_pipeline(
        TransformedTargetRegressor(regressor=Ridge(alpha=10.0), func=np.log1p, inverse_func=np.expm1)
    )
    reg_hgb = build_full_pipeline(
        TransformedTargetRegressor(
            regressor=HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=220, random_state=42),
            func=np.log1p,
            inverse_func=np.expm1,
        )
    )
    reg_ridge.fit(df_train, y_tr_reg)
    reg_hgb.fit(df_train, y_tr_reg)
    pred_ridge = reg_ridge.predict(df_val)
    pred_hgb = reg_hgb.predict(df_val)
    m_reg_ridge = evaluate_regression(y_va_reg, pred_ridge)
    m_reg_hgb = evaluate_regression(y_va_reg, pred_hgb)

    # Walk-Forward 4-fold TimeSeriesSplit pada seluruh df_main
    tscv = TimeSeriesSplit(n_splits=4)
    wf_maes = []
    for f_i, (tr_i, va_i) in enumerate(tscv.split(df_main), 1):
        m_wf = build_full_pipeline(
            TransformedTargetRegressor(
                regressor=HistGradientBoostingRegressor(max_depth=5, learning_rate=0.06, max_iter=150, random_state=42),
                func=np.log1p, inverse_func=np.expm1,
            )
        )
        m_wf.fit(df_main.iloc[tr_i], df_main["expected_loss_idr"].iloc[tr_i])
        pr_wf = m_wf.predict(df_main.iloc[va_i])
        wf_maes.append(evaluate_regression(df_main["expected_loss_idr"].iloc[va_i], pr_wf)["mae"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    sample_idx = np.random.default_rng(42).choice(len(y_va_reg), size=600, replace=False)
    ax1.scatter(np.log10(y_va_reg[sample_idx]), np.log10(np.clip(pred_hgb[sample_idx], 1, None)),
                alpha=0.45, s=16, color=NAVY)
    lims = [3.2, 7.2]
    ax1.plot(lims, lims, "--", color=CRIMSON, lw=1.6, label="Ideal (y = y_hat)")
    ax1.set_xlim(lims); ax1.set_ylim(lims)
    ax1.set_title(f"(a) Aktual vs Prediksi Expected Loss (R² = {m_reg_hgb['r2']:.3f})")
    ax1.set_xlabel("log10(Expected Loss Aktual IDR)")
    ax1.set_ylabel("log10(Expected Loss Prediksi IDR)")
    ax1.legend()
    ax1.grid(True)

    ax2.bar([f"Fold {i}" for i in range(1, 5)], [v / 1e3 for v in wf_maes], color=TEAL, width=0.5)
    for i, v in enumerate(wf_maes):
        ax2.text(i, v / 1e3 + 3, f"Rp{v/1e3:,.1f}rb", ha="center", fontsize=8.3, fontweight="bold", color=SLATE)
    ax2.set_ylim(0, max(wf_maes) / 1e3 * 1.22)
    ax2.set_title("(b) Stabilitas MAE pada Walk-Forward TimeSeriesSplit")
    ax2.set_ylabel("MAE (Ribu IDR)")
    ax2.grid(axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_09_1_regression_walkforward.png")

    results["bab9"] = {
        "ridge": {k: round(v, 3) for k, v in m_reg_ridge.items()},
        "hgb_log": {k: round(v, 3) for k, v in m_reg_hgb.items()},
        "walk_forward_mae": [round(v, 1) for v in wf_maes],
    }
    save_output("bab_09", (
        f"Evaluasi Regresi Expected Loss (Target Kontinu IDR — TransformedTargetRegressor log1p):\n"
        f"  - Ridge Regression (log1p)     : MAE=Rp{m_reg_ridge['mae']:,.0f} | RMSE=Rp{m_reg_ridge['rmse']:,.0f} | R2={m_reg_ridge['r2']:.4f} | sMAPE={m_reg_ridge['smape_pct']:.2f}%\n"
        f"  - HistGradientBoosting (log1p) : MAE=Rp{m_reg_hgb['mae']:,.0f} | RMSE=Rp{m_reg_hgb['rmse']:,.0f} | R2={m_reg_hgb['r2']:.4f} | sMAPE={m_reg_hgb['smape_pct']:.2f}%\n"
        f"  - Walk-Forward 4-Fold MAE      : " + ", ".join(f"F{i}=Rp{v:,.0f}" for i, v in enumerate(wf_maes, 1))
    ))

    # =========================================================================
    # BAB 10: Benchmark Multi-Model SOTA Tabular (GBDT + Neural MLP)
    # =========================================================================
    print("=== 10. EKSPERIMEN BAB 10 (BENCHMARK SOTA TABULAR 7 MODEL) ===")
    models_spec = [
        ("LogisticReg", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ("RandomForest", RandomForestClassifier(n_estimators=220, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1)),
        ("HistGB", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=200, random_state=42)),
        ("XGBoost", xgb.XGBClassifier(n_estimators=240, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", random_state=42, n_jobs=2)),
        ("LightGBM", lgb.LGBMClassifier(n_estimators=240, num_leaves=31, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=42, verbose=-1, n_jobs=2)),
        ("CatBoost", CatBoostClassifier(iterations=320, depth=6, learning_rate=0.05, random_seed=42, verbose=0)),
        ("TabularMLP", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.02, early_stopping=True, max_iter=80, random_state=42)),
    ]

    bench_rows = []
    model_probs_val = {}
    fitted_pipes = {}
    for name, est in models_spec:
        pipe = build_full_pipeline(est)
        t0 = time.perf_counter()
        pipe.fit(df_train, y_train)
        fit_s = time.perf_counter() - t0
        prob = pipe.predict_proba(df_val)[:, 1]
        met = evaluate_binary_classification(y_val, prob, threshold=0.25)
        pr_mean, pr_lo, pr_hi = bootstrap_metric_ci(y_val, prob, average_precision_score, n_boot=300)
        bench_rows.append({
            "model": name,
            "roc_auc": round(met["roc_auc"], 4),
            "pr_auc": round(met["pr_auc"], 4),
            "pr_ci_lo": round(pr_lo, 4),
            "pr_ci_hi": round(pr_hi, 4),
            "brier": round(met["brier"], 4),
            "fit_sec": round(fit_s, 2),
        })
        model_probs_val[name] = prob
        fitted_pipes[name] = pipe
        print(f"    {name:14s}: PR-AUC={met['pr_auc']:.4f} [{pr_lo:.4f}, {pr_hi:.4f}] | ROC={met['roc_auc']:.4f} | {fit_s:.2f}s")

    bench_df = pd.DataFrame(bench_rows).sort_values("pr_auc", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    y_pos = np.arange(len(bench_df))
    xerr_lo = bench_df["pr_auc"] - bench_df["pr_ci_lo"]
    xerr_hi = bench_df["pr_ci_hi"] - bench_df["pr_auc"]
    cols_b = [TEAL if m in ("LightGBM", "XGBoost", "CatBoost") else (AMBER if m == "TabularMLP" else NAVY) for m in bench_df["model"]]
    ax1.barh(y_pos, bench_df["pr_auc"], xerr=[xerr_lo, xerr_hi], color=cols_b, height=0.58, capsize=3.5, error_kw={"ecolor": SLATE, "lw": 1.1})
    for i, row in bench_df.iterrows():
        ax1.text(row["pr_ci_hi"] + 0.012, i, f"{row['pr_auc']:.3f}", va="center", fontsize=8.3, fontweight="bold", color=SLATE)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(bench_df["model"])
    ax1.set_xlim(0.30, min(1.0, bench_df["pr_ci_hi"].max() + 0.12))
    ax1.set_title("(a) Benchmark PR-AUC + 95% Bootstrap CI (Validasi Temporal)")
    ax1.set_xlabel("PR-AUC (Average Precision)")
    ax1.grid(axis="x")

    ax2.barh(y_pos, bench_df["fit_sec"], color=NAVY, alpha=0.85, height=0.58)
    for i, row in bench_df.iterrows():
        ax2.text(row["fit_sec"] + 0.08, i, f"{row['fit_sec']:.2f}s", va="center", fontsize=8.2, color=SLATE)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(bench_df))
    ax2.set_xlim(0, bench_df["fit_sec"].max() * 1.25)
    ax2.set_title("(b) Waktu Pelatihan (Detik — CPU)")
    ax2.set_xlabel("Durasi Fit (detik)")
    ax2.grid(axis="x")
    fig.tight_layout()
    save_fig(fig, "fig_10_1_sota_benchmark.png")

    results["bab10"] = bench_df.sort_values("pr_auc", ascending=False).to_dict(orient="records")
    save_output("bab_10", (
        "Benchmark 7 Model Tabular Modern (Validasi Temporal NusaPay):\n"
        + bench_df.sort_values("pr_auc", ascending=False).to_string(index=False)
    ))

    # =========================================================================
    # BAB 11: HDBSCAN + UMAP, Isolation Forest + ECOD, & FP-Growth
    # =========================================================================
    print("=== 11. EKSPERIMEN BAB 11 (HDBSCAN/UMAP, ISOFOREST/ECOD, FP-GROWTH) ===")
    feat_unsup = ["tx_amount_idr", "utilization_ratio", "tx_velocity_24h", "late_payments_90d", "geo_distance_km", "account_age_days"]
    df_u = df_main.iloc[:2500].copy()
    X_u = df_u[feat_unsup].fillna(df_u[feat_unsup].median()).copy()
    X_u["tx_amount_idr"] = np.log1p(X_u["tx_amount_idr"])
    X_u["geo_distance_km"] = np.log1p(X_u["geo_distance_km"])
    X_u_sc = StandardScaler().fit_transform(X_u)

    reducer = umap.UMAP(n_neighbors=25, min_dist=0.15, random_state=42)
    emb = reducer.fit_transform(X_u_sc)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=85, min_samples=15)
    c_labels = clusterer.fit_predict(emb)
    n_clusters = len(set(c_labels)) - (1 if -1 in c_labels else 0)
    noise_pct = float(np.mean(c_labels == -1) * 100)
    non_noise = c_labels != -1
    sil_hdb = float(silhouette_score(emb[non_noise], c_labels[non_noise])) if n_clusters >= 2 else 0.0

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    palette_c = [NAVY, TEAL, AMBER, CRIMSON, "#6366F1", "#059669", "#7C3AED"]
    for cid in sorted(set(c_labels)):
        mask = c_labels == cid
        if cid == -1:
            ax.scatter(emb[mask, 0], emb[mask, 1], s=10, c="#94A3B8", alpha=0.45, label=f"Noise / Outlier ({mask.sum()})")
        else:
            ax.scatter(emb[mask, 0], emb[mask, 1], s=14, c=palette_c[cid % len(palette_c)], alpha=0.72, label=f"Segmen {cid} (n={mask.sum()})")
    ax.set_title(f"Segmentasi Perilaku Transaksi NusaPay dengan UMAP + HDBSCAN ({n_clusters} Segmen, Silhouette={sil_hdb:.3f})")
    ax.set_xlabel("Dimensi UMAP-1")
    ax.set_ylabel("Dimensi UMAP-2")
    ax.legend(loc="best", fontsize=7.8, ncol=2)
    ax.grid(True)
    save_fig(fig, "fig_11_1_umap_hdbscan.png")

    # Anomaly Detection: Isolation Forest vs ECOD (PyOD)
    X_ano_raw = df_main[feat_unsup].fillna(df_main[feat_unsup].median()).copy()
    X_ano_raw["tx_amount_idr"] = np.log1p(X_ano_raw["tx_amount_idr"])
    X_ano_raw["geo_distance_km"] = np.log1p(X_ano_raw["geo_distance_km"])
    X_ano_sc = StandardScaler().fit_transform(X_ano_raw)

    iso = IsolationForest(contamination=0.05, random_state=42)
    iso_pred = (iso.fit_predict(X_ano_sc) == -1).astype(int)
    iso_scores = -iso.decision_function(X_ano_sc)
    ecod = ECOD(contamination=0.05)
    ecod.fit(X_ano_sc)
    ecod_scores = ecod.decision_scores_
    ecod_pred = ecod.labels_

    iso_auc = float(roc_auc_score(df_main["is_risk_event"], iso_scores))
    ecod_auc = float(roc_auc_score(df_main["is_risk_event"], ecod_scores))
    risk_in_iso = float(df_main.loc[iso_pred == 1, "is_risk_event"].mean() * 100)
    risk_in_ecod = float(df_main.loc[ecod_pred == 1, "is_risk_event"].mean() * 100)

    # Association Rules: FP-Growth pada nusapay_merchant_baskets.csv
    baskets_list = df_baskets.groupby("basket_id")["service_item"].apply(list).tolist()
    te = TransactionEncoder()
    te_arr = te.fit_transform(baskets_list)
    df_te = pd.DataFrame(te_arr, columns=te.columns_)
    freq = fpgrowth(df_te, min_support=0.08, use_colnames=True)
    rules = association_rules(freq, metric="lift", min_threshold=1.2).sort_values("lift", ascending=False).reset_index(drop=True)
    top_rules = rules.head(8).copy()
    top_rules["ant"] = top_rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    top_rules["con"] = top_rules["consequents"].apply(lambda s: ", ".join(sorted(s)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1))
    cats_a = ["Rata-rata\nPopulasi", "Top 5% Anomali\nIsolation Forest", "Top 5% Anomali\nECOD (PyOD)"]
    vals_a = [df_main["is_risk_event"].mean() * 100, risk_in_iso, risk_in_ecod]
    ax1.bar(cats_a, vals_a, color=[SLATE, NAVY, TEAL], width=0.52)
    for i, v in enumerate(vals_a):
        ax1.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=SLATE)
    ax1.set_ylim(0, max(vals_a) * 1.22)
    ax1.set_title("(a) Konsentrasi Kasus Risiko pada Anomali Tanpa Label")
    ax1.set_ylabel("Proporsi Risiko Aktual (%)")
    ax1.grid(axis="y")

    sc_r = ax2.scatter(rules["support"], rules["confidence"], s=rules["lift"] * 55, c=rules["lift"], cmap="YlGnBu", edgecolors=NAVY, alpha=0.85)
    cbar = fig.colorbar(sc_r, ax=ax2)
    cbar.set_label("Lift")
    ax2.set_title("(b) Peta Aturan Asosiasi FP-Growth (Merchant Baskets)")
    ax2.set_xlabel("Support")
    ax2.set_ylabel("Confidence")
    ax2.grid(True)
    fig.tight_layout()
    save_fig(fig, "fig_11_2_anomaly_fpgrowth.png")

    results["bab11"] = {
        "hdbscan_clusters": int(n_clusters),
        "hdbscan_noise_pct": round(noise_pct, 2),
        "hdbscan_silhouette": round(sil_hdb, 4),
        "iso_unsupervised_roc_auc": round(iso_auc, 4),
        "ecod_unsupervised_roc_auc": round(ecod_auc, 4),
        "risk_rate_top5_iso_pct": round(risk_in_iso, 2),
        "risk_rate_top5_ecod_pct": round(risk_in_ecod, 2),
        "fpgrowth_n_rules": int(len(rules)),
        "top_rules": top_rules[["ant", "con", "support", "confidence", "lift"]].head(5).round(3).to_dict(orient="records"),
    }
    save_output("bab_11", (
        f"HDBSCAN + UMAP : {n_clusters} segmen utama | Noise = {noise_pct:.2f}% | Silhouette = {sil_hdb:.4f}\n"
        f"Anomaly Detection Tanpa Label (vs base rate {df_main['is_risk_event'].mean()*100:.2f}%):\n"
        f"  - Isolation Forest : ROC-AUC={iso_auc:.4f} | Risiko pada Top-5% Anomali = {risk_in_iso:.2f}%\n"
        f"  - ECOD (PyOD)      : ROC-AUC={ecod_auc:.4f} | Risiko pada Top-5% Anomali = {risk_in_ecod:.2f}%\n\n"
        f"Top 5 Aturan Asosiasi FP-Growth (n_rules={len(rules)}):\n"
        + top_rules[["ant", "con", "support", "confidence", "lift"]].head(5).round(3).to_string(index=False)
    ))

    # =========================================================================
    # BAB 12: Optuna Tuning, Kalibrasi, Conformal Prediction, & Uji Wilcoxon
    # =========================================================================
    print("=== 12. EKSPERIMEN BAB 12 (OPTUNA, KALIBRASI, CONFORMAL, WILCOXON) ===")
    # Pisahkan df_train -> train_inner + cal_set (kronologis) agar kalibrasi & conformal anti-leakage!
    df_tr_in, df_cal = temporal_train_val_split(df_train, cutoff_date="2025-03-01")
    y_tr_in = df_tr_in["is_risk_event"].to_numpy()
    y_cal = df_cal["is_risk_event"].to_numpy()

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 360),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "random_state": 42,
            "verbose": -1,
            "n_jobs": 2,
        }
        p = build_full_pipeline(lgb.LGBMClassifier(**params))
        p.fit(df_tr_in, y_tr_in)
        pr = p.predict_proba(df_cal)[:, 1]
        return float(average_precision_score(y_cal, pr))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=24)
    best_params = dict(study.best_params, random_state=42, verbose=-1, n_jobs=2)

    # Latih model tuned pada df_tr_in, kalibrasi pada df_cal
    lgb_raw = build_full_pipeline(lgb.LGBMClassifier(**best_params))
    lgb_raw.fit(df_tr_in, y_tr_in)
    p_val_raw = lgb_raw.predict_proba(df_val)[:, 1]
    m_raw = evaluate_binary_classification(y_val, p_val_raw, threshold=0.25)

    # Kalibrasi Isotonic memakai CalibratedClassifierCV pada seluruh df_train (cv=4)
    lgb_cal = CalibratedClassifierCV(
        estimator=build_full_pipeline(lgb.LGBMClassifier(**best_params)),
        method="isotonic",
        cv=4,
    )
    lgb_cal.fit(df_train, y_train)
    p_val_cal = lgb_cal.predict_proba(df_val)[:, 1]
    m_cal = evaluate_binary_classification(y_val, p_val_cal, threshold=0.25)

    # Optimasi threshold bisnis final pada validation set
    best_th_final, best_sav_val, _, _ = optimize_business_threshold(
        y_val, p_val_cal, df_val["tx_amount_idr"].to_numpy()
    )

    # Split Conformal Prediction (kalibrasi qhat pada df_cal memakai lgb_raw, evaluasi pada df_val)
    p_cal_raw = lgb_raw.predict_proba(df_cal)[:, 1]
    conf_val = split_conformal_binary(y_cal, p_cal_raw, p_val_raw, alpha=0.05)
    emp_cov = float(np.mean(np.where(y_val == 1, conf_val["include_1"], conf_val["include_0"])))

    # Uji Signifikansi Statistik (Paired Wilcoxon pada 8-fold GroupKFold berdasarkan user_id)
    gkf = GroupKFold(n_splits=8)
    scores_lr_cv, scores_lgb_cv = [], []
    for tr_i, va_i in gkf.split(df_main, df_main["is_risk_event"], groups=df_main["user_id"]):
        m1 = build_full_pipeline(LogisticRegression(max_iter=800, random_state=42))
        m2 = build_full_pipeline(lgb.LGBMClassifier(**best_params))
        m1.fit(df_main.iloc[tr_i], df_main["is_risk_event"].iloc[tr_i])
        m2.fit(df_main.iloc[tr_i], df_main["is_risk_event"].iloc[tr_i])
        scores_lr_cv.append(average_precision_score(df_main["is_risk_event"].iloc[va_i], m1.predict_proba(df_main.iloc[va_i])[:, 1]))
        scores_lgb_cv.append(average_precision_score(df_main["is_risk_event"].iloc[va_i], m2.predict_proba(df_main.iloc[va_i])[:, 1]))
    wilc = paired_wilcoxon_test(scores_lgb_cv, scores_lr_cv)

    # Fig 12.1: Optuna History & Parameter Importance
    trial_vals = [t.value for t in study.trials]
    best_so_far = np.maximum.accumulate(trial_vals)
    imp_dict = optuna.importance.get_param_importances(study)
    imp_k = list(imp_dict.keys())[:6][::-1]
    imp_v = [imp_dict[k] for k in imp_k]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax1.scatter(range(1, len(trial_vals) + 1), trial_vals, color=TEAL, alpha=0.65, s=26, label="Skor Trial")
    ax1.plot(range(1, len(best_so_far) + 1), best_so_far, color=NAVY, lw=2.2, label="Best-So-Far PR-AUC")
    ax1.set_title("(a) Riwayat Optimasi Bayesian Optuna (24 Trial)")
    ax1.set_xlabel("Nomor Trial")
    ax1.set_ylabel("PR-AUC Kalibrasi")
    ax1.legend()
    ax1.grid(True)

    ax2.barh(imp_k, imp_v, color=NAVY, height=0.55)
    for i, v in enumerate(imp_v):
        ax2.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8.2, color=SLATE, fontweight="bold")
    ax2.set_xlim(0, max(imp_v) * 1.25)
    ax2.set_title("(b) Kepentingan Hyperparameter (fANOVA)")
    ax2.set_xlabel("Skor Kepentingan Relatif")
    ax2.grid(axis="x")
    fig.tight_layout()
    save_fig(fig, "fig_12_1_optuna_tuning.png")

    # Fig 12.2: Reliability Diagram + Conformal Abstention Breakdown
    prob_true_raw, prob_pred_raw = calibration_curve(y_val, p_val_raw, n_bins=8, strategy="quantile")
    prob_true_cal, prob_pred_cal = calibration_curve(y_val, p_val_cal, n_bins=8, strategy="quantile")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax1.plot([0, 1], [0, 1], "--", color=SLATE, alpha=0.6, label="Kalibrasi Sempurna")
    ax1.plot(prob_pred_raw, prob_true_raw, "o-", color=AMBER, lw=1.8, label=f"Sebelum Kalibrasi (Brier={m_raw['brier']:.4f})")
    ax1.plot(prob_pred_cal, prob_true_cal, "s-", color=TEAL, lw=2.2, label=f"Sesudah Isotonic (Brier={m_cal['brier']:.4f})")
    ax1.set_title("(a) Reliability Diagram (Kalibrasi Probabilitas)")
    ax1.set_xlabel("Rata-rata Probabilitas Prediksi")
    ax1.set_ylabel("Proporsi Risiko Aktual")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.grid(True)

    c_cats = ["Yakin Aman\nSet {0}", "Ambigu (Abstain)\nHuman Review {0,1}", "Yakin Risiko\nSet {1}"]
    c_vals = [conf_val["confident_0_rate"] * 100, conf_val["abstain_rate"] * 100, conf_val["confident_1_rate"] * 100]
    ax2.bar(c_cats, c_vals, color=[TEAL, AMBER, CRIMSON], width=0.52)
    for i, v in enumerate(c_vals):
        ax2.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=SLATE)
    ax2.set_ylim(0, max(c_vals) * 1.18)
    ax2.set_title(f"(b) Split Conformal (alpha=0,05 | Cakupan Empiris={emp_cov:.1%})")
    ax2.set_ylabel("Proporsi Transaksi Validasi (%)")
    ax2.grid(axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_12_2_calibration_conformal.png")

    # Simpan artefak final bundle (juga melatih 1 pipeline clean full untuk SHAP)
    lgb_full_shap = build_full_pipeline(lgb.LGBMClassifier(**best_params))
    lgb_full_shap.fit(df_train, y_train)
    bundle = {
        "calibrated_pipeline": lgb_cal,
        "shap_pipeline": lgb_full_shap,
        "best_params": best_params,
        "business_threshold": best_th_final,
        "conformal_qhat": conf_val["qhat"],
    }
    joblib.dump(bundle, MOD_DIR / "nusapay_final_bundle.joblib")

    results["bab12"] = {
        "optuna_best_cal_pr_auc": round(float(study.best_value), 4),
        "best_params": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in study.best_params.items()},
        "val_raw_brier": round(m_raw["brier"], 4),
        "val_cal_brier": round(m_cal["brier"], 4),
        "val_cal_pr_auc": round(m_cal["pr_auc"], 4),
        "val_cal_roc_auc": round(m_cal["roc_auc"], 4),
        "business_threshold": round(best_th_final, 3),
        "val_net_savings_idr": round(best_sav_val, 0),
        "conformal_qhat": round(conf_val["qhat"], 4),
        "conformal_empirical_coverage": round(emp_cov, 4),
        "conformal_abstain_pct": round(conf_val["abstain_rate"] * 100, 2),
        "wilcoxon_lgb_vs_lr": {
            "lr_cv_mean": round(float(np.mean(scores_lr_cv)), 4),
            "lr_cv_sd": round(float(np.std(scores_lr_cv)), 4),
            "lgb_cv_mean": round(float(np.mean(scores_lgb_cv)), 4),
            "lgb_cv_sd": round(float(np.std(scores_lgb_cv)), 4),
            "pvalue": round(wilc["pvalue"], 5),
        },
    }
    save_output("bab_12", (
        f"Optuna Best Trial PR-AUC (Cal Set) : {study.best_value:.4f}\n"
        f"Kalibrasi Isotonic (Val Set)       : PR-AUC={m_cal['pr_auc']:.4f} | ROC-AUC={m_cal['roc_auc']:.4f} | Brier {m_raw['brier']:.4f} -> {m_cal['brier']:.4f}\n"
        f"Threshold Bisnis Optimal           : {best_th_final:.2f} (Net Savings = Rp{best_sav_val:,.0f})\n"
        f"Split Conformal (alpha=0,05)       : q_hat={conf_val['qhat']:.4f} | Cakupan Empiris={emp_cov:.2%} | Abstain={conf_val['abstain_rate']:.2%}\n"
        f"Uji Paired Wilcoxon (8-Fold GroupKFold user_id):\n"
        f"  - LogisticRegression : {np.mean(scores_lr_cv):.4f} +/- {np.std(scores_lr_cv):.4f}\n"
        f"  - LightGBM Tuned     : {np.mean(scores_lgb_cv):.4f} +/- {np.std(scores_lgb_cv):.4f}\n"
        f"  - Wilcoxon p-value   : {wilc['pvalue']:.5f}"
    ))

    # =========================================================================
    # BAB 13: Explainable AI (SHAP) & Audit Fairness
    # =========================================================================
    print("=== 13. EKSPERIMEN BAB 13 (SHAP & FAIRNESS AUDIT) ===")
    X_val_dom = lgb_full_shap.named_steps["domain"].transform(df_val)
    X_val_mat = lgb_full_shap.named_steps["prep"].transform(X_val_dom)
    feat_names = list(lgb_full_shap.named_steps["prep"].get_feature_names_out())
    clean_names = [f.replace("num__", "").replace("cat__", "").replace("txt__", "txt_") for f in feat_names]

    explainer = shap.TreeExplainer(lgb_full_shap.named_steps["model"])
    shap_vals = explainer.shap_values(X_val_mat[:500])
    if isinstance(shap_vals, list):
        sv = shap_vals[1]
    elif shap_vals.ndim == 3:
        sv = shap_vals[:, :, 1]
    else:
        sv = shap_vals

    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    top_idx = np.argsort(mean_abs_shap)[-10:]
    # Pilih 1 transaksi berisiko tertinggi untuk local explanation (Adverse Action)
    high_i = int(np.argmax(p_val_cal[:500]))
    sv_local = sv[high_i]
    top_loc_idx = np.argsort(np.abs(sv_local))[-8:]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    ax1.barh([clean_names[i] for i in top_idx], mean_abs_shap[top_idx], color=NAVY, height=0.6)
    for j, idx_f in enumerate(top_idx):
        ax1.text(mean_abs_shap[idx_f] + 0.01, j, f"{mean_abs_shap[idx_f]:.3f}", va="center", fontsize=8.0, color=SLATE)
    ax1.set_xlim(0, mean_abs_shap[top_idx].max() * 1.24)
    ax1.set_title("(a) Global SHAP Importance (Top 10 Fitur)")
    ax1.set_xlabel("Rata-rata |SHAP value| (dampak pada log-odds)")
    ax1.grid(axis="x")

    loc_vals = sv_local[top_loc_idx]
    loc_cols = [CRIMSON if v > 0 else TEAL for v in loc_vals]
    ax2.barh([clean_names[i] for i in top_loc_idx], loc_vals, color=loc_cols, height=0.6)
    ax2.axvline(0, color=SLATE, lw=1.0)
    ax2.set_title(f"(b) Local SHAP (Transaksi {df_val.iloc[high_i]['tx_id']}, p={p_val_cal[high_i]:.2%})")
    ax2.set_xlabel("Kontribusi SHAP (+ menaikkan risiko, - menurunkan)")
    ax2.grid(axis="x")
    fig.tight_layout()
    save_fig(fig, "fig_13_1_shap_global_local.png")

    # Audit Fairness per region_tier & age_group
    fair_reg = compute_fairness_by_group(df_val, y_val, p_val_cal, "region_tier", threshold=best_th_final)
    fair_age = compute_fairness_by_group(df_val, y_val, p_val_cal, "age_group", threshold=best_th_final)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    x1 = np.arange(len(fair_reg))
    ax1.bar(x1 - 0.18, fair_reg["recall_tpr"] * 100, 0.34, color=NAVY, label="Recall / TPR (%)")
    ax1.bar(x1 + 0.18, fair_reg["selection_rate"] * 100, 0.34, color=TEAL, label="Selection Rate (%)")
    ax1.set_xticks(x1); ax1.set_xticklabels(fair_reg["group"])
    ax1.set_title("(a) Audit Fairness Berdasarkan Wilayah (region_tier)")
    ax1.set_ylabel("Persentase (%)")
    ax1.legend()
    ax1.grid(axis="y")

    x2 = np.arange(len(fair_age))
    ax2.bar(x2 - 0.18, fair_age["recall_tpr"] * 100, 0.34, color=NAVY, label="Recall / TPR (%)")
    ax2.bar(x2 + 0.18, fair_age["selection_rate"] * 100, 0.34, color=AMBER, label="Selection Rate (%)")
    ax2.set_xticks(x2); ax2.set_xticklabels(fair_age["group"])
    ax2.set_title("(b) Audit Fairness Berdasarkan Kelompok Usia (age_group)")
    ax2.set_ylabel("Persentase (%)")
    ax2.legend()
    ax2.grid(axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_13_2_fairness_audit.png")

    top5_shap = [(clean_names[i], round(float(mean_abs_shap[i]), 4)) for i in top_idx[::-1][:5]]
    results["bab13"] = {
        "top5_shap": top5_shap,
        "local_tx_id": str(df_val.iloc[high_i]["tx_id"]),
        "local_prob": round(float(p_val_cal[high_i]), 4),
        "fairness_region": fair_reg.round(4).to_dict(orient="records"),
        "fairness_age": fair_age.round(4).to_dict(orient="records"),
    }
    save_output("bab_13", (
        "Top 5 Fitur Global SHAP (Rata-rata |SHAP|):\n"
        + "\n".join(f"  {i}. {k:28s}: {v:.4f}" for i, (k, v) in enumerate(top5_shap, 1))
        + f"\n\nContoh Adverse Action Explanation ({df_val.iloc[high_i]['tx_id']}, p={p_val_cal[high_i]:.2%}):\n"
        + "\n".join(f"  - {clean_names[idx]:26s}: {sv_local[idx]:+.4f}" for idx in top_loc_idx[::-1][:4])
        + "\n\nAudit Fairness Berdasarkan Wilayah (region_tier):\n"
        + fair_reg[["group", "n", "base_rate", "selection_rate", "recall_tpr", "disparate_impact_ratio"]].round(3).to_string(index=False)
    ))

    # =========================================================================
    # BAB 14: Evaluasi Holdout Terkunci (Gate 2), Drift Q2 (PSI/KS), & FastAPI Test
    # =========================================================================
    print("=== 14. EKSPERIMEN BAB 14 (HOLDOUT GATE 2, DRIFT Q2, & FASTAPI TEST) ===")
    p_hold = lgb_cal.predict_proba(df_holdout)[:, 1]
    m_hold = evaluate_binary_classification(y_hold, p_hold, threshold=best_th_final)
    ci_hold_pr = bootstrap_metric_ci(y_hold, p_hold, average_precision_score, n_boot=400)
    hold_savings = expected_net_business_value(y_hold, p_hold, df_holdout["tx_amount_idr"].to_numpy(), best_th_final)

    p_drift = lgb_cal.predict_proba(df_drift)[:, 1]
    m_drift = evaluate_binary_classification(df_drift["is_risk_event"].to_numpy(), p_drift, threshold=best_th_final)

    drift_cols = ["tx_amount_idr", "utilization_ratio", "tx_velocity_24h", "geo_distance_km", "account_age_days", "device_change_flag"]
    drift_df = compute_drift_report(df_train, df_drift, drift_cols)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1))
    d_cols = [CRIMSON if v >= 0.25 else (AMBER if v >= 0.10 else TEAL) for v in drift_df["psi"]]
    ax1.barh(drift_df["feature"][::-1], drift_df["psi"][::-1], color=d_cols[::-1], height=0.58)
    ax1.axvline(0.10, color=AMBER, ls="--", lw=1.3, label="Batas Waspada (0,10)")
    ax1.axvline(0.25, color=CRIMSON, ls="--", lw=1.5, label="Batas Kritis (0,25)")
    for i, v in enumerate(drift_df["psi"][::-1]):
        ax1.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.2, fontweight="bold", color=SLATE)
    ax1.set_xlim(0, max(0.32, drift_df["psi"].max() * 1.25))
    ax1.set_title("(a) Skor PSI Data Drift: Train 2024–2025 vs Produksi Q2 2026")
    ax1.set_xlabel("Population Stability Index (PSI)")
    ax1.legend(loc="lower right", fontsize=7.8)
    ax1.grid(axis="x")

    ax2.kde = None
    sns.kdeplot(np.log10(df_train["tx_amount_idr"]), ax=ax2, color=NAVY, lw=2, fill=True, alpha=0.22, label="Baseline (Train)")
    sns.kdeplot(np.log10(df_drift["tx_amount_idr"]), ax=ax2, color=CRIMSON, lw=2, fill=True, alpha=0.22, label="Produksi Q2 2026 (Drift)")
    ax2.set_title("(b) Pergeseran Distribusi log10(tx_amount_idr)")
    ax2.set_xlabel("log10(tx_amount_idr)")
    ax2.set_ylabel("Kepadatan Probabilitas")
    ax2.legend()
    ax2.grid(True)
    fig.tight_layout()
    save_fig(fig, "fig_14_2_drift_monitoring.png")

    # Uji langsung FastAPI endpoint via starlette TestClient (tanpa perlu server nyala!)
    from fastapi.testclient import TestClient
    from app.api_fastapi import app as fastapi_app
    client = TestClient(fastapi_app)
    api_resp = client.post("/predict", json={
        "tx_timestamp": "2026-01-15 23:20:00",
        "age_group": "25-34",
        "region_tier": "Tier-1",
        "device_os": "Android-Mid",
        "kyc_level": "Verified",
        "account_age_days": 120,
        "tx_amount_idr": 3800000,
        "credit_limit_idr": 5000000,
        "utilization_ratio": 0.85,
        "tx_velocity_24h": 7,
        "avg_tx_30d_idr": 520000,
        "merchant_category": "Electronics",
        "payment_channel": "BNPL-6M",
        "late_payments_90d": 2,
        "device_change_flag": 1,
        "geo_distance_km": 210.0,
        "tx_note_text": "verifikasi otp ulang perangkat baru lokasi berbeda",
    })
    api_json = api_resp.json()

    results["bab14"] = {
        "holdout": {
            "roc_auc": round(m_hold["roc_auc"], 4),
            "pr_auc": round(m_hold["pr_auc"], 4),
            "pr_ci": [round(x, 4) for x in ci_hold_pr],
            "brier": round(m_hold["brier"], 4),
            "recall": round(m_hold["recall"], 4),
            "precision": round(m_hold["precision"], 4),
            "f1": round(m_hold["f1"], 4),
            "net_savings_idr": round(hold_savings, 0),
        },
        "drift_q2_perf": {
            "roc_auc": round(m_drift["roc_auc"], 4),
            "pr_auc": round(m_drift["pr_auc"], 4),
            "brier": round(m_drift["brier"], 4),
        },
        "drift_table": drift_df.round(4).to_dict(orient="records"),
        "fastapi_sample_response": api_json,
    }
    save_output("bab_14", (
        f"Evaluasi Final Set Holdout Terkunci (Jan-Feb 2026, n={len(df_holdout):,}):\n"
        f"  ROC-AUC={m_hold['roc_auc']:.4f} | PR-AUC={m_hold['pr_auc']:.4f} (95% CI [{ci_hold_pr[1]:.4f}, {ci_hold_pr[2]:.4f}]) | Brier={m_hold['brier']:.4f}\n"
        f"  Recall={m_hold['recall']:.3f} | Precision={m_hold['precision']:.3f} | Net Savings = Rp{hold_savings:,.0f}\n\n"
        f"Monitoring Data Drift (Produksi Q2 2026 vs Baseline Train):\n"
        + drift_df[["feature", "psi", "ks_stat", "status"]].round(4).to_string(index=False)
        + f"\n\nUji Endpoint FastAPI POST /predict (HTTP {api_resp.status_code}):\n"
        + json.dumps(api_json, indent=2)
    ))

    (ART_DIR / "experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== SEMUA EKSPERIMEN BAB 1–14, 22 GRAFIK 300 DPI, & QR CODE SELESAI 100%! ===")


if __name__ == "__main__":
    run_all()
