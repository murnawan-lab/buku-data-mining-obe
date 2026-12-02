# Data Mining Berbasis Project

[![CI Experiments](https://github.com/murnawan-lab/buku-data-mining-obe/actions/workflows/ci.yml/badge.svg)](https://github.com/murnawan-lab/buku-data-mining-obe/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1B365D.svg)](https://www.python.org/)
[![CRISP-DM Modern](https://img.shields.io/badge/Metodologi-CRISP--DM%20Modern-0D6E6E.svg)](#peta-14-bab--notebook-colab)
[![Citation](https://img.shields.io/badge/Cite-CITATION.cff-B45309.svg)](CITATION.cff)

Repositori resmi pendamping buku ***Data Mining Berbasis Project: Panduan CRISP-DM Modern, Algoritma Mutakhir, dan Implementasi Capstone End-to-End untuk Praktisi, Peneliti, dan Perguruan Tinggi*** karya **Murnawan**.

- **Metodologi:** 6 Fase CRISP-DM Modern / CRISP-ML(Q) terstruktur menjadi **14 Bab** dengan **2 Checkpoint Gate** (*Design & Baseline Gate* dan *Production & Reproducibility Gate*).
- **Worked Capstone Utama:** **NusaPay Digital Finance — Fraud, BNPL Credit Risk & Merchant Intelligence** (data multi-modal tabular + temporal + teks ringan, kelas timpang, *expected loss*, *merchant baskets*, *holdout* terkunci, dan simulasi *data drift* Q2 2026) + **2 Studi Kasus Lintas Domain** (*MediCare Clinical Readmission* & *NusaMart E-Commerce Demand/Return*).
- **Stack Mutakhir 2025–2026:** `Polars`, `DuckDB`, `Parquet`, `scikit-learn` `Pipeline`/`ColumnTransformer`, `LightGBM`, `XGBoost`, `CatBoost`, `Tabular MLP` (+ resep Colab GPU `TabPFN v2`, *Nature* 2025), `HDBSCAN`, `UMAP`, `Isolation Forest`, `ECOD`, `FP-Growth`, `Optuna`, *Split Conformal Prediction*, `SHAP`, Audit *Fairness*, `FastAPI`, & `Streamlit`.

---

## Peta 14 Bab & Notebook 1-Klik (*Open in Google Colab*)

| Bagian / Fase CRISP-DM | Bab | Pokok Bahasan & Skrip Lokal | Google Colab (1-Klik) |
| :--- | :---: | :--- | :---: |
| **I. Business Understanding** | **1** | [CRISP-DM Modern & Matriks Biaya NusaPay](chapters/bab_01/bab_01_business_understanding.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_01/bab_01_business_understanding.ipynb) |
| | **2** | [Lingkungan Reproduksibel, Parquet, Polars, & DuckDB](chapters/bab_02/bab_02_reproducible_env_polars_duckdb.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_02/bab_02_reproducible_env_polars_duckdb.ipynb) |
| **II. Data Understanding** | **3** | [Audit 6 Dimensi Kualitas & Deteksi Target Leakage](chapters/bab_03/bab_03_data_understanding_leakage_audit.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_03/bab_03_data_understanding_leakage_audit.ipynb) |
| | **4** | [EDA Visual, Heavy-Tail, & Data Storytelling](chapters/bab_04/bab_04_eda_visual_storytelling.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_04/bab_04_eda_visual_storytelling.ipynb) |
| **III. Data Preparation** | **5** | [Pembersihan Data, Temporal Split, & Bukti Leakage](chapters/bab_05/bab_05_data_cleaning_temporal_split.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_05/bab_05_data_cleaning_temporal_split.ipynb) |
| | **6** | [Feature Engineering Multi-Modal & Pipeline](chapters/bab_06/bab_06_feature_engineering_multimodal_pipeline.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_06/bab_06_feature_engineering_multimodal_pipeline.ipynb) |
| **IV. Modeling** | **7** | [Baseline, Learning Curve, Bootstrap CI, & Gate 1](chapters/bab_07/bab_07_baseline_bias_variance_gate1.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_07/bab_07_baseline_bias_variance_gate1.ipynb) |
| | **8** | [Klasifikasi Imbalanced & Cost-Sensitive Threshold](chapters/bab_08/bab_08_imbalanced_threshold_optimization.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_08/bab_08_imbalanced_threshold_optimization.ipynb) |
| | **9** | [Regresi Expected Loss & Walk-Forward Temporal](chapters/bab_09/bab_09_regression_expected_loss_temporal.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_09/bab_09_regression_expected_loss_temporal.ipynb) |
| | **10** | [Benchmark SOTA: GBDT (XGB/LGBM/CatBoost) & MLP](chapters/bab_10/bab_10_sota_tabular_gbdt_neural_benchmark.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_10/bab_10_sota_tabular_gbdt_neural_benchmark.ipynb) |
| | **11** | [Unsupervised Modern: HDBSCAN, UMAP, ECOD, FP-Growth](chapters/bab_11/bab_11_hdbscan_umap_ecod_fpgrowth.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_11/bab_11_hdbscan_umap_ecod_fpgrowth.ipynb) |
| **V. Evaluation & XAI** | **12** | [Optuna, Kalibrasi, Split Conformal, & Wilcoxon](chapters/bab_12/bab_12_optuna_calibration_conformal.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_12/bab_12_optuna_calibration_conformal.ipynb) |
| | **13** | [SHAP Global/Lokal, Audit Fairness, & Model Card](chapters/bab_13/bab_13_shap_fairness_model_card.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_13/bab_13_shap_fairness_model_card.ipynb) |
| **VI. Deployment** | **14** | [FastAPI, Streamlit, Drift PSI/KS, Holdout, & Gate 2](chapters/bab_14/bab_14_deployment_drift_holdout_gate2.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_14/bab_14_deployment_drift_holdout_gate2.ipynb) |
| **Bonus Riset** | **GPU** | [Tabular Foundation Model: `TabPFN v2` (*Nature*, 2025)](bonus_case_studies/tabpfn_v2_colab_gpu_recipe.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/bonus_case_studies/tabpfn_v2_colab_gpu_recipe.ipynb) |

---

## Cara Cepat Menjalankan di Lokal (VS Code / Jupyter / Terminal)

```bash
git clone https://github.com/murnawan-lab/buku-data-mining-obe.git
cd buku-data-mining-obe
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Bangkitkan seluruh ekosistem dataset NusaPay & studi kasus lintas domain (seed=42)
python data/generate_nusapay_data.py
python bonus_case_studies/run_cross_domain_studies.py

# 2. Jalankan seluruh eksperimen Bab 1–14
python run_all_experiments.py

# 3. Jalankan prototipe demo (Bab 14)
streamlit run app/app_streamlit.py
# atau REST API:
uvicorn app.api_fastapi:app --reload
```

---

## Sitasi Ilmiah & Zenodo DOI
Gunakan tombol **"Cite this repository"** di bilah kanan GitHub (terhubung otomatis dengan [`CITATION.cff`](CITATION.cff)) untuk menyalin sitasi APA atau BibTeX secara instan:

```bibtex
@book{murnawan2026datamining,
  author    = {Murnawan},
  title     = {Data Mining Berbasis Project: Panduan CRISP-DM Modern, Algoritma Mutakhir, dan Implementasi Capstone End-to-End},
  year      = {2026},
  url       = {https://github.com/murnawan-lab/buku-data-mining-obe}
}
```

## Errata, Poster Cheatsheet, & Slide Mengajar Dosen
- **Poster *Wall Cheatsheet* A3 (300 DPI)** tersedia di `figures/Poster_Wall_Cheatsheet_Data_Mining_2026.pdf` (bebas dicetak dan dibagikan).
- **Errata & Pembaruan Pustaka:** [ERRATA.md](ERRATA.md).
- **Slide Mengajar Dosen (14 Deck `.pptx`) & Buku Pegangan Dosen OBE:** tersedia pada paket dosen resmi di arsip Google Drive `BUKU / Data Mining`.
