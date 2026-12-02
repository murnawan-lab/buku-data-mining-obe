# Data Mining Berbasis Project

Repositori resmi pendamping buku ***Data Mining Berbasis Project: Panduan CRISP-DM Modern, Algoritma Mutakhir, dan Implementasi Capstone End-to-End*** karya **Murnawan**.

- **Standar Metodologi:** 6 Fase CRISP-DM Modern / CRISP-ML(Q) — terstruktur ke dalam **14 Bab** dengan **2 Checkpoint Gate** (*Design & Baseline Gate* dan *Production & Reproducibility Gate*).
- **Worked Capstone Utama:** **NusaPay Digital Finance — Fraud, BNPL Credit Risk & Merchant Intelligence** (data multi-modal tabular + temporal + teks ringan, kelas timpang ~7,5%, jebakan *data leakage* realistis, *expected loss*, *merchant baskets*, serta simulasi *data drift* Q2 2026).
- **Stack Modern 2025–2026:** `Polars`, `DuckDB`, `Parquet`, `scikit-learn` `Pipeline`/`ColumnTransformer`, `LightGBM`, `XGBoost`, `CatBoost`, `Tabular MLP` (+ resep Colab GPU `TabPFN v2` & `FT-Transformer`), `HDBSCAN`, `UMAP`, `Isolation Forest`, `ECOD`, `FP-Growth`, `Optuna`, *Split Conformal Prediction*, `SHAP`, Audit *Fairness*, `FastAPI`, & `Streamlit`.

---

## Cara Cepat Menjalankan

### A. Lokal (VS Code / Jupyter / Terminal)
```bash
git clone https://github.com/murnawan-lab/buku-data-mining-obe.git
cd buku-data-mining-obe
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Bangkitkan seluruh ekosistem dataset NusaPay (deterministik seed=42)
python data/generate_nusapay_data.py

# 2. Jalankan seluruh eksperimen Bab 1–14 (memverifikasi angka & artefak buku)
python run_all_experiments.py

# 3. Jalankan prototipe aplikasi demo (Bab 14)
streamlit run app/app_streamlit.py
# atau REST API:
uvicorn app.api_fastapi:app --reload
```

### B. Google Colab (Tanpa Instalasi Lokal)
Setiap bab di direktori `chapters/bab_01` s.d. `chapters/bab_14` dilengkapi file `.ipynb` yang dapat dibuka langsung di Google Colab:
`https://colab.research.google.com/github/murnawan-lab/buku-data-mining-obe/blob/main/chapters/bab_01/bab_01_business_understanding.ipynb`

---

## Struktur Repositori

```text
buku-data-mining-obe/
├── data/
│   ├── generate_nusapay_data.py      # Generator deterministik (seed=42)
│   ├── raw/                          # CSV mentah (transaksi, holdout, drift, baskets)
│   └── processed/                    # Parquet terkompresi siap DuckDB & Polars
├── src/
│   ├── features.py                   # Pipeline multi-modal anti-leakage
│   └── metrics_and_validation.py     # Split temporal, Conformal, Fairness, PSI/KS Drift
├── chapters/
│   ├── bab_01/ ... bab_14/           # Skrip .py & notebook .ipynb teruji per bab
├── app/
│   ├── api_fastapi.py                # Prototipe REST API + Pydantic
│   └── app_streamlit.py              # Demo interaktif risiko & Conformal
├── templates/                        # Template Project Charter, Model Card, Register
├── bonus_case_studies/               # Ruang pembaruan studi kasus tambahan
├── ERRATA.md                         # Catatan koreksi & pembaruan pustaka
└── requirements.txt                  # Daftar dependensi terverifikasi
```

---

## Errata & Pembaruan
Pembaruan versi pustaka, koreksi cetak (*errata*), dan bonus studi kasus dipublikasikan berkala di [ERRATA.md](ERRATA.md) dan direktori [`bonus_case_studies/`](bonus_case_studies/).

## Lisensi & Sitasi
Kode sumber dalam repositori ini disediakan untuk keperluan pembelajaran, riset, dan praktik profesional. Bila mengadopsi protokol eksperimen atau kode pada publikasi ilmiah/skripsi/tesis, silakan sitasi:
> Murnawan. (2026). *Data Mining Berbasis Project: Panduan CRISP-DM Modern, Algoritma Mutakhir, dan Implementasi Capstone End-to-End*. Repositori resmi: https://github.com/murnawan-lab/buku-data-mining-obe
