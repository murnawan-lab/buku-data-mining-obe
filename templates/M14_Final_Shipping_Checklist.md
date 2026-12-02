# Template M14 — Final Shipping & Reproducibility Checklist (Checkpoint Gate 2)

- [ ] **Clean-Run Verified:** Seluruh skrip/notebook berjalan dari awal sampai akhir tanpa galat pada lingkungan bersih (`seed=42`).
- [ ] **Zero Data Leakage:** Tidak ada kolom pasca-kejadian; seluruh imputasi, *scaling*, *encoding*, dan *TF-IDF/SVD* dibungkus di dalam `Pipeline`.
- [ ] **Holdout Discipline:** Set `holdout_locked` hanya dibuka satu kali pada evaluasi final setelah keputusan model & *threshold* dikunci.
- [ ] **Statistical Rigor:** Metrik dilaporkan beserta *95% Bootstrap CI* dan uji signifikansi terhadap *baseline*.
- [ ] **Explainability & Fairness:** Grafik *SHAP* global/lokal, audit *fairness* subkelompok, dan *Model Card* lengkap tersedia.
- [ ] **Deployment & Drift Ready:** Prototipe `FastAPI`/`Streamlit` lulus uji skema input, dan ambang batas peringatan *PSI Drift* (`>= 0.25`) telah ditetapkan.
