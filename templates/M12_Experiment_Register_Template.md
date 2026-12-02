# Template M12 — Experiment Register (Fase 4–5: Modeling & Evaluation)

| Exp ID | Tanggal | Model / Pipeline | Fitur & Split | PR-AUC (CV mean ± SD) | ROC-AUC | Brier | Waktu (dtk) | Keputusan |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| EXP-001 | | DummyClassifier | Temporal Split | | | | | Baseline 0 |
| EXP-002 | | LogisticRegression | Temporal Split | | | | | Baseline 1 |
| EXP-003 | | LightGBM (Tuned) | Temporal Split | | | | | Kandidat Final |

## Catatan Uji Signifikansi & Kalibrasi
- Uji statistik yang digunakan (*Paired Wilcoxon / McNemar*):
- Nilai $p$ dan *Bootstrap 95% CI*:
- Metode kalibrasi (*Isotonic / Sigmoid*) & skor Brier sebelum vs sesudah:
- Parameter *Conformal Prediction* ($\alpha$, $\hat{q}$, tingkat *abstention*):
