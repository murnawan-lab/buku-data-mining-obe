# Template M1 — Project Charter (Fase 1: Business Understanding)

- **Nama Proyek:**
- **Tim / Peneliti:**
- **Tanggal & Versi:**

## 1. Masalah Bisnis & Keputusan yang Didukung
- Keputusan operasional apa yang akan diubah oleh model?
- Siapa pemilik keputusan (*decision owner*)?

## 2. Formulasi Task Data Mining
- **Unit Analisis:** (mis. satu baris = satu transaksi `tx_id` oleh `user_id` pada `tx_timestamp`)
- **Target Utama:** (biner / kontinu / tanpa label)
- **Waktu Keputusan (*Decision Time*):** fitur apa saja yang **sudah tersedia** sebelum keputusan diambil?

## 3. Matriks Biaya & Kriteria Keberhasilan
- **Metrik Teknis Utama:** (mis. PR-AUC, Brier Score, MAE)
- **Metrik Bisnis Utama:** (mis. *Expected Net Savings* dalam IDR)
- **Baseline Minimum:** (mis. `DummyClassifier` + `LogisticRegression`)
- **Syarat Lolos Gate:**

## 4. Risiko, Batasan, & Etika
- Risiko *data leakage* (kolom pasca-kejadian yang wajib dibuang):
- Risiko *fairness/bias* (atribut sensitif yang wajib diaudit):
- Batasan klaim (prediksi ≠ kausalitas):
