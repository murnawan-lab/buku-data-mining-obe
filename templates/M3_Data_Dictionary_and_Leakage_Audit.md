# Template M3 — Data Dictionary & Leakage Audit (Fase 2: Data Understanding)

| Kolom | Tipe | Rentang / Nilai Valid | % Missing | Tersedia Saat Keputusan? | Risiko Leakage | Keputusan |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `tx_id` | string | unik | 0% | Ya | ID saja | Drop saat modeling |
| `chargeback_flag_post_tx` | int (0/1) | {0,1} | 0% | **TIDAK (pasca-kejadian)** | **KRITIS** | **WAJIB DROP** |

## Ringkasan Audit 6 Dimensi Kualitas
1. **Completeness:**
2. **Validity:**
3. **Uniqueness:**
4. **Consistency:**
5. **Timeliness:**
6. **Accuracy / Anomaly:**
