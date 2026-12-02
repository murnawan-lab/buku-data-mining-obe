#!/usr/bin/env python3
"""
Membangkitkan 14 skrip Python mandiri (.py) + 14 notebook Jupyter/Colab (.ipynb)
untuk chapters/bab_01 .. chapters/bab_14 serta notebook bonus TabPFN v2 & FT-Transformer.
Seluruh notebook mendukung mode Lokal maupun Google Colab (auto-clone repo bila di Colab).
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
CHAP_DIR = ROOT / "chapters"
BONUS_DIR = ROOT / "bonus_case_studies"

COLAB_BOOTSTRAP = '''# Bootstrap Otomatis (Mendukung Google Colab & Lokal VS Code/Jupyter)
import os, sys
from pathlib import Path

if "google.colab" in sys.modules:
    if not Path("buku-data-mining-obe").exists():
        !git clone --depth 1 https://github.com/murnawan-lab/buku-data-mining-obe.git
    os.chdir("buku-data-mining-obe")
    !pip install -q polars duckdb pyarrow lightgbm xgboost catboost optuna shap mlxtend umap-learn hdbscan pyod imbalanced-learn

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if not (ROOT / "data" / "processed" / "nusapay_bnpl_transactions.parquet").exists():
    from data.generate_nusapay_data import main as gen_data
    gen_data()
print("Workspace siap:", ROOT)
'''

CHAPTERS = [
    ("bab_01", "bab_01_business_understanding", "Bab 1 — Business Understanding & Matriks Biaya NusaPay",
     '''import pandas as pd
df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
print(f"Total transaksi : {len(df):,} | User unik: {df['user_id'].nunique():,} | Merchant: {df['merchant_id'].nunique()}")
print(f"Tingkat risiko  : {df['is_risk_event'].mean():.2%} ({int(df['is_risk_event'].sum())} kasus)")
print(f"Median nominal  : Rp{df['tx_amount_idr'].median():,.0f}")
print(f"Eksposur risiko : Rp{df.loc[df['is_risk_event']==1, 'tx_amount_idr'].sum():,.0f}")
'''),
    ("bab_02", "bab_02_reproducible_env_polars_duckdb", "Bab 2 — Lingkungan Reproduksibel, Parquet, Polars, & DuckDB",
     '''import time, pandas as pd, polars as pl, duckdb
csv_p = ROOT / "data/raw/nusapay_bnpl_transactions.csv"
pq_p  = ROOT / "data/processed/nusapay_bnpl_transactions.parquet"
t0 = time.perf_counter(); _ = pd.read_csv(csv_p); t_csv = (time.perf_counter()-t0)*1000
t0 = time.perf_counter(); _ = pl.read_parquet(pq_p); t_pl = (time.perf_counter()-t0)*1000
print(f"Ukuran: CSV={csv_p.stat().st_size/1024:.1f} KB vs Parquet={pq_p.stat().st_size/1024:.1f} KB")
print(f"Baca  : pandas CSV={t_csv:.1f} ms vs Polars Parquet={t_pl:.1f} ms")
res = duckdb.query(f"""
    SELECT payment_channel, COUNT(*) AS n_tx,
           ROUND(AVG(tx_amount_idr), 0) AS avg_idr,
           ROUND(AVG(is_risk_event)*100, 2) AS risk_pct
    FROM read_parquet('{pq_p}') GROUP BY payment_channel ORDER BY risk_pct DESC
""").df()
print(res.to_string(index=False))
'''),
    ("bab_03", "bab_03_data_understanding_leakage_audit", "Bab 3 — Audit Kualitas Data & Deteksi Target Leakage",
     '''import pandas as pd
df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
print("Missing (%):")
print((df.isna().mean()*100)[lambda s: s > 0].round(2))
cols = ["chargeback_flag_post_tx", "collection_attempts_post_due", "utilization_ratio", "late_payments_90d", "is_risk_event"]
print("\\nKorelasi terhadap target is_risk_event (waspadai kolom post_*):")
print(df[cols].corr()["is_risk_event"].drop("is_risk_event").round(4))
'''),
    ("bab_04", "bab_04_eda_visual_storytelling", "Bab 4 — Exploratory Data Analysis Visual & Hipotesis Fitur",
     '''import pandas as pd
df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
print("Risiko per kanal (%):")
print((df.groupby("payment_channel")["is_risk_event"].mean()*100).round(2))
df["vel_bin"] = pd.cut(df["tx_velocity_24h"], bins=[0,2,4,6,9,30], labels=["1-2","3-4","5-6","7-9","10+"])
print("\\nRisiko per frekuensi 24 jam (%):")
print((df.groupby("vel_bin", observed=False)["is_risk_event"].mean()*100).round(2))
'''),
    ("bab_05", "bab_05_data_cleaning_temporal_split", "Bab 5 — Pembersihan Data, Temporal Split, & Bukti Leakage",
     '''import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df, cutoff_date="2025-07-01")
pipe = build_full_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
pipe.fit(df_tr, df_tr["is_risk_event"])
prob = pipe.predict_proba(df_va)[:, 1]
print("Train:", len(df_tr), "| Val:", len(df_va))
print("Evaluasi Temporal Bersih:", evaluate_binary_classification(df_va["is_risk_event"], prob))
'''),
    ("bab_06", "bab_06_feature_engineering_multimodal_pipeline", "Bab 6 — Feature Engineering Multi-Modal (Tabular + Teks TF-IDF/SVD)",
     '''import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
for flag, label in [(False, "Tabular saja"), (True, "Multi-Modal (+Teks TF-IDF/SVD)")]:
    p = build_full_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), include_text=flag)
    p.fit(df_tr, df_tr["is_risk_event"])
    m = evaluate_binary_classification(df_va["is_risk_event"], p.predict_proba(df_va)[:, 1])
    print(f"{label:34s} -> ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}")
'''),
    ("bab_07", "bab_07_baseline_bias_variance_gate1", "Bab 7 — Baseline Model, Bootstrap CI, & Checkpoint Gate 1",
     '''import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification, bootstrap_metric_ci

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
for name, est in [("Dummy Prior", DummyClassifier(strategy="prior")), ("Logistic Baseline", LogisticRegression(max_iter=1000, random_state=42))]:
    p = build_full_pipeline(est).fit(df_tr, df_tr["is_risk_event"])
    prob = p.predict_proba(df_va)[:, 1]
    m = evaluate_binary_classification(df_va["is_risk_event"], prob)
    _, lo, hi = bootstrap_metric_ci(df_va["is_risk_event"], prob, average_precision_score)
    print(f"{name:18s} -> PR-AUC={m['pr_auc']:.4f} (95% CI [{lo:.4f}, {hi:.4f}]) | Brier={m['brier']:.4f}")
'''),
    ("bab_08", "bab_08_imbalanced_threshold_optimization", "Bab 8 — Klasifikasi Imbalanced & Cost-Sensitive Threshold Tuning",
     '''import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, optimize_business_threshold, expected_net_business_value

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
p = build_full_pipeline(LogisticRegression(max_iter=1000, random_state=42)).fit(df_tr, df_tr["is_risk_event"])
prob = p.predict_proba(df_va)[:, 1]
sav_def = expected_net_business_value(df_va["is_risk_event"], prob, df_va["tx_amount_idr"], 0.50)
th_opt, sav_opt, _, _ = optimize_business_threshold(df_va["is_risk_event"], prob, df_va["tx_amount_idr"])
print(f"Threshold 0.50 -> Net Savings Rp{sav_def:,.0f}")
print(f"Threshold {th_opt:.2f} -> Net Savings Rp{sav_opt:,.0f} (Selisih +Rp{sav_opt-sav_def:,.0f})")
'''),
    ("bab_09", "bab_09_regression_expected_loss_temporal", "Bab 9 — Regresi Expected Loss (Log-Target) & Walk-Forward Validation",
     '''import numpy as np, pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_regression

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
reg = build_full_pipeline(TransformedTargetRegressor(
    regressor=HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=220, random_state=42),
    func=np.log1p, inverse_func=np.expm1
))
reg.fit(df_tr, df_tr["expected_loss_idr"])
pred = reg.predict(df_va)
print("Evaluasi Regresi Expected Loss:", evaluate_regression(df_va["expected_loss_idr"], pred))
'''),
    ("bab_10", "bab_10_sota_tabular_gbdt_neural_benchmark", "Bab 10 — Benchmark SOTA Tabular: GBDT (XGB/LGBM/CatBoost) vs Tabular MLP",
     '''import time, pandas as pd, lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
models = [
    ("RandomForest", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)),
    ("HistGB", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=200, random_state=42)),
    ("XGBoost", xgb.XGBClassifier(n_estimators=220, max_depth=5, learning_rate=0.05, eval_metric="logloss", random_state=42)),
    ("LightGBM", lgb.LGBMClassifier(n_estimators=220, num_leaves=31, learning_rate=0.05, random_state=42, verbose=-1)),
    ("CatBoost", CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, random_seed=42, verbose=0)),
    ("TabularMLP", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.02, early_stopping=True, max_iter=80, random_state=42)),
]
for name, est in models:
    t0 = time.perf_counter()
    p = build_full_pipeline(est).fit(df_tr, df_tr["is_risk_event"])
    dt = time.perf_counter() - t0
    m = evaluate_binary_classification(df_va["is_risk_event"], p.predict_proba(df_va)[:, 1])
    print(f"{name:14s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | Brier={m['brier']:.4f} | {dt:.2f}s")
'''),
    ("bab_11", "bab_11_hdbscan_umap_ecod_fpgrowth", "Bab 11 — Unsupervised Modern: HDBSCAN+UMAP, Isolation Forest+ECOD, & FP-Growth",
     '''import numpy as np, pandas as pd, umap, hdbscan
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from pyod.models.ecod import ECOD
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
cols = ["tx_amount_idr", "utilization_ratio", "tx_velocity_24h", "late_payments_90d", "geo_distance_km", "account_age_days"]
X = df[cols].fillna(df[cols].median()).copy()
X["tx_amount_idr"] = np.log1p(X["tx_amount_idr"])
X["geo_distance_km"] = np.log1p(X["geo_distance_km"])
X_sc = StandardScaler().fit_transform(X)

iso = IsolationForest(contamination=0.05, random_state=42).fit(X_sc)
ecod = ECOD(contamination=0.05).fit(X_sc)
print(f"Anomaly AUC -> IsolationForest={roc_auc_score(df['is_risk_event'], -iso.decision_function(X_sc)):.4f} | ECOD={roc_auc_score(df['is_risk_event'], ecod.decision_scores_):.4f}")

baskets = pd.read_csv(ROOT / "data/raw/nusapay_merchant_baskets.csv").groupby("basket_id")["service_item"].apply(list).tolist()
te = TransactionEncoder()
df_te = pd.DataFrame(te.fit_transform(baskets), columns=te.columns_)
rules = association_rules(fpgrowth(df_te, min_support=0.08, use_colnames=True), metric="lift", min_threshold=1.2)
print("Top 5 FP-Growth Rules:")
print(rules.sort_values("lift", ascending=False)[["antecedents", "consequents", "support", "confidence", "lift"]].head(5))
'''),
    ("bab_12", "bab_12_optuna_calibration_conformal", "Bab 12 — Optuna, Kalibrasi Probabilitas, Split Conformal Prediction, & Uji Statistik",
     '''import optuna, pandas as pd, lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification, split_conformal_binary

optuna.logging.set_verbosity(optuna.logging.WARNING)
df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
df_in, df_cal = temporal_train_val_split(df_tr, cutoff_date="2025-03-01")

def obj(trial):
    est = lgb.LGBMClassifier(
        n_estimators=trial.suggest_int("n_estimators", 120, 320),
        num_leaves=trial.suggest_int("num_leaves", 15, 55),
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
        random_state=42, verbose=-1
    )
    p = build_full_pipeline(est).fit(df_in, df_in["is_risk_event"])
    return average_precision_score(df_cal["is_risk_event"], p.predict_proba(df_cal)[:, 1])

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(obj, n_trials=12)
best_est = lgb.LGBMClassifier(**study.best_params, random_state=42, verbose=-1)
raw_p = build_full_pipeline(best_est).fit(df_in, df_in["is_risk_event"])
conf = split_conformal_binary(df_cal["is_risk_event"], raw_p.predict_proba(df_cal)[:, 1], raw_p.predict_proba(df_va)[:, 1], alpha=0.05)
print("Optuna Best PR-AUC:", round(study.best_value, 4))
print("Conformal q_hat:", round(conf["qhat"], 4), "| Abstain (Human Review):", f"{conf['abstain_rate']:.2%}")
'''),
    ("bab_13", "bab_13_shap_fairness_model_card", "Bab 13 — Explainable AI (SHAP), Audit Fairness, & Model Card",
     '''import numpy as np, pandas as pd, lightgbm as lgb, shap
from src.features import build_full_pipeline
from src.metrics_and_validation import temporal_train_val_split, compute_fairness_by_group

df = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, df_va = temporal_train_val_split(df)
pipe = build_full_pipeline(lgb.LGBMClassifier(n_estimators=220, learning_rate=0.05, random_state=42, verbose=-1)).fit(df_tr, df_tr["is_risk_event"])
X_mat = pipe.named_steps["prep"].transform(pipe.named_steps["domain"].transform(df_va.iloc[:300]))
names = [c.split("__")[-1] for c in pipe.named_steps["prep"].get_feature_names_out()]
sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(X_mat)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
top5 = np.argsort(np.mean(np.abs(sv), axis=0))[-5:][::-1]
print("Top 5 Fitur Global SHAP:", [(names[i], round(float(np.mean(np.abs(sv[:, i]))), 4)) for i in top5])
print("\\nAudit Fairness per Region Tier:")
print(compute_fairness_by_group(df_va, df_va["is_risk_event"], pipe.predict_proba(df_va)[:, 1], "region_tier", threshold=0.20).round(3).to_string(index=False))
'''),
    ("bab_14", "bab_14_deployment_drift_holdout_gate2", "Bab 14 — Evaluasi Holdout Terkunci, Monitoring Drift (PSI/KS), & Checkpoint Gate 2",
     '''import joblib, pandas as pd
from src.metrics_and_validation import temporal_train_val_split, evaluate_binary_classification, compute_drift_report

df_main = pd.read_parquet(ROOT / "data/processed/nusapay_bnpl_transactions.parquet")
df_tr, _ = temporal_train_val_split(df_main)
df_hold = pd.read_parquet(ROOT / "data/processed/nusapay_holdout_locked.parquet")
df_drift = pd.read_parquet(ROOT / "data/processed/nusapay_q2_drift_sim.parquet")

bundle_p = ROOT / "models/nusapay_final_bundle.joblib"
if bundle_p.exists():
    b = joblib.load(bundle_p)
    m_h = evaluate_binary_classification(df_hold["is_risk_event"], b["calibrated_pipeline"].predict_proba(df_hold)[:, 1], b["business_threshold"])
    print("Evaluasi Holdout Terkunci:", m_h)

cols = ["tx_amount_idr", "utilization_ratio", "tx_velocity_24h", "geo_distance_km", "account_age_days"]
print("\\nLaporan Data Drift (Train vs Produksi Q2 2026):")
print(compute_drift_report(df_tr, df_drift, cols)[["feature", "psi", "ks_stat", "status"]].round(4).to_string(index=False))
'''),
]


def main():
    for folder, fname, title, code in CHAPTERS:
        d = CHAP_DIR / folder
        d.mkdir(parents=True, exist_ok=True)
        # 1. File .py
        py_content = (
            f'#!/usr/bin/env python3\n"""{title}\nRepositori: https://github.com/murnawan-lab/buku-data-mining-obe"""\n\n'
            f'import sys\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[2]\n'
            f'if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\n\n'
            f'{code}'
        )
        (d / f"{fname}.py").write_text(py_content, encoding="utf-8")

        # 2. Notebook .ipynb (valid nbformat v4)
        nb = nbf.v4.new_notebook()
        nb.cells = [
            nbf.v4.new_markdown_cell(
                f"# {title}\n\n"
                f"Pendamping resmi buku ***Data Mining Berbasis Project*** karya **Murnawan**.\n"
                f"Repositori GitHub: https://github.com/murnawan-lab/buku-data-mining-obe"
            ),
            nbf.v4.new_code_cell(COLAB_BOOTSTRAP),
            nbf.v4.new_code_cell(code),
        ]
        nbf.write(nb, str(d / f"{fname}.ipynb"))

    # Bonus Colab GPU notebook untuk TabPFN v2 & FT-Transformer
    BONUS_DIR.mkdir(parents=True, exist_ok=True)
    nb_b = nbf.v4.new_notebook()
    nb_b.cells = [
        nbf.v4.new_markdown_cell(
            "# Bonus Riset Bab 10: Eksperimen *Tabular Foundation Model* (`TabPFN v2`, Nature 2025)\n\n"
            "Notebook ini dirancang dijalankan di **Google Colab (Runtime GPU T4)** untuk membandingkan `TabPFN v2` "
            "(Hollmann et al., *Nature*, 2025) melawan `LightGBM` pada sampel data NusaPay (<= 10.000 baris)."
        ),
        nbf.v4.new_code_cell(
            "# Instalasi TabPFN pada Google Colab GPU\n"
            "!pip install -q tabpfn lightgbm scikit-learn pyarrow\n"
            "!git clone --depth 1 https://github.com/murnawan-lab/buku-data-mining-obe.git\n"
            "%cd buku-data-mining-obe\n"
            "!python data/generate_nusapay_data.py"
        ),
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "from sklearn.metrics import average_precision_score, roc_auc_score\n"
            "from tabpfn import TabPFNClassifier\n"
            "from src.features import NusaPayDomainFeatures, build_preprocessor\n"
            "from src.metrics_and_validation import temporal_train_val_split\n\n"
            "df = pd.read_parquet('data/processed/nusapay_bnpl_transactions.parquet')\n"
            "df_tr, df_va = temporal_train_val_split(df)\n"
            "dom = NusaPayDomainFeatures()\n"
            "prep = build_preprocessor(include_text=False, scale_numeric=False)\n"
            "X_tr = prep.fit_transform(dom.transform(df_tr))\n"
            "X_va = prep.transform(dom.transform(df_va))\n\n"
            "clf = TabPFNClassifier(device='cuda')  # atau 'cpu' untuk uji kecil\n"
            "clf.fit(X_tr[:3000], df_tr['is_risk_event'].iloc[:3000])\n"
            "prob = clf.predict_proba(X_va)[:, 1]\n"
            "print(f'TabPFN v2 -> ROC-AUC={roc_auc_score(df_va[\"is_risk_event\"], prob):.4f} | PR-AUC={average_precision_score(df_va[\"is_risk_event\"], prob):.4f}')"
        ),
    ]
    nbf.write(nb_b, str(BONUS_DIR / "tabpfn_v2_colab_gpu_recipe.ipynb"))
    print("Berhasil membangkitkan 14 skrip .py, 14 notebook .ipynb, dan 1 bonus notebook TabPFN v2!")


if __name__ == "__main__":
    main()
