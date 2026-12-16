import json
import hashlib
import duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from compute_request import compute_request_features, INCOME_WINSOR_CAP, DAYS_EMPLOYED_SENTINEL, CATEGORICAL_COLS

SQL_PATH = Path("src/features/extract_history.sql")
RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
DEMO_DIR = Path("data/demo")
ARTIFACT_DIR = Path("artifacts")


def get_history_query(app_source: str, where_clause: str = "") -> str:
    sql_template = SQL_PATH.read_text(encoding="utf-8")
    return sql_template.format(
        app_table=app_source,
        bb_table=f"read_csv_auto('{(RAW_DIR / 'bureau_balance.csv').as_posix()}')",
        bureau_table=f"read_csv_auto('{(RAW_DIR / 'bureau.csv').as_posix()}')",
        prev_table=f"read_csv_auto('{(RAW_DIR / 'previous_application.csv').as_posix()}')",
        inst_table=f"read_csv_auto('{(RAW_DIR / 'installments_payments.csv').as_posix()}')",
        pos_table=f"read_csv_auto('{(RAW_DIR / 'POS_CASH_balance.csv').as_posix()}')",
        cc_table=f"read_csv_auto('{(RAW_DIR / 'credit_card_balance.csv').as_posix()}')",
        where_clause=where_clause,
    )


def build_all() -> None:
    print("=" * 76)
    print("PHASE 4.5: TWO-LAYER FEATURE STORE, RECENCY/VELOCITY & VALUE PARITY AUDIT")
    print("=" * 76)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    train_app_path = PROC_DIR / "app_train.parquet"
    test_app_path = PROC_DIR / "app_test.parquet"
    demo_db_path = DEMO_DIR / "aa_store.duckdb"

    con = duckdb.connect()

    # 1. Build Train Set (70% Split)
    print("\n[1/4] Building Train features (Layer-1 History + Layer-2 Request)...")
    train_app = pd.read_parquet(train_app_path)
    train_hist = con.execute(get_history_query(f"read_parquet('{train_app_path.as_posix()}')")).df()
    train_features = compute_request_features(train_app, train_hist)
    train_features["TARGET"] = train_app["TARGET"].values
    # Keep CODE_GENDER strictly as an audit-only column (excluded from model training)
    train_features["AUDIT_CODE_GENDER"] = train_app["CODE_GENDER"].fillna("Unknown").astype(str).values
    train_features.to_parquet(PROC_DIR / "features_train.parquet", index=False)
    print(f"      -> Saved features_train.parquet: {train_features.shape[0]:,} rows x {train_features.shape[1]} cols")

    # 2. Build Holdout Test Set (20% Split)
    print("\n[2/4] Building Holdout Test features...")
    test_app = pd.read_parquet(test_app_path)
    test_hist = con.execute(get_history_query(f"read_parquet('{test_app_path.as_posix()}')")).df()
    test_features = compute_request_features(test_app, test_hist)
    test_features["TARGET"] = test_app["TARGET"].values
    test_features["AUDIT_CODE_GENDER"] = test_app["CODE_GENDER"].fillna("Unknown").astype(str).values
    test_features.to_parquet(PROC_DIR / "features_test.parquet", index=False)
    print(f"      -> Saved features_test.parquet : {test_features.shape[0]:,} rows x {test_features.shape[1]} cols")

    # 3. Materialize Key-Indexed History Store inside Demo aa_store.duckdb for <10ms Online Serving
    print("\n[3/4] Materializing precomputed customer_history_features in aa_store.duckdb...")
    con_demo = duckdb.connect(str(demo_db_path))
    demo_app = con_demo.execute("SELECT * FROM application").df()
    demo_hist_batch = con.execute(
        get_history_query("demo_app_view")
    ).df() if False else None

    # Register demo_app in batch connection to compute ground-truth batch history
    con.register("demo_app_tbl", demo_app[["SK_ID_CURR"]])
    demo_hist_batch = con.execute(get_history_query("demo_app_tbl")).df()
    con.close()

    con_demo.execute("CREATE OR REPLACE TABLE customer_history_features AS SELECT * FROM demo_hist_batch")
    con_demo.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_hist_sk_id ON customer_history_features(SK_ID_CURR)")
    print(f"      -> Indexed {len(demo_hist_batch):,} demo customer history profiles in aa_store.duckdb")

    # 4. 500-Applicant Value-Level Parity Test (np.allclose + exact dtype check)
    print("\n[4/4] Running 500-Applicant Value-Level Online/Offline Parity Test...")
    sample_apps = demo_app.head(500).copy()
    batch_500 = compute_request_features(sample_apps, demo_hist_batch)

    sample_ids = tuple(int(x) for x in sample_apps["SK_ID_CURR"].tolist())
    online_hist_500 = con_demo.execute(
        f"SELECT * FROM customer_history_features WHERE SK_ID_CURR IN {sample_ids}"
    ).df()
    online_500 = compute_request_features(sample_apps, online_hist_500)
    con_demo.close()

    assert list(batch_500.columns) == list(online_500.columns), "Column order mismatch!"
    for col in batch_500.columns:
        assert batch_500[col].dtype == online_500[col].dtype, f"Dtype mismatch on {col}"
        if pd.api.types.is_numeric_dtype(batch_500[col]):
            assert np.allclose(
                batch_500[col].to_numpy(dtype=np.float64),
                online_500[col].to_numpy(dtype=np.float64),
                rtol=1e-5,
                atol=1e-6,
                equal_nan=True,
            ), f"Numeric value drift detected on column: {col}"
        else:
            assert (batch_500[col] == online_500[col]).all(), f"String value drift detected on {col}"

    # Save Versioned Feature Schema & Constants Manifest
    model_feature_cols = [c for c in train_features.columns if c not in ("SK_ID_CURR", "TARGET", "AUDIT_CODE_GENDER")]
    sql_hash = hashlib.sha256(SQL_PATH.read_bytes()).hexdigest()[:16]
    manifest = {
        "sql_sha256_prefix": sql_hash,
        "n_model_features": len(model_feature_cols),
        "model_feature_cols": model_feature_cols,
        "categorical_cols": CATEGORICAL_COLS,
        "income_winsor_cap": INCOME_WINSOR_CAP,
        "days_employed_sentinel": DAYS_EMPLOYED_SENTINEL,
        "parity_verified_sample_size": 500,
    }
    (ARTIFACT_DIR / "feature_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"      -> ✅ PASSED: 500/500 applicants matched on ALL {len(batch_500.columns)} columns (np.allclose + exact dtypes)")
    print(f"      -> Saved versioned feature_manifest.json (SQL hash: {sql_hash}, Model features: {len(model_feature_cols)})")
    print("\n" + "=" * 76)
    print("PHASE 4.5 COMPLETE! Ready for Phase 5 Model Training & Calibration.")
    print("=" * 76)


if __name__ == "__main__":
    build_all()