import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
DEMO_DIR = Path("data/demo")

def run_split_and_ingest():
    print("1. Loading application_train.csv...")
    app = pd.read_csv(RAW_DIR / "application_train.csv")
    
    # 70% Train, 30% Temp (Holdout + Demo)
    train_df, temp_df = train_test_split(
        app, test_size=0.30, random_state=42, stratify=app["TARGET"]
    )
    # 30% मधून 20% Holdout Test आणि 10% Live Demo Bureau Store
    test_df, demo_full_df = train_test_split(
        temp_df, test_size=0.3333, random_state=42, stratify=temp_df["TARGET"]
    )
    
    # Live Demo DB हलका (15-20 MB) राहण्यासाठी 2,500 अनसीन कस्टमर्स निवडू
    demo_df = demo_full_df.sample(n=2500, random_state=42)
    
    # Sealed Labels वेगळे सेव्ह करू (फक्त वेरिफिकेशनसाठी, सर्व्हिंग DB मध्ये नसतील)
    demo_df[["SK_ID_CURR", "TARGET"]].to_parquet(DEMO_DIR / "sealed_labels.parquet", index=False)
    demo_clean = demo_df.drop(columns=["TARGET"])
    
    # IDs चेक करू (Zero Overlap Assertion)
    train_ids = set(train_df["SK_ID_CURR"])
    test_ids = set(test_df["SK_ID_CURR"])
    demo_ids = set(demo_clean["SK_ID_CURR"])
    assert len(train_ids & test_ids) == 0, "Train-Test overlap!"
    assert len(train_ids & demo_ids) == 0, "Train-Demo overlap!"
    assert len(test_ids & demo_ids) == 0, "Test-Demo overlap!"
    print(f"Split verified! Train: {len(train_ids)}, Test: {len(test_ids)}, Demo DB: {len(demo_ids)}")

    # Train आणि Test साठी Parquet फाईल्स बनवू
    train_df.to_parquet(PROC_DIR / "app_train.parquet", index=False)
    test_df.to_parquet(PROC_DIR / "app_test.parquet", index=False)
    
    con_demo = duckdb.connect(str(DEMO_DIR / "aa_store.duckdb"))
    con_demo.execute("CREATE OR REPLACE TABLE application AS SELECT * FROM demo_clean")
    
    # उरलेले 6 रिलेशनल टेबल्स Demo IDs नुसार फिल्टर करून aa_store.duckdb मध्ये टाकू
    child_tables = [
        "bureau", "previous_application", "POS_CASH_balance",
        "credit_card_balance", "installments_payments"
    ]
    for tbl in child_tables:
        print(f"Filtering {tbl} for Demo DB...")
        con_demo.execute(f"""
            CREATE OR REPLACE TABLE {tbl} AS 
            SELECT * FROM read_csv_auto('{RAW_DIR / (tbl + ".csv")}')
            WHERE SK_ID_CURR IN (SELECT SK_ID_CURR FROM application)
        """)
    
    # bureau_balance हे SK_ID_BUREAU वर जोडलेलं असतं
    print("Filtering bureau_balance for Demo DB...")
    con_demo.execute(f"""
        CREATE OR REPLACE TABLE bureau_balance AS
        SELECT * FROM read_csv_auto('{RAW_DIR / "bureau_balance.csv"}')
        WHERE SK_ID_BUREAU IN (SELECT SK_ID_BUREAU FROM bureau)
    """)
    
    con_demo.close()
    print("✅ Phase 1 Complete! aa_store.duckdb created successfully.")

if __name__ == "__main__":
    run_split_and_ingest()