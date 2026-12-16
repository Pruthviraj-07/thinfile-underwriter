import os
from pathlib import Path
import duckdb
import polars as pl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style for clean publication-grade charts
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
REPORT_DIR = Path("reports")
FIG_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_phase3_audit():
    print("=" * 70)
    print("PHASE 3: DATA UNDERSTANDING, STATISTICAL AUDIT & EDA")
    print("=" * 70)

    con = duckdb.connect()

    # 1. Load 70% Train Split (Strictly avoiding Test & Live Demo sets to prevent leakage)
    train_path = PROC_DIR / "app_train.parquet"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Missing {train_path}. Please verify Phase 2 split file location."
        )

    train_df = pl.read_parquet(train_path)
    n_rows, n_cols = train_df.shape
    print(f"\n[1] Loaded Train Split: {n_rows:,} rows x {n_cols} columns")

    # 2. Audit all 7 Raw Relational Tables
    raw_tables = [
        "application_train.csv",
        "bureau.csv",
        "bureau_balance.csv",
        "previous_application.csv",
        "installments_payments.csv",
        "credit_card_balance.csv",
        "POS_CASH_balance.csv",
    ]
    table_stats = []
    print("\n[2] Auditing Raw Relational Tables:")
    for tbl in raw_tables:
        p = RAW_DIR / tbl
        if p.exists():
            row_cnt = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{p}')").fetchone()[0]
            col_cnt = len(
                con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{p}')").fetchall()
            )
            size_mb = p.stat().st_size / (1024 * 1024)
            table_stats.append((tbl, row_cnt, col_cnt, round(size_mb, 2)))
            print(f"   - {tbl:<28}: {row_cnt:>11,} rows | {col_cnt:>3} cols | {size_mb:>7.2f} MB")
        else:
            print(f"   - {tbl:<28}: [NOT FOUND]")

    # 3. Target Class Distribution Audit
    target_counts = (
        train_df.group_by("TARGET")
        .agg(pl.len().alias("count"))
        .sort("TARGET")
        .with_columns((pl.col("count") / n_rows * 100).round(2).alias("pct"))
    )
    print("\n[3] Target Class Distribution (Train Set):")
    for row in target_counts.iter_rows(named=True):
        label = "Non-Defaulter (0)" if row["TARGET"] == 0 else "Defaulter (1)"
        print(f"   - {label:<20}: {row['count']:>8,} ({row['pct']}%)")

    # 4. Missing Values Audit
    null_records = []
    for col in train_df.columns:
        null_cnt = train_df[col].null_count()
        if null_cnt > 0:
            null_records.append(
                {
                    "column": col,
                    "null_count": null_cnt,
                    "null_pct": round(null_cnt / n_rows * 100, 2),
                }
            )
    null_df = pl.DataFrame(null_records).sort("null_pct", descending=True)
    high_missing_cols = null_df.filter(pl.col("null_pct") > 50.0)
    print(f"\n[4] Missing Values Audit:")
    print(f"   - Columns with ANY missing values : {len(null_df)} / {n_cols}")
    print(f"   - Columns with >50% missing values: {len(high_missing_cols)}")
    print("   - Top 10 Missing Columns:")
    for row in null_df.head(10).iter_rows(named=True):
        print(f"       * {row['column']:<32}: {row['null_pct']:>6.2f}% ({row['null_count']:,})")

    # 5. Domain Anomalies & Outliers Audit
    print("\n[5] Domain Anomalies & Outliers Audit:")

    # 5a. DAYS_EMPLOYED == 365243 anomaly
    emp_anom = train_df.filter(pl.col("DAYS_EMPLOYED") == 365243)
    emp_valid = train_df.filter(pl.col("DAYS_EMPLOYED") != 365243)
    anom_pct = round(len(emp_anom) / n_rows * 100, 2)
    anom_def_rate = round(emp_anom["TARGET"].mean() * 100, 2)
    valid_def_rate = round(emp_valid["TARGET"].mean() * 100, 2)
    print(
        f"   - DAYS_EMPLOYED == 365243 Anomaly : {len(emp_anom):,} rows ({anom_pct}%) | "
        f"Default Rate: {anom_def_rate}% (vs {valid_def_rate}% for valid)"
    )

    # 5b. Age (DAYS_BIRTH) audit
    age_years = (-train_df["DAYS_BIRTH"] / 365.25)
    print(
        f"   - Applicant Age (Years)           : Min={age_years.min():.1f}, "
        f"Median={age_years.median():.1f}, Max={age_years.max():.1f}"
    )

    # 5c. Income & Credit Outliers
    inc = train_df["AMT_INCOME_TOTAL"]
    cred = train_df["AMT_CREDIT"]
    print(
        f"   - Annual Income (AMT_INCOME_TOTAL): Min={inc.min():,.0f}, "
        f"Median={inc.median():,.0f}, P99={inc.quantile(0.99):,.0f}, Max={inc.max():,.0f}"
    )
    print(
        f"   - Loan Credit (AMT_CREDIT)        : Min={cred.min():,.0f}, "
        f"Median={cred.median():,.0f}, P99={cred.quantile(0.99):,.0f}, Max={cred.max():,.0f}"
    )

    # 5d. Thin-File Proxy Check (How many applicants lack external bureau scores?)
    no_ext_all = train_df.filter(
        pl.col("EXT_SOURCE_1").is_null()
        & pl.col("EXT_SOURCE_2").is_null()
        & pl.col("EXT_SOURCE_3").is_null()
    )
    no_ext3 = train_df.filter(pl.col("EXT_SOURCE_3").is_null())
    print(
        f"   - Thin-File Cohort (Missing EXT_SOURCE_3): {len(no_ext3):,} rows "
        f"({len(no_ext3)/n_rows*100:.2f}%) | Default Rate: {no_ext3['TARGET'].mean()*100:.2f}%"
    )
    print(
        f"   - Pure No-File Cohort (All 3 EXT NULL)   : {len(no_ext_all):,} rows "
        f"({len(no_ext_all)/n_rows*100:.2f}%)"
    )

    # 6. Multi-Table Behavioral Audit via DuckDB (Installments DPD on Train IDs)
    inst_path = RAW_DIR / "installments_payments.csv"
    dpd_summary = []
    if inst_path.exists():
        print("\n[6] Relational Behavioral Audit (Installments DPD vs TARGET):")
        con.register("train_tbl", train_df.select(["SK_ID_CURR", "TARGET"]).to_arrow())
        dpd_query = f"""
        WITH inst_agg AS (
            SELECT
                SK_ID_CURR,
                MAX(GREATEST(0, DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT)) AS max_dpd,
                COUNT(*) AS total_inst
            FROM read_csv_auto('{inst_path}')
            GROUP BY SK_ID_CURR
        )
        SELECT
            CASE
                WHEN i.max_dpd IS NULL THEN '1. No Prior Installments (Thin-File)'
                WHEN i.max_dpd = 0 THEN '2. Always On-Time (0 DPD)'
                WHEN i.max_dpd BETWEEN 1 AND 15 THEN '3. Minor Delay (1-15 DPD)'
                WHEN i.max_dpd BETWEEN 16 AND 60 THEN '4. Moderate Delay (16-60 DPD)'
                ELSE '5. Severe Delinquency (>60 DPD)'
            END AS dpd_bucket,
            COUNT(*) AS applicants,
            ROUND(AVG(t.TARGET) * 100, 2) AS default_rate_pct
        FROM train_tbl t
        LEFT JOIN inst_agg i ON t.SK_ID_CURR = i.SK_ID_CURR
        GROUP BY 1
        ORDER BY 1
        """
        dpd_summary = con.execute(dpd_query).fetchall()
        for bucket, cnt, dr in dpd_summary:
            print(f"   - {bucket:<38}: {cnt:>7,} applicants | Default Rate: {dr:>5.2f}%")

    # 7. Generate Publication-Grade EDA Charts
    print("\n[7] Generating 4 High-Resolution Diagnostic Charts...")
    pdf = train_df.select(
        [
            "TARGET",
            "DAYS_BIRTH",
            "DAYS_EMPLOYED",
            "AMT_INCOME_TOTAL",
            "AMT_CREDIT",
            "AMT_ANNUITY",
            "EXT_SOURCE_1",
            "EXT_SOURCE_2",
            "EXT_SOURCE_3",
            "NAME_INCOME_TYPE",
        ]
    ).to_pandas()

    pdf["AGE_YEARS"] = -pdf["DAYS_BIRTH"] / 365.25
    pdf["DAYS_EMPLOYED_CLEAN"] = pdf["DAYS_EMPLOYED"].replace(365243, np.nan)
    pdf["EMP_YEARS"] = -pdf["DAYS_EMPLOYED_CLEAN"] / 365.25
    pdf["CREDIT_TO_INCOME"] = pdf["AMT_CREDIT"] / pdf["AMT_INCOME_TOTAL"].clip(lower=1)

    # Chart 1: Target Imbalance & Top 15 Missing Features
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    tc_pd = target_counts.to_pandas()
    bars = axes[0].bar(
        ["Non-Defaulter (0)", "Defaulter (1)"],
        tc_pd["count"],
        color=["#0284c7", "#e11d48"],
        width=0.5,
    )
    axes[0].set_title("Target Class Imbalance (Train Set)", fontweight="bold")
    axes[0].set_ylabel("Applicant Count")
    for bar, pct in zip(bars, tc_pd["pct"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2500,
            f"{pct}%",
            ha="center",
            fontweight="bold",
        )

    top_miss = null_df.head(15).to_pandas()
    axes[1].barh(top_miss["column"][::-1], top_miss["null_pct"][::-1], color="#475569")
    axes[1].set_title("Top 15 Features by Missingness (%)", fontweight="bold")
    axes[1].set_xlabel("Missing Percentage (%)")
    axes[1].axvline(50, color="#e11d48", linestyle="--", linewidth=1, label="50% Threshold")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_target_and_missingness.png")
    plt.close()

    # Chart 2: External Scores (EXT_SOURCE_1, 2, 3) KDE by Target
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for idx, col in enumerate(["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]):
        sns.kdeplot(
            data=pdf, x=col, hue="TARGET", common_norm=False,
            palette={0: "#0284c7", 1: "#e11d48"}, ax=axes[idx], fill=True, alpha=0.3
        )
        axes[idx].set_title(f"{col} Distribution", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_ext_sources_by_target.png")
    plt.close()

    # Chart 3: Age & Employment Anomaly Impact on Default Rate
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    pdf["AGE_BIN"] = pd.cut(pdf["AGE_YEARS"], bins=[20, 30, 40, 50, 60, 75])
    age_dr = pdf.groupby("AGE_BIN", observed=False)["TARGET"].mean() * 100
    age_dr.plot(kind="bar", ax=axes[0], color="#0369a1", rot=0)
    axes[0].set_title("Default Rate (%) by Applicant Age Group", fontweight="bold")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_xlabel("Age Group (Years)")

    inc_dr = (
        pdf.groupby("NAME_INCOME_TYPE")["TARGET"]
        .agg(["count", "mean"])
        .query("count >= 500")
        .sort_values("mean", ascending=False)
    )
    (inc_dr["mean"] * 100).plot(kind="barh", ax=axes[1], color="#0f766e")
    axes[1].set_title("Default Rate (%) by Income Type (n >= 500)", fontweight="bold")
    axes[1].set_xlabel("Default Rate (%)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_demographics_default_rate.png")
    plt.close()

    # Chart 4: Installment DPD Bucket vs Default Rate
    if dpd_summary:
        dpd_pd = pd.DataFrame(dpd_summary, columns=["Bucket", "Applicants", "Default_Rate"])
        fig, ax = plt.subplots(figsize=(10, 4.5))
        bars = ax.bar(dpd_pd["Bucket"], dpd_pd["Default_Rate"], color="#be123c", width=0.55)
        ax.set_title("Historical Installment Delinquency (DPD) vs. Default Rate", fontweight="bold")
        ax.set_ylabel("Observed Default Rate (%)")
        plt.xticks(rotation=15, ha="right")
        for bar, dr in zip(bars, dpd_pd["Default_Rate"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{dr}%",
                ha="center",
                fontweight="bold",
            )
        plt.tight_layout()
        plt.savefig(FIG_DIR / "04_installment_dpd_risk.png")
        plt.close()

    # 8. Write Structured Markdown Audit Report
    report_md = f"""# Phase 3: Data Understanding, Statistical Audit & EDA Report

## 1. Dataset Volume & Relational Schema Audit
- **Train Split Audited:** `{n_rows:,}` rows × `{n_cols}` columns (strictly isolated from 20% Test and 10% Live Demo stores).
- **Target Imbalance:** Non-Defaulters (`TARGET=0`) = `{target_counts[0, 'pct']}%` vs. Defaulters (`TARGET=1`) = `{target_counts[1, 'pct']}%`.
  - *Engineering Decision:* Accuracy is invalid; **ROC-AUC**, **PR-AUC**, and **Brier Score** are enforced.

## 2. Critical Data Quality Findings & Cleaning Rules (For Phase 4)
1. **Employment Sentinel Anomaly (`DAYS_EMPLOYED == 365243`):**
   - Found in **`{len(emp_anom):,}` rows (`{anom_pct}%`)** of the training set (mostly pensioners/unemployed).
   - Default rate for anomaly rows is **`{anom_def_rate}%`** vs **`{valid_def_rate}%`** for valid employment records.
   - *Actionable Cleaning Rule:* Replace `365243` with `NULL` in SQL and create a binary flag `is_days_employed_anom`.
2. **High-Missingness Columns:**
   - `{len(high_missing_cols)}` columns exceed **50% missingness** (primarily housing/building metadata).
   - *Actionable Cleaning Rule:* Avoid mean-imputation distortion; leverage LightGBM native missing-value splits and explicit missingness indicators for `EXT_SOURCE_1/2/3`.
3. **Thin-File / No-File Cohort Validation:**
   - **`{len(no_ext3):,}` applicants (`{len(no_ext3)/n_rows*100:.2f}%`)** lack `EXT_SOURCE_3` (default rate: **`{no_ext3['TARGET'].mean()*100:.2f}%`**), proving why alternative relational repayment features are essential.
4. **Extreme Income Skew:**
   - Median income is `{inc.median():,.0f}` while maximum reaches `{inc.max():,.0f}` (data entry outlier).
   - *Actionable Cleaning Rule:* Winsorize/cap ratio denominators (`AMT_INCOME_TOTAL`) and compute `CREDIT_TO_INCOME` and `ANNUITY_TO_INCOME` (FOIR proxy).

## 3. Generated Diagnostic Visualizations
- `reports/figures/01_target_and_missingness.png`
- `reports/figures/02_ext_sources_by_target.png`
- `reports/figures/03_demographics_default_rate.png`
- `reports/figures/04_installment_dpd_risk.png`
"""
    (REPORT_DIR / "phase3_eda_report.md").write_text(report_md, encoding="utf-8")
    print("\n" + "=" * 70)
    print("PHASE 3 COMPLETE! Saved report to: reports/phase3_eda_report.md")
    print("=" * 70)


if __name__ == "__main__":
    run_phase3_audit()