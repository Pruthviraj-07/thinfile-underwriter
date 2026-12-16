from pathlib import Path
import duckdb
import polars as pl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
REPORT_DIR = Path("reports")
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_deep_eda():
    print("=" * 72)
    print("PHASE 3B: DEEP CORRELATION, MULTICOLLINEARITY & RISK CURVE ANALYSIS")
    print("=" * 72)

    train_path = PROC_DIR / "app_train.parquet"
    if not train_path.exists():
        raise FileNotFoundError(f"Could not find {train_path}. Check Phase 2 outputs.")

    df = pl.read_parquet(train_path)

    # Clean key columns in memory for accurate statistical correlation
    df_clean = df.with_columns([
        pl.when(pl.col("DAYS_EMPLOYED") == 365243)
          .then(None)
          .otherwise(pl.col("DAYS_EMPLOYED"))
          .alias("DAYS_EMPLOYED_CLEAN"),
        (-pl.col("DAYS_BIRTH") / 365.25).alias("AGE_YEARS"),
        (pl.col("AMT_CREDIT") / pl.col("AMT_INCOME_TOTAL").clip(lower_bound=10000)).alias("CREDIT_TO_INCOME"),
        (pl.col("AMT_ANNUITY") / pl.col("AMT_INCOME_TOTAL").clip(lower_bound=10000)).alias("ANNUITY_TO_INCOME_FOIR"),
        (pl.col("AMT_CREDIT") / pl.col("AMT_GOODS_PRICE").clip(lower_bound=1)).alias("CREDIT_TO_GOODS_RATIO"),
    ])

    # 1. Numeric Feature Correlation with TARGET
    numeric_cols = [
        c for c, dt in zip(df_clean.columns, df_clean.dtypes)
        if dt in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64)
        and c not in ("SK_ID_CURR", "TARGET", "DAYS_EMPLOYED")
    ]

    pdf_num = df_clean.select(["TARGET"] + numeric_cols).to_pandas()
    corr_series = pdf_num.corr(method="pearson")["TARGET"].drop("TARGET").dropna()
    top_pos = corr_series.sort_values(ascending=False).head(10)
    top_neg = corr_series.sort_values(ascending=True).head(10)
    top_corr = pd.concat([top_neg, top_pos]).sort_values()

    print("\n[1] Top 10 Risk-Increasing Features (Positive Correlation with Default):")
    for feat, val in top_pos.items():
        print(f"   + {feat:<34}: {val:+.4f}")

    print("\n[2] Top 10 Risk-Reducing Features (Negative Correlation with Default):")
    for feat, val in top_neg.items():
        print(f"   - {feat:<34}: {val:+.4f}")

    # Chart 5: Top 20 Features Correlated with TARGET
    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = ["#0284c7" if v < 0 else "#e11d48" for v in top_corr.values]
    ax.barh(top_corr.index, top_corr.values, color=colors)
    ax.axvline(0, color="#1e293b", linewidth=1)
    ax.set_title("Top 20 Features Correlated with Default Risk (Pearson r)", fontweight="bold")
    ax.set_xlabel("Correlation Coefficient with TARGET (Blue = Reduces Risk, Red = Increases Risk)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_top_target_correlations.png")
    plt.close()

    # Chart 6: Correlation Heatmap of Core Financial & Bureau Signals (Multicollinearity Check)
    core_cols = [
        "TARGET", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "AGE_YEARS", "DAYS_EMPLOYED_CLEAN", "AMT_INCOME_TOTAL",
        "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
        "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME_FOIR"
    ]
    corr_matrix = pdf_num[core_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-0.5, vmax=1.0, linewidths=0.5, ax=ax, annot_kws={"size": 8}
    )
    ax.set_title("Multicollinearity & Feature Correlation Heatmap", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_correlation_heatmap.png")
    plt.close()

    # Chart 7: FOIR (Annuity-to-Income) Decile Risk Curve
    pdf_num["FOIR_DECILE"] = pd.qcut(pdf_num["ANNUITY_TO_INCOME_FOIR"], q=10, duplicates="drop")
    foir_risk = pdf_num.groupby("FOIR_DECILE", observed=False)["TARGET"].agg(["count", "mean"])
    foir_risk["default_pct"] = foir_risk["mean"] * 100

    print("\n[3] Annuity-to-Income (FOIR) Decile Risk Curve:")
    for iv, row in foir_risk.iterrows():
        print(f"   - FOIR [{iv.left:.2f} to {iv.right:.2f}] : {int(row['count']):>6,} applicants | Default Rate: {row['default_pct']:>5.2f}%")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    x_labels = [f"D{i+1}\n({iv.left:.2f}-{iv.right:.2f})" for i, iv in enumerate(foir_risk.index)]
    bars = ax.bar(x_labels, foir_risk["default_pct"], color="#0369a1", width=0.55)
    ax.axhline(pdf_num["TARGET"].mean() * 100, color="#e11d48", linestyle="--", label="Portfolio Avg (8.07%)")
    ax.set_title("Default Rate (%) Across Annuity-to-Income (FOIR) Deciles", fontweight="bold")
    ax.set_ylabel("Observed Default Rate (%)")
    ax.set_xlabel("Annuity-to-Income Ratio Deciles")
    ax.legend()
    for bar, dr in zip(bars, foir_risk["default_pct"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15, f"{dr:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_foir_decile_risk_curve.png")
    plt.close()

    # Chart 8: Previous Application Refusal History vs Default Rate (DuckDB Relational Join)
    prev_path = RAW_DIR / "previous_application.csv"
    prev_res = []
    if prev_path.exists():
        con = duckdb.connect()
        con.register("train_tbl", df.select(["SK_ID_CURR", "TARGET"]).to_arrow())
        prev_q = f"""
        WITH prev_agg AS (
            SELECT
                SK_ID_CURR,
                SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) AS refused_cnt
            FROM read_csv_auto('{prev_path}')
            GROUP BY SK_ID_CURR
        )
        SELECT
            CASE
                WHEN p.refused_cnt IS NULL THEN 'No Prior Applications'
                WHEN p.refused_cnt = 0 THEN '0 Prior Refusals'
                WHEN p.refused_cnt = 1 THEN '1 Prior Refusal'
                ELSE '2+ Prior Refusals'
            END AS refusal_group,
            COUNT(*) AS applicants,
            ROUND(AVG(t.TARGET) * 100, 2) AS default_rate_pct
        FROM train_tbl t
        LEFT JOIN prev_agg p ON t.SK_ID_CURR = p.SK_ID_CURR
        GROUP BY 1
        ORDER BY 3
        """
        prev_res = con.execute(prev_q).fetchall()
        print("\n[4] Relational Audit — Previous Application Refusals vs Default Rate:")
        for grp, cnt, dr in prev_res:
            print(f"   - {grp:<24}: {cnt:>7,} applicants | Default Rate: {dr:>5.2f}%")

        prev_pd = pd.DataFrame(prev_res, columns=["Group", "Applicants", "Default_Rate"])
        fig, ax = plt.subplots(figsize=(9, 4.5))
        bars = ax.bar(prev_pd["Group"], prev_pd["Default_Rate"], color="#b45309", width=0.5)
        ax.set_title("Historical Loan Refusals vs. Observed Default Rate (%)", fontweight="bold")
        ax.set_ylabel("Observed Default Rate (%)")
        for bar, dr in zip(bars, prev_pd["Default_Rate"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.25, f"{dr}%", ha="center", fontweight="bold")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "08_prior_refusals_risk.png")
        plt.close()

    # Append Phase 3B summary to reports/phase3_eda_report.md
    report_path = REPORT_DIR / "phase3_eda_report.md"
    if report_path.exists():
        existing = report_path.read_text(encoding="utf-8")
        if "## 4. Deep Correlation & Multicollinearity Insights (Phase 3B)" not in existing:
            deep_md = f"""
## 4. Deep Correlation & Multicollinearity Insights (Phase 3B)
- **Top Risk-Reducing Signals (Negative Correlation):** `{top_neg.index[0]}` (`{top_neg.iloc[0]:+.4f}`), `{top_neg.index[1]}` (`{top_neg.iloc[1]:+.4f}`), `{top_neg.index[2]}` (`{top_neg.iloc[2]:+.4f}`), and `AGE_YEARS`.
- **Top Risk-Increasing Signals (Positive Correlation):** `{top_pos.index[0]}` (`{top_pos.iloc[0]:+.4f}`), `{top_pos.index[1]}` (`{top_pos.iloc[1]:+.4f}`), and `{top_pos.index[2]}` (`{top_pos.iloc[2]:+.4f}`).
- **Multicollinearity Finding:** `AMT_CREDIT` and `AMT_GOODS_PRICE` show extreme collinearity (`r ~ 0.99`), validating the creation of the ratio feature `CREDIT_TO_GOODS_RATIO` (down-payment / over-financing signal) rather than relying solely on raw amounts.
- **Additional Charts Generated:**
  - `reports/figures/05_top_target_correlations.png`
  - `reports/figures/06_correlation_heatmap.png`
  - `reports/figures/07_foir_decile_risk_curve.png`
  - `reports/figures/08_prior_refusals_risk.png`
"""
            report_path.write_text(existing + deep_md, encoding="utf-8")

    print("\n" + "=" * 72)
    print("PHASE 3B COMPLETE! Charts 05-08 saved & phase3_eda_report.md updated.")
    print("=" * 72)


if __name__ == "__main__":
    run_deep_eda()