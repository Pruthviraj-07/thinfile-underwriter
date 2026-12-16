# Phase 3: Data Understanding, Statistical Audit & EDA Report

## 1. Dataset Volume & Relational Schema Audit
- **Train Split Audited:** `215,257` rows × `122` columns (strictly isolated from 20% Test and 10% Live Demo stores).
- **Target Imbalance:** Non-Defaulters (`TARGET=0`) = `91.93%` vs. Defaulters (`TARGET=1`) = `8.07%`.
  - *Engineering Decision:* Accuracy is invalid; **ROC-AUC**, **PR-AUC**, and **Brier Score** are enforced.

## 2. Critical Data Quality Findings & Cleaning Rules (For Phase 4)
1. **Employment Sentinel Anomaly (`DAYS_EMPLOYED == 365243`):**
   - Found in **`38,756` rows (`18.0%`)** of the training set (mostly pensioners/unemployed).
   - Default rate for anomaly rows is **`5.41%`** vs **`8.66%`** for valid employment records.
   - *Actionable Cleaning Rule:* Replace `365243` with `NULL` in SQL and create a binary flag `is_days_employed_anom`.
2. **High-Missingness Columns:**
   - `41` columns exceed **50% missingness** (primarily housing/building metadata).
   - *Actionable Cleaning Rule:* Avoid mean-imputation distortion; leverage LightGBM native missing-value splits and explicit missingness indicators for `EXT_SOURCE_1/2/3`.
3. **Thin-File / No-File Cohort Validation:**
   - **`42,680` applicants (`19.83%`)** lack `EXT_SOURCE_3` (default rate: **`9.34%`**), proving why alternative relational repayment features are essential.
4. **Extreme Income Skew:**
   - Median income is `148,500` while maximum reaches `117,000,000` (data entry outlier).
   - *Actionable Cleaning Rule:* Winsorize/cap ratio denominators (`AMT_INCOME_TOTAL`) and compute `CREDIT_TO_INCOME` and `ANNUITY_TO_INCOME` (FOIR proxy).

## 3. Generated Diagnostic Visualizations
- `reports/figures/01_target_and_missingness.png`
- `reports/figures/02_ext_sources_by_target.png`
- `reports/figures/03_demographics_default_rate.png`
- `reports/figures/04_installment_dpd_risk.png`

## 4. Deep Correlation & Multicollinearity Insights (Phase 3B)
- **Top Risk-Reducing Signals (Negative Correlation):** `EXT_SOURCE_3` (`-0.1779`), `EXT_SOURCE_2` (`-0.1602`), `EXT_SOURCE_1` (`-0.1561`), and `AGE_YEARS`.
- **Top Risk-Increasing Signals (Positive Correlation):** `DAYS_BIRTH` (`+0.0792`), `DAYS_EMPLOYED_CLEAN` (`+0.0759`), and `CREDIT_TO_GOODS_RATIO` (`+0.0677`).
- **Multicollinearity Finding:** `AMT_CREDIT` and `AMT_GOODS_PRICE` show extreme collinearity (`r ~ 0.99`), validating the creation of the ratio feature `CREDIT_TO_GOODS_RATIO` (down-payment / over-financing signal) rather than relying solely on raw amounts.
- **Additional Charts Generated:**
  - `reports/figures/05_top_target_correlations.png`
  - `reports/figures/06_correlation_heatmap.png`
  - `reports/figures/07_foir_decile_risk_curve.png`
  - `reports/figures/08_prior_refusals_risk.png`
