import numpy as np
import pandas as pd

# Versioned Feature Constants (Single Source of Truth for Batch & Online API)
INCOME_WINSOR_CAP = 2_000_000.0
DAYS_EMPLOYED_SENTINEL = 365243

# Model Feature Columns (Excludes Protected Attribute CODE_GENDER for Fair Lending Compliance)
CATEGORICAL_COLS = [
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
]

REQUIRED_APP_NUMERIC_COLS = [
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CNT_FAM_MEMBERS",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]


def compute_request_features(app_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
    """
    Shared Layer-2 feature computation executed identically during:
    1. Offline batch training/testing (Phase 4.5 / Phase 5)
    2. Live FastAPI /underwrite & /simulate endpoints (Phase 7)
    """
    app_clean = app_df.copy()
    app_clean.columns = [str(c).upper() for c in app_clean.columns]

    hist_clean = history_df.copy()
    if "sk_id_curr" in hist_clean.columns and "SK_ID_CURR" not in hist_clean.columns:
        hist_clean = hist_clean.rename(columns={"sk_id_curr": "SK_ID_CURR"})

    df = app_clean.merge(hist_clean, on="SK_ID_CURR", how="left")

    # Ensure all expected application columns exist (prevents KeyError on sparse AA/NTC payloads)
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = "Unknown"

    for col in REQUIRED_APP_NUMERIC_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # 1. Clean 365243 employment sentinel & preserve explicit pensioner/unemployed flag
    days_emp_raw = pd.to_numeric(df["DAYS_EMPLOYED"], errors="coerce")
    is_anom = (days_emp_raw == DAYS_EMPLOYED_SENTINEL).astype("int64")
    days_emp_clean = days_emp_raw.where(days_emp_raw != DAYS_EMPLOYED_SENTINEL, np.nan).astype("float64")

    # 2. External Bureau Availability & Summary Stats (Thin-File Signals)
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    for col in ext_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ext_source_count = df[ext_cols].notna().sum(axis=1).astype("int64")
    ext_source_mean = df[ext_cols].mean(axis=1).astype("float64")
    ext_source_min = df[ext_cols].min(axis=1).astype("float64")

    # 3. Winsorized Income & Affordability / True FOIR Ratios
    amt_income = pd.to_numeric(df["AMT_INCOME_TOTAL"], errors="coerce")
    amt_credit = pd.to_numeric(df["AMT_CREDIT"], errors="coerce").astype("float64")
    amt_annuity = pd.to_numeric(df["AMT_ANNUITY"], errors="coerce").astype("float64")
    amt_goods = pd.to_numeric(df["AMT_GOODS_PRICE"], errors="coerce").astype("float64")
    cnt_fam = pd.to_numeric(df["CNT_FAM_MEMBERS"], errors="coerce").astype("float64")
    days_birth = pd.to_numeric(df["DAYS_BIRTH"], errors="coerce").astype("float64")
    cnt_children = pd.to_numeric(df["CNT_CHILDREN"], errors="coerce").astype("float64")

    capped_income = amt_income.clip(upper=INCOME_WINSOR_CAP).astype("float64")
    monthly_income = (capped_income / 12.0).replace(0.0, np.nan)
    safe_income = capped_income.replace(0.0, np.nan)
    safe_credit = amt_credit.replace(0.0, np.nan)
    safe_annuity = amt_annuity.replace(0.0, np.nan)
    safe_goods = amt_goods.replace(0.0, np.nan)
    safe_fam = cnt_fam.replace(0.0, np.nan)
    safe_birth = days_birth.replace(0.0, np.nan)

    if "existing_monthly_obligation_proxy" in df.columns:
        existing_obligation = pd.to_numeric(df["existing_monthly_obligation_proxy"], errors="coerce").fillna(0.0).astype("float64")
    else:
        existing_obligation = pd.Series(0.0, index=df.index, dtype="float64")

    # Assemble clean feature frame (strictly excluding CODE_GENDER from model inputs)
    out = pd.DataFrame({
        "SK_ID_CURR": pd.to_numeric(df["SK_ID_CURR"], errors="raise").astype("int64"),
        # Categorical Applicant Attributes
        "FLAG_OWN_CAR": df["FLAG_OWN_CAR"].fillna("Unknown").astype(str),
        "FLAG_OWN_REALTY": df["FLAG_OWN_REALTY"].fillna("Unknown").astype(str),
        "NAME_INCOME_TYPE": df["NAME_INCOME_TYPE"].fillna("Unknown").astype(str),
        "NAME_EDUCATION_TYPE": df["NAME_EDUCATION_TYPE"].fillna("Unknown").astype(str),
        "NAME_FAMILY_STATUS": df["NAME_FAMILY_STATUS"].fillna("Unknown").astype(str),
        # Numeric Applicant & Cleaned Sentinel Features
        "CNT_CHILDREN": cnt_children,
        "AMT_INCOME_TOTAL": capped_income,
        "AMT_CREDIT": amt_credit,
        "AMT_ANNUITY": amt_annuity,
        "AMT_GOODS_PRICE": amt_goods,
        "DAYS_BIRTH": days_birth,
        "DAYS_EMPLOYED_CLEAN": days_emp_clean,
        "is_days_employed_anom": is_anom,
        "CNT_FAM_MEMBERS": cnt_fam,
        # External Bureau Scores & Thin-File Counts
        "EXT_SOURCE_1": df["EXT_SOURCE_1"].astype("float64"),
        "EXT_SOURCE_2": df["EXT_SOURCE_2"].astype("float64"),
        "EXT_SOURCE_3": df["EXT_SOURCE_3"].astype("float64"),
        "ext_source_count": ext_source_count,
        "ext_source_mean": ext_source_mean,
        "ext_source_min": ext_source_min,
        # Request-Time Financial, Term & True FOIR Ratios
        "employed_to_age_ratio": (days_emp_clean / safe_birth).astype("float64"),
        "income_per_family_member": (capped_income / safe_fam).astype("float64"),
        "credit_to_goods_ratio": (amt_credit / safe_goods).astype("float64"),
        "annuity_to_credit_ratio": (amt_annuity / safe_credit).astype("float64"),
        "credit_term_months": (amt_credit / safe_annuity).astype("float64"),
        "new_emi_to_income": (amt_annuity / monthly_income).astype("float64"),
        "true_foir": ((amt_annuity + existing_obligation) / monthly_income).astype("float64"),
        "loan_to_income": (amt_credit / safe_income).astype("float64"),
    })

    # Append all precomputed Layer-1 History features in deterministic order
    history_cols = [c for c in hist_clean.columns if c != "SK_ID_CURR"]
    for col in history_cols:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    return out