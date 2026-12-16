import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

PROC_DIR = Path("data/processed")
ART_DIR = Path("artifacts")
FIG_DIR = Path("reports/figures")

# Protected / identifier columns excluded from model features
EXCLUDE_COLS = ["SK_ID_CURR", "TARGET", "AUDIT_CODE_GENDER"]
AGE_COLS = ["DAYS_BIRTH", "employed_to_age_ratio"]

CAT_COLS = [
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
]

# Domain-enforced monotonic directions (+1: higher -> higher risk, -1: higher -> lower risk)
MONOTONE_MAP = {
    "EXT_SOURCE_1": -1,
    "EXT_SOURCE_2": -1,
    "EXT_SOURCE_3": -1,
    "ext_source_mean": -1,
    "ext_source_min": -1,
    "ext_source_count": -1,
    "true_foir": 1,
    "new_emi_to_income": 1,
    "loan_to_income": 1,
    "inst_mean_days_late": 1,
    "inst_12m_mean_days_late": 1,
    "inst_late_payment_share": 1,
    "inst_12m_late_share": 1,
    "bb_worst_dpd_12m": 1,
    "bb_worst_dpd_lifetime": 1,
    "bureau_overdue_count": 1,
    "prev_refusal_rate": 1,
}

#used to calculating the calibration error, we will use quantile binning to ensure that each bin has approximately the same number of samples. This is important for evaluating the calibration of probabilistic predictions, especially in imbalanced datasets.
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bin_edges = np.quantile(y_prob, quantiles)
    bin_edges[0], bin_edges[-1] = 0.0, 1.0
    ece = 0.0
    n_total = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1]) if i < n_bins - 1 else (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n_total) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)

# it is a famous banking metric which classify the default and non-default customers
def compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    order = np.argsort(y_prob)
    y_sorted = y_true[order]
    cum_bad = np.cumsum(y_sorted) / max(y_sorted.sum(), 1)
    cum_good = np.cumsum(1 - y_sorted) / max((1 - y_sorted).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))

#it identifys the models confidence levels with its slope value
def calibration_slope_intercept(y_true: np.ndarray, logits: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y_true)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])

#it do the resampling for the confidence interval of the model metrics
def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric_fn, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric_fn(y_true[idx], y_prob[idx]))
    return round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)


def paired_bootstrap_diff(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, metric_fn, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(metric_fn(y_true[idx], p_a[idx]) - metric_fn(y_true[idx], p_b[idx]))
    return round(float(np.percentile(diffs, 2.5)), 5), round(float(np.percentile(diffs, 97.5)), 5)

#here the categorical encoding done for the categorical features and also it returns the categories for each categorical feature
def prep_data(df: pd.DataFrame, feature_cols: list[str], cat_categories: dict | None = None):
    X = df[feature_cols].copy()
    active_cats = [c for c in CAT_COLS if c in feature_cols]
    if cat_categories is None:
        cat_categories = {}
        for col in active_cats:
            X[col] = X[col].astype("category")
            cat_categories[col] = list(X[col].cat.categories)
    else:
        for col in active_cats:
            X[col] = pd.Categorical(X[col], categories=cat_categories[col])
    return X, cat_categories

#here the cross validation is done for the lightgbm model and it returns the models, out of fold logits and aucs for each fold
def run_cv_lgbm(X_train: pd.DataFrame, y_train: np.ndarray, strat_key: np.ndarray, feature_cols: list[str], seed: int = 42):
    monotone_constraints = [MONOTONE_MAP.get(col, 0) for col in feature_cols]
    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "cat_smooth": 20.0,
        "min_data_per_group": 100,
        "monotone_constraints": monotone_constraints,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_logits = np.zeros(len(X_train), dtype=np.float64)
    fold_models = []
    fold_aucs = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, strat_key), start=1):
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X_train.iloc[tr_idx],
            y_train[tr_idx],
            eval_set=[(X_train.iloc[va_idx], y_train[va_idx])],
            callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
        )
        va_logits = model.predict(X_train.iloc[va_idx], raw_score=True)
        oof_logits[va_idx] = va_logits
        fold_aucs.append(roc_auc_score(y_train[va_idx], expit(va_logits)))
        fold_models.append(model)
    return fold_models, oof_logits, fold_aucs

#when the new data is give it calculates the average of accuracy so, it will become the best model for the problems and gives a good accuracy
def predict_oof_average(models: list, X: pd.DataFrame) -> np.ndarray:
    logits = np.zeros(len(X), dtype=np.float64)
    for m in models:
        logits += m.predict(X, raw_score=True) / len(models)
    return logits

#
def plot_diagnostics(y_test: np.ndarray, platt_probs: np.ndarray, thin_mask: np.ndarray, ntc_mask: np.ndarray,
                     oof_y: np.ndarray, oof_pd: np.ndarray, oof_thin: np.ndarray,
                     test_app_only_pd: np.ndarray):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Panel 1: Segment Reliability Curve (Thick-File, Bureau-Thin, True-NTC)
    ax = axes[0]
    ax.plot([0, 0.45], [0, 0.45], "k--", lw=1.2, label="Perfect Calibration")
    for label, mask, color, marker in [
        (f"Thick-File (n={(~thin_mask).sum():,})", ~thin_mask, "#059669", "o"),
        (f"Bureau-Thin (n={thin_mask.sum():,})", thin_mask, "#d97706", "s"),
        (f"True-NTC (n={ntc_mask.sum():,})", ntc_mask, "#dc2626", "^"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_test[mask], platt_probs[mask], n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac_pos, f"{marker}-", color=color, lw=2, markersize=5, label=label)
    ax.set_title("Holdout Calibration by Credit Depth Segment", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean Predicted PD (Platt Calibrated)")
    ax.set_ylabel("Observed Default Rate")
    ax.set_xlim(0, 0.42)
    ax.set_ylim(0, 0.42)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, fontsize=9)

    # Panel 2: Thin-File Approval vs Realized Bad Rate Curve (Full Model vs Application-Only Baseline)
    ax2 = axes[1]
    for label, scores, color in [
        ("ThinFile Underwriter (Full Relational)", platt_probs[thin_mask], "#0284c7"),
        ("Application-Only Baseline (No History)", test_app_only_pd[thin_mask], "#64748b"),
    ]:
        order = np.argsort(scores)
        y_ord = y_test[thin_mask][order]
        app_rates = np.arange(1, len(y_ord) + 1) / len(y_ord)
        bad_rates = np.cumsum(y_ord) / np.arange(1, len(y_ord) + 1)
        step = max(1, len(y_ord) // 150)
        ax2.plot(app_rates[100::step] * 100, bad_rates[100::step] * 100, lw=2.2, color=color, label=label)

    ax2.axhline(5.0, color="#dc2626", linestyle=":", lw=1.3, label="5.0% Target Bad Rate Cap")
    ax2.set_title("Bureau-Thin Cohort: Approval Rate vs. Realized Bad Rate", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Approval Rate (%)")
    ax2.set_ylabel("Realized Default Rate (%)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    out_path = FIG_DIR / "09_phase5_calibration_segments.png"
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"      -> Saved updated diagnostic figure: {out_path}")


def train_and_calibrate():
    print("=" * 78)
    print("PHASE 5 (REFINED): AGE ABLATION, PLATT CALIBRATION & OOF-FROZEN BENCHMARKS")
    print("=" * 78)

    ART_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(PROC_DIR / "features_train.parquet")
    test_df = pd.read_parquet(PROC_DIR / "features_test.parquet")
    y_train = train_df["TARGET"].to_numpy(dtype=np.int32)
    y_test = test_df["TARGET"].to_numpy(dtype=np.int32)

    thin_train_flag = (train_df["ext_source_count"] <= 1).astype(int)
    strat_key = y_train * 2 + thin_train_flag

    # 1. Age Ablation Check (Fair Lending Compliance)
    all_cols = [c for c in train_df.columns if c not in EXCLUDE_COLS]
    no_age_cols = [c for c in all_cols if c not in AGE_COLS]

    print("\n[1/5] Running Fair-Lending Age Ablation (With Age vs. Age-Free Model)...")
    X_tr_age, cats_age = prep_data(train_df, all_cols)
    X_te_age, _ = prep_data(test_df, all_cols, cats_age)
    models_age, oof_age, _ = run_cv_lgbm(X_tr_age, y_train, strat_key, all_cols)
    auc_with_age = roc_auc_score(y_test, expit(predict_oof_average(models_age, X_te_age)))

    X_tr_noage, cats_noage = prep_data(train_df, no_age_cols)
    X_te_noage, _ = prep_data(test_df, no_age_cols, cats_noage)
    models_noage, oof_noage, fold_aucs = run_cv_lgbm(X_tr_noage, y_train, strat_key, no_age_cols)
    test_logits = predict_oof_average(models_noage, X_te_noage)
    auc_without_age = roc_auc_score(y_test, expit(test_logits))
    age_auc_delta = auc_with_age - auc_without_age

    print(f"      -> Holdout AUC With Age ({len(all_cols)} feats)    : {auc_with_age:.4f}")
    print(f"      -> Holdout AUC Without Age ({len(no_age_cols)} feats) : {auc_without_age:.4f} (Delta: {age_auc_delta:+.4f})")

    # Keep Age-Free model if AUC delta <= 0.004 for zero-ambiguity fair-lending compliance
    if age_auc_delta <= 0.004:
        print("      -> DECISION: Freezing AGE-FREE model (57 features) — eliminates age compliance risk with negligible AUC trade-off.")
        active_models, oof_logits, active_cols, active_cats = models_noage, oof_noage, no_age_cols, cats_noage
        X_train_final, X_test_final = X_tr_noage, X_te_noage
        age_removed = True
    else:
        print("      -> DECISION: Retaining age features with documented governance guardrails.")
        active_models, oof_logits, active_cols, active_cats = models_age, oof_age, all_cols, cats_age
        X_train_final, X_test_final = X_tr_age, X_te_age
        age_removed = False

    # Single-fold sanity check on holdout
    single_fold_aucs = [round(float(roc_auc_score(y_test, expit(m.predict(X_test_final, raw_score=True)))), 4) for m in active_models]
    print(f"      -> Single-Fold Holdout AUCs: {single_fold_aucs} | 5-Fold Ensemble AUC: {roc_auc_score(y_test, expit(test_logits)):.4f}")

    # 2. Calibration Slope, Intercept & Platt vs Isotonic Paired Bootstrap
    print("\n[2/5] Auditing Calibration Slope/Intercept & Paired Bootstrap (Platt vs. Isotonic)...")
    platt_cal = LogisticRegression(C=1e6, solver="lbfgs").fit(oof_logits.reshape(-1, 1), y_train)
    iso_cal = IsotonicRegression(out_of_bounds="clip").fit(expit(oof_logits), y_train)

    raw_probs = expit(test_logits)
    platt_probs = platt_cal.predict_proba(test_logits.reshape(-1, 1))[:, 1]
    iso_probs = iso_cal.predict(raw_probs)

    slope, intercept = calibration_slope_intercept(y_test, test_logits)
    brier_diff_ci = paired_bootstrap_diff(y_test, platt_probs, iso_probs, brier_score_loss)

    cal_comparison = {}
    for name, probs in [("uncalibrated", raw_probs), ("platt", platt_probs), ("isotonic", iso_probs)]:
        cal_comparison[name] = {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "brier_score": round(float(brier_score_loss(y_test, probs)), 5),
            "log_loss": round(float(log_loss(y_test, probs)), 5),
            "ece": round(compute_ece(y_test, probs), 5),
            "mean_pred_pd": round(float(probs.mean()), 4),
        }
        print(
            f"      -> {name:12s} | AUC: {cal_comparison[name]['roc_auc']:.4f} | "
            f"Brier: {cal_comparison[name]['brier_score']:.5f} | "
            f"LogLoss: {cal_comparison[name]['log_loss']:.5f} | "
            f"ECE: {cal_comparison[name]['ece']:.5f}"
        )

    print(f"      -> Raw Ensemble Calibration Slope: {slope:.4f} | Intercept: {intercept:+.4f}")
    print(f"      -> Paired Bootstrap Brier Diff (Platt - Isotonic) 95% CI: {brier_diff_ci} -> Selecting PLATT (preserves additive SHAP log-odds & avoids step ties)")

    # 3. Stronger Baselines (Application-Only Model & No-EXT_SOURCE Model) + OOF-Frozen Cutoffs
    print("\n[3/5] Training Stronger Baselines & Freezing Cutoffs Strictly on OOF Predictions...")
    app_only_cols = [
        c for c in active_cols if c in [
            "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
            "CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
            "DAYS_EMPLOYED_CLEAN", "is_days_employed_anom", "CNT_FAM_MEMBERS",
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "ext_source_count", "ext_source_mean", "ext_source_min",
            "income_per_family_member", "credit_to_goods_ratio", "annuity_to_credit_ratio",
            "credit_term_months", "new_emi_to_income", "loan_to_income",
        ]
    ]
    X_tr_app, cats_app = prep_data(train_df, app_only_cols)
    X_te_app, _ = prep_data(test_df, app_only_cols, cats_app)
    app_models, oof_app_logits, _ = run_cv_lgbm(X_tr_app, y_train, strat_key, app_only_cols)
    oof_app_pd = expit(oof_app_logits)
    test_app_pd = expit(predict_oof_average(app_models, X_te_app))

    # Freeze approval threshold on OOF Bureau-Thin cohort for a target 5.0% OOF bad rate
    oof_platt_pd = platt_cal.predict_proba(oof_logits.reshape(-1, 1))[:, 1]
    oof_thin_mask = (train_df["ext_source_count"] <= 1).to_numpy()
    test_thin_mask = (test_df["ext_source_count"] <= 1).to_numpy()
    test_ntc_mask = (test_df["n_history_sources"] <= 1).to_numpy()

    def find_oof_threshold_for_bad_rate(y_sub: np.ndarray, pd_sub: np.ndarray, target_br: float = 0.05) -> float:
        order = np.argsort(pd_sub)
        y_ord, pd_ord = y_sub[order], pd_sub[order]
        cum_br = np.cumsum(y_ord) / np.arange(1, len(y_ord) + 1)
        valid = np.where(cum_br <= target_br)[0]
        return float(pd_ord[valid[-1]]) if len(valid) > 0 else float(pd_ord[0])

    frozen_cutoff_full = find_oof_threshold_for_bad_rate(y_train[oof_thin_mask], oof_platt_pd[oof_thin_mask], 0.05)
    frozen_cutoff_app = find_oof_threshold_for_bad_rate(y_train[oof_thin_mask], oof_app_pd[oof_thin_mask], 0.05)

    # Evaluate frozen OOF thresholds on Holdout Test Set (Zero Holdout Tuning!)
    full_approved = platt_probs[test_thin_mask] <= frozen_cutoff_full
    app_approved = test_app_pd[test_thin_mask] <= frozen_cutoff_app

    full_thin_app_rate = float(full_approved.mean())
    full_thin_realized_br = float(y_test[test_thin_mask][full_approved].mean())
    app_thin_app_rate = float(app_approved.mean())
    app_thin_realized_br = float(y_test[test_thin_mask][app_approved].mean())
    lift_vs_app_only = ((full_thin_app_rate - app_thin_app_rate) / max(app_thin_app_rate, 1e-6)) * 100.0

    # Segment Metrics: Bureau-Thin vs True-NTC vs Thick-File
    thin_rich_hist_share = float((test_df.loc[test_thin_mask, "n_history_sources"] >= 3).mean())
    ntc_auc = roc_auc_score(y_test[test_ntc_mask], platt_probs[test_ntc_mask])
    ntc_ece = compute_ece(y_test[test_ntc_mask], platt_probs[test_ntc_mask], n_bins=5)

    print(f"      -> Bureau-Thin Cohort (ext_source_count <= 1, n={test_thin_mask.sum():,}, default={y_test[test_thin_mask].mean():.2%}):")
    print(f"         * Share with >=3 relational history sources: {thin_rich_hist_share:.1%}")
    print(f"         * Application-Only Baseline AUC : {roc_auc_score(y_test[test_thin_mask], test_app_pd[test_thin_mask]):.4f} | OOF-Frozen Approval: {app_thin_app_rate:.2%} (Realized Bad Rate: {app_thin_realized_br:.2%})")
    print(f"         * ThinFile Underwriter AUC      : {roc_auc_score(y_test[test_thin_mask], platt_probs[test_thin_mask]):.4f} | OOF-Frozen Approval: {full_thin_app_rate:.2%} (Realized Bad Rate: {full_thin_realized_br:.2%}) [+{lift_vs_app_only:.1f}% lift]")
    print(f"      -> True-NTC Cohort (n_history_sources <= 1, n={test_ntc_mask.sum():,}, default={y_test[test_ntc_mask].mean():.2%}):")
    print(f"         * True-NTC ROC-AUC: {ntc_auc:.4f} | ECE: {ntc_ece:.5f} (Routed to wider Manual Review band in Phase 6)")

    # 4. Fairness Audit (Gender & Age Band)
    print("\n[4/5] Running Post-Hoc Fairness & Calibration Audit...")
    age_years = (-test_df["DAYS_BIRTH"] / 365.25).to_numpy()
    age_band = pd.cut(age_years, bins=[18, 30, 45, 60, 100], labels=["18-30", "31-45", "46-60", "60+"])
    fairness_audit = {"by_gender": {}, "by_age_band": {}}

    for grp, grp_df in test_df.assign(pred_pd=platt_probs).groupby("AUDIT_CODE_GENDER"):
        if len(grp_df) < 50:
            continue
        fairness_audit["by_gender"][str(grp)] = {
            "count": int(len(grp_df)),
            "observed_default_rate": round(float(grp_df["TARGET"].mean()), 4),
            "mean_predicted_pd": round(float(grp_df["pred_pd"].mean()), 4),
            "roc_auc": round(float(roc_auc_score(grp_df["TARGET"], grp_df["pred_pd"])), 4),
            "auto_approve_rate_pd_lt_08": round(float((grp_df["pred_pd"] < 0.08).mean()), 4),
        }

    for grp, grp_df in test_df.assign(pred_pd=platt_probs, age_band=age_band).groupby("age_band", observed=False):
        if len(grp_df) < 50:
            continue
        fairness_audit["by_age_band"][str(grp)] = {
            "count": int(len(grp_df)),
            "observed_default_rate": round(float(grp_df["TARGET"].mean()), 4),
            "mean_predicted_pd": round(float(grp_df["pred_pd"].mean()), 4),
            "roc_auc": round(float(roc_auc_score(grp_df["TARGET"], grp_df["pred_pd"])), 4),
        }

    plot_diagnostics(y_test, platt_probs, test_thin_mask, test_ntc_mask, y_train, oof_platt_pd, oof_thin_mask, test_app_pd)

    # 5. Save Production Bundle, Training Support Bounds (for Recourse Safety), & Metrics
    print("\n[5/5] Saving production model bundle, feature support bounds & metrics...")
    support_bounds = {}
    for col in ["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "credit_term_months", "credit_to_goods_ratio", "true_foir", "new_emi_to_income", "loan_to_income"]:
        s = train_df[col].dropna()
        support_bounds[col] = {"p01": round(float(s.quantile(0.01)), 4), "p99": round(float(s.quantile(0.99)), 4)}

    auc_ci = bootstrap_ci(y_test, platt_probs, roc_auc_score)
    pr_ci = bootstrap_ci(y_test, platt_probs, average_precision_score)
    brier_ci = bootstrap_ci(y_test, platt_probs, brier_score_loss)
    baseline_brier = float(brier_score_loss(y_test, np.full_like(platt_probs, y_test.mean())))

    model_bundle = {
        "fold_models": active_models,
        "calibrator_type": "platt",
        "calibrator": platt_cal,
        "feature_cols": active_cols,
        "cat_categories": active_cats,
        "monotone_map": MONOTONE_MAP,
        "age_features_removed": age_removed,
        "support_bounds": support_bounds,
    }
    joblib.dump(model_bundle, ART_DIR / "model_bundle.joblib")

    metrics_report = {
        "holdout_samples": int(len(y_test)),
        "observed_default_rate": round(float(y_test.mean()), 4),
        "age_ablation": {
            "auc_with_age": round(float(auc_with_age), 4),
            "auc_without_age": round(float(auc_without_age), 4),
            "auc_delta": round(float(age_auc_delta), 4),
            "age_features_removed": age_removed,
            "n_active_features": len(active_cols),
        },
        "oof_cv_roc_auc": round(float(roc_auc_score(y_train, oof_platt_pd)), 4),
        "single_fold_holdout_aucs": single_fold_aucs,
        "selected_calibrator": "platt",
        "calibration_slope": round(slope, 4),
        "calibration_intercept": round(intercept, 4),
        "paired_bootstrap_brier_diff_platt_minus_iso_95ci": list(brier_diff_ci),
        "calibrator_comparison": cal_comparison,
        "holdout_metrics": {
            "roc_auc": cal_comparison["platt"]["roc_auc"],
            "roc_auc_95ci": list(auc_ci),
            "pr_auc": cal_comparison["platt"]["pr_auc"],
            "pr_auc_95ci": list(pr_ci),
            "ks_statistic": round(compute_ks(y_test, platt_probs), 4),
            "brier_score": cal_comparison["platt"]["brier_score"],
            "brier_score_95ci": list(brier_ci),
            "brier_skill_score": round(1.0 - (cal_comparison["platt"]["brier_score"] / baseline_brier), 4),
            "ece": cal_comparison["platt"]["ece"],
            "mean_predicted_pd": cal_comparison["platt"]["mean_pred_pd"],
        },
        "segment_benchmarks_oof_frozen": {
            "bureau_thin_cohort": {
                "definition": "ext_source_count <= 1",
                "count": int(test_thin_mask.sum()),
                "share_with_ge3_history_sources": round(thin_rich_hist_share, 4),
                "app_only_baseline_auc": round(float(roc_auc_score(y_test[test_thin_mask], test_app_pd[test_thin_mask])), 4),
                "thinfile_underwriter_auc": round(float(roc_auc_score(y_test[test_thin_mask], platt_probs[test_thin_mask])), 4),
                "oof_frozen_cutoff_full": round(frozen_cutoff_full, 5),
                "app_only_approval_rate": round(app_thin_app_rate, 4),
                "app_only_realized_bad_rate": round(app_thin_realized_br, 4),
                "full_model_approval_rate": round(full_thin_app_rate, 4),
                "full_model_realized_bad_rate": round(full_thin_realized_br, 4),
                "relative_approval_lift_vs_app_only_pct": round(lift_vs_app_only, 2),
            },
            "true_ntc_cohort": {
                "definition": "n_history_sources <= 1",
                "count": int(test_ntc_mask.sum()),
                "observed_default_rate": round(float(y_test[test_ntc_mask].mean()), 4),
                "roc_auc": round(float(ntc_auc), 4),
                "ece": round(float(ntc_ece), 5),
            },
            "thick_file_cohort": {
                "definition": "ext_source_count >= 2",
                "count": int((~test_thin_mask).sum()),
                "roc_auc": round(float(roc_auc_score(y_test[~test_thin_mask], platt_probs[~test_thin_mask])), 4),
            },
        },
        "fairness_audit": fairness_audit,
    }
    (ART_DIR / "metrics.json").write_text(json.dumps(metrics_report, indent=2))

    print("\n" + "=" * 78)
    print(f"PHASE 5 LOCKED! Holdout AUC: {metrics_report['holdout_metrics']['roc_auc']} {auc_ci} | "
          f"Platt Slope: {slope:.4f} | Age Removed: {age_removed}")
    print("=" * 78)


if __name__ == "__main__":
    train_and_calibrate()