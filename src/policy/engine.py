from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from src.features.compute_request import compute_request_features

ART_DIR = Path("artifacts")
INCOME_CAP = 2_000_000.0

REASON_GROUPS = {
    "Affordability & Debt Burden (FOIR)": [
        "true_foir", "new_emi_to_income", "loan_to_income", "AMT_CREDIT", "AMT_ANNUITY",
        "AMT_INCOME_TOTAL", "income_per_family_member", "credit_to_goods_ratio",
        "annuity_to_credit_ratio", "credit_term_months", "existing_monthly_obligation_proxy",
    ],
    "Repayment & Delinquency Track Record": [
        "inst_mean_days_late", "inst_max_days_late", "inst_late_payment_share",
        "inst_payment_shortfall_ratio", "inst_12m_mean_days_late", "inst_12m_late_share",
        "inst_12m_payment_shortfall_ratio", "inst_recent_to_lifetime_late_ratio",
        "pos_max_dpd", "pos_completed_count",
    ],
    "Credit Bureau Utilization & Recent Velocity": [
        "bureau_debt_utilization", "bureau_overdue_count", "bureau_active_count",
        "bb_avg_dpd_share", "bb_worst_dpd_lifetime", "bb_worst_dpd_6m", "bb_worst_dpd_12m",
        "cc_utilization", "cc_cash_drawing_share", "prev_refusal_rate",
        "prev_app_90d_count", "prev_app_365d_count", "days_since_last_refusal",
    ],
    "Credit File Depth & External Bureau Coverage": [
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "ext_source_count",
        "ext_source_mean", "ext_source_min", "n_history_sources",
        "bureau_loan_count", "bureau_credit_history_days", "prev_app_count",
    ],
}


def assign_segment_series(df: pd.DataFrame) -> np.ndarray:
    ext_cnt = df["ext_source_count"].fillna(0).to_numpy()
    hist_cnt = df["n_history_sources"].fillna(0).to_numpy()
    seg = np.full(len(df), "Thick-File", dtype=object)
    seg[hist_cnt <= 1] = "True-NTC"
    seg[(hist_cnt >= 2) & (ext_cnt <= 1)] = "Bureau-Thin"
    return seg


@dataclass
class PolicyConfig:
    lgd: float = 0.45
    declining_balance_ead_factor: float = 0.72
    annual_net_yield: float = 0.115
    approve_pd_max: float = 0.085
    thin_file_approve_pd_max: float = 0.072
    review_pd_max: float = 0.145
    foir_approve_cap: float = 2.20
    foir_hard_cap: float = 3.20
    recourse_safety_buffer: float = 0.008


class UnderwritingEngine:
    def __init__(self, bundle_path: Path = ART_DIR / "model_bundle.joblib", config: PolicyConfig | None = None):
        self.bundle = joblib.load(bundle_path)
        self.fold_models = self.bundle["fold_models"]
        self.calibrator = self.bundle["calibrator"]
        self.feature_cols = self.bundle["feature_cols"]
        self.cat_categories = self.bundle["cat_categories"]
        self.support_bounds = self.bundle["support_bounds"]
        self.config = config or PolicyConfig()

    def _prepare_X(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        X = feat_df[self.feature_cols].copy()
        for col, cats in self.cat_categories.items():
            if col in X.columns:
                X[col] = pd.Categorical(X[col], categories=cats)
        return X

    def predict_pd(self, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = self._prepare_X(feat_df)
        logits = np.zeros(len(X), dtype=np.float64)
        for m in self.fold_models:
            logits += m.predict(X, raw_score=True, num_threads=1) / len(self.fold_models)
        cal_pd = self.calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
        return cal_pd, logits

    def compute_unified_foir(self, feat_df: pd.DataFrame) -> np.ndarray:
        """Single canonical FOIR: monthly obligations / capped monthly income."""
        capped_income = np.clip(feat_df["AMT_INCOME_TOTAL"].fillna(1.0).to_numpy(dtype=np.float64), 1.0, INCOME_CAP)
        monthly_income = capped_income / 12.0
        annuity = feat_df["AMT_ANNUITY"].fillna(0.0).to_numpy(dtype=np.float64)
        existing_monthly = feat_df["existing_monthly_obligation_proxy"].fillna(0.0).to_numpy(dtype=np.float64)
        return (annuity + existing_monthly) / monthly_income

    def compute_tenure_years(self, feat_df: pd.DataFrame) -> np.ndarray:
        amt = np.maximum(feat_df["AMT_CREDIT"].fillna(0.0).to_numpy(dtype=np.float64), 1.0)
        annuity = np.maximum(feat_df["AMT_ANNUITY"].fillna(1.0).to_numpy(dtype=np.float64), 1.0)
        return np.clip((amt / annuity) / 12.0, 0.5, 5.0)

    def compute_expected_profit(self, feat_df: pd.DataFrame, pd_probs: np.ndarray, lgd_override: float | None = None) -> np.ndarray:
        lgd = lgd_override if lgd_override is not None else self.config.lgd
        amt = feat_df["AMT_CREDIT"].to_numpy(dtype=np.float64)
        term_years = self.compute_tenure_years(feat_df)
        avg_life = 0.60 * term_years
        expected_revenue = (1.0 - pd_probs) * (self.config.annual_net_yield * avg_life) * amt
        expected_loss = pd_probs * lgd * self.config.declining_balance_ead_factor * amt
        return expected_revenue - expected_loss

    def decide_batch(self, feat_df: pd.DataFrame, pd_probs: np.ndarray) -> pd.DataFrame:
        cfg = self.config
        n = len(feat_df)
        decisions = np.full(n, "DECLINE", dtype=object)
        triggers = np.full(n, "HIGH_PD_RISK", dtype=object)

        foir = self.compute_unified_foir(feat_df)
        segments = assign_segment_series(feat_df)
        is_thin = segments != "Thick-File"
        ep = self.compute_expected_profit(feat_df, pd_probs)

        app_cut = np.where(segments == "Bureau-Thin", cfg.thin_file_approve_pd_max, cfg.approve_pd_max)

        hard_foir_mask = foir > cfg.foir_hard_cap
        triggers[hard_foir_mask] = "FOIR_HARD_CAP_EXCEEDED"

        # True-NTC never auto-approves; routed to human verification if low risk
        approve_mask = (
            (~hard_foir_mask)
            & (segments != "True-NTC")
            & (pd_probs <= app_cut)
            & (foir <= cfg.foir_approve_cap)
            & (ep > 0)
        )
        decisions[approve_mask] = "APPROVE"
        triggers[approve_mask] = "AUTO_APPROVE_PROFITABLE"

        review_mask = (
            (~hard_foir_mask)
            & (~approve_mask)
            & ((pd_probs <= cfg.review_pd_max) | ((segments == "True-NTC") & (pd_probs <= 0.085)))
        )
        decisions[review_mask] = "MANUAL_REVIEW"
        triggers[review_mask] = np.where(
            segments[review_mask] == "True-NTC",
            "TRUE_NTC_HUMAN_VERIFY",
            np.where(foir[review_mask] > cfg.foir_approve_cap, "ELEVATED_FOIR_REVIEW", "BORDERLINE_PD_REVIEW"),
        )

        return pd.DataFrame({
            "decision": decisions,
            "policy_trigger": triggers,
            "segment": segments,
            "calibrated_pd": pd_probs,
            "expected_profit": ep,
            "normalized_foir": foir,
            "is_thin_file": is_thin,
        })

    def explain_shap_reasons(self, feat_df: pd.DataFrame, top_k: int = 3) -> list[dict]:
        X = self._prepare_X(feat_df)
        per_fold_contribs = [m.predict(X, pred_contrib=True, num_threads=1)[:, :-1] for m in self.fold_models]
        mean_contrib = np.mean(per_fold_contribs, axis=0)

        col_idx = {c: i for i, c in enumerate(self.feature_cols)}
        group_indices = {
            g: [col_idx[f] for f in feats if f in col_idx]
            for g, feats in REASON_GROUPS.items()
        }

        explanations = []
        for row_i in range(len(X)):
            group_scores = {g_name: float(mean_contrib[row_i, idxs].sum()) for g_name, idxs in group_indices.items()}
            ranked = sorted(group_scores.items(), key=lambda kv: kv[1], reverse=True)
            top_groups = [g for g, val in ranked if val > 0][:top_k]
            if not top_groups:
                top_groups = [ranked[0][0]]

            fold_top1 = []
            for f_mat in per_fold_contribs:
                f_scores = {g: float(f_mat[row_i, idxs].sum()) for g, idxs in group_indices.items()}
                fold_top1.append(max(f_scores.items(), key=lambda kv: kv[1])[0])
            stability = sum(1 for g in fold_top1 if g == top_groups[0]) / len(self.fold_models)

            explanations.append({
                "top_adverse_reasons": top_groups,
                "domain_log_odds_impacts": {k: round(v, 4) for k, v in ranked},
                "top_reason_fold_stability": round(stability, 2),
            })
        return explanations

    def _within_training_support(self, cand_feat: pd.DataFrame) -> np.ndarray:
        valid = np.ones(len(cand_feat), dtype=bool)
        for col, bounds in self.support_bounds.items():
            if col not in cand_feat.columns:
                continue
            vals = cand_feat[col].to_numpy(dtype=np.float64)
            not_nan = ~np.isnan(vals)
            out_bounds = not_nan & ((vals < bounds["p01"]) | (vals > bounds["p99"]))
            valid &= ~out_bounds
        return valid

    def search_counter_offer(self, app_row: pd.DataFrame, hist_row: pd.DataFrame) -> dict | None:
        """
        Batched candidate search across (amount_factor x tenure_extension) in a single model forward pass.
        """
        orig_credit = float(app_row["AMT_CREDIT"].iloc[0])
        orig_annuity = float(app_row["AMT_ANNUITY"].iloc[0])
        orig_goods = float(app_row["AMT_GOODS_PRICE"].iloc[0]) if pd.notna(app_row["AMT_GOODS_PRICE"].iloc[0]) else orig_credit

        if orig_credit <= 0 or orig_annuity <= 0:
            return None

        base_months = max(orig_credit / orig_annuity, 6.0)
        cfg = self.config

        candidates_meta = []
        cand_rows = []
        for factor in np.round(np.arange(0.95, 0.49, -0.05), 2):
            new_credit = round(orig_credit * float(factor), -2)
            new_goods = round(orig_goods * float(factor), -2)
            for add_months in [0.0, 6.0, 12.0]:
                new_months = min(base_months + add_months, 60.0)
                new_annuity = round(new_credit / new_months, 2)

                row_copy = app_row.copy()
                row_copy["AMT_CREDIT"] = new_credit
                row_copy["AMT_ANNUITY"] = new_annuity
                row_copy["AMT_GOODS_PRICE"] = new_goods
                cand_rows.append(row_copy)
                candidates_meta.append((float(factor), new_credit, new_annuity, round(new_months, 1)))

        cand_app_df = pd.concat(cand_rows, ignore_index=True)
        cand_hist_df = pd.concat([hist_row] * len(cand_rows), ignore_index=True)
        cand_feat_df = compute_request_features(cand_app_df, cand_hist_df)

        support_ok = self._within_training_support(cand_feat_df)
        cand_pds, _ = self.predict_pd(cand_feat_df)
        res_df = self.decide_batch(cand_feat_df, cand_pds)

        feasible = []
        for i, (factor, new_credit, new_annuity, new_months) in enumerate(candidates_meta):
            if not support_ok[i]:
                continue
            seg = str(res_df["segment"].iloc[i])
            req_cut = (cfg.thin_file_approve_pd_max if seg == "Bureau-Thin" else cfg.approve_pd_max) - cfg.recourse_safety_buffer
            if res_df["decision"].iloc[i] == "APPROVE" and float(cand_pds[i]) <= req_cut:
                feasible.append({
                    "offer_amount_factor": factor,
                    "recommended_credit": new_credit,
                    "recommended_annuity": new_annuity,
                    "recommended_tenure_months": new_months,
                    "new_calibrated_pd_pct": round(float(cand_pds[i]) * 100, 2),
                    "new_foir_pct": round(float(res_df["normalized_foir"].iloc[i]) * 100, 1),
                    "expected_profit": round(float(res_df["expected_profit"].iloc[i]), 2),
                })

        if not feasible:
            return None

        feasible.sort(key=lambda x: x["expected_profit"], reverse=True)
        return feasible[0]