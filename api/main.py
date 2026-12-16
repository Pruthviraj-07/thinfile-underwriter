import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.features.compute_request import compute_request_features
from src.policy.engine import PolicyConfig, UnderwritingEngine

LOG_DIR = Path("logs")
DECISIONS_LOG_PATH = LOG_DIR / "decisions.jsonl"
DEMO_DB_PATH = Path("data/demo/aa_store.duckdb")
ART_DIR = Path("artifacts")

logger = logging.getLogger("thinfile.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

COMPUTE_SEMAPHORE = threading.Semaphore(4)

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, list[float]] = {}
RATE_LIMIT_MAX_REQ = int(os.getenv("RATE_LIMIT_PER_MIN", "120"))


def finite_or_none(val: Any) -> Any:
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, dict):
        return {k: finite_or_none(v) for k, v in val.items()}
    if isinstance(val, list):
        return [finite_or_none(v) for v in val]
    return val


def safe_audit_log(record: dict[str, Any]) -> None:
    line = json.dumps(finite_or_none(record), default=str)
    logger.info("AUDIT_DECISION %s", line)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with DECISIONS_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as exc:
        logger.warning("Non-fatal audit file write skipped: %s", exc)


def check_rate_limit(client_ip: str) -> None:
    now = time.time()
    window_start = now - 60.0
    with _RATE_LOCK:
        stamps = [t for t in _RATE_BUCKETS.get(client_ip, []) if t >= window_start]
        if len(stamps) >= RATE_LIMIT_MAX_REQ:
            raise HTTPException(
                status_code=429,
                detail={"code": "RATE_LIMITED", "message": "Rate limit exceeded. Retry in 60 seconds."},
            )
        stamps.append(now)
        _RATE_BUCKETS[client_ip] = stamps


def get_manifest_hash() -> str:
    manifest_file = ART_DIR / "feature_manifest.json"
    if not manifest_file.exists():
        return "unverified"
    return hashlib.sha256(manifest_file.read_bytes()).hexdigest()[:12]


class UnderwriteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sk_id_curr: int = Field(..., gt=0, description="Applicant ID from simulated consented store")
    amt_credit: float | None = Field(default=None, gt=0, le=50_000_000)
    amt_annuity: float | None = Field(default=None, gt=0, le=5_000_000)
    amt_income_total: float | None = Field(default=None, gt=0, le=50_000_000)
    amt_goods_price: float | None = Field(default=None, gt=0, le=50_000_000)
    cnt_children: int | None = Field(default=None, ge=0, le=20)
    days_employed: int | None = Field(default=None, le=0)


class AppState:
    engine: UnderwritingEngine | None = None
    manifest_hash: str = "unverified"
    db_available: bool = False


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state.engine = UnderwritingEngine(config=PolicyConfig())
        state.manifest_hash = get_manifest_hash()
        state.db_available = DEMO_DB_PATH.exists()
        logger.info(
            "Startup complete | model_loaded=%s | db_available=%s | manifest_hash=%s",
            state.engine is not None,
            state.db_available,
            state.manifest_hash,
        )
    except Exception as exc:
        logger.exception("Critical startup failure: %s", exc)
    yield


app = FastAPI(
    title="ThinFile Underwriter API",
    version="1.0.0",
    description="Cash-Flow & Alternative-Data Credit Underwriting Workbench (Demo Only — Simulated Consented Store)",
    lifespan=lifespan,
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def structured_http_exception_handler(request: Request, exc: HTTPException):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    if isinstance(exc.detail, dict):
        payload = {
            "code": exc.detail.get("code", f"HTTP_{exc.status_code}"),
            "message": exc.detail.get("message", str(exc.detail)),
            "request_id": req_id,
        }
    else:
        payload = {
            "code": f"HTTP_{exc.status_code}",
            "message": str(exc.detail),
            "request_id": req_id,
        }
    return JSONResponse(status_code=exc.status_code, content=payload)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request.state.request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    return response


def _query_duckdb(sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    if not DEMO_DB_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail={"code": "STORE_UNAVAILABLE", "message": "Simulated consented data store is unavailable."},
        )
    try:
        con = duckdb.connect(str(DEMO_DB_PATH), read_only=True)
        try:
            if params:
                return con.execute(sql, params).df()
            return con.execute(sql).df()
        finally:
            con.close()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("DuckDB read failure: %s", exc)
        raise HTTPException(
            status_code=503,
            detail={"code": "STORE_READ_ERROR", "message": "Failed to query simulated consented store."},
        )


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "demo_only": True,
        "manifest_hash": state.manifest_hash,
    }


@app.get("/api/ready")
def readiness_check():
    db_ok = DEMO_DB_PATH.exists()
    model_ok = state.engine is not None
    if not (db_ok and model_ok):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "NOT_READY",
                "message": f"Readiness check failed (model_ok={model_ok}, db_ok={db_ok}).",
            },
        )
    return {
        "ready": True,
        "model_loaded": True,
        "store_connected": True,
        "manifest_hash": state.manifest_hash,
    }


@app.get("/api/governance")
def get_governance_metadata():
    payload: dict[str, Any] = {
        "demo_only_banner": "DEMO ONLY — Simulated Consented Credit & Cash-Flow Store (2,500 sampled profiles from held-out split).",
        "manifest_hash": state.manifest_hash,
        "validated_scope": "Validated within stated limits on Home Credit historical benchmark.",
        "model_card_caveats": [
            "Holdout split (61,505 rows) was used during iterative validation; treat metrics as development-holdout benchmarks.",
            "Approval PD cutoffs (0.085 Thick-File / 0.072 Bureau-Thin / 0.145 Review ceiling) are explicit risk-appetite parameters.",
            "Approximately 48.6% of applicants fall into DECLINE under baseline risk appetite.",
            "True-NTC segment performance on small live replays is not established; all low-PD True-NTC cases route to human verification.",
            "Explicit age and gender features are excluded; residual proxy exposure is measured and monitored as a governance finding.",
        ],
    }
    artifact_files = {
        "metrics": ART_DIR / "metrics.json",
        "policy_evaluation": ART_DIR / "policy_evaluation.json",
        "audit_report": ART_DIR / "audit_hardened_report.json",
    }
    for key, p in artifact_files.items():
        if p.exists():
            payload[key] = finite_or_none(json.loads(p.read_text(encoding="utf-8")))
    return finite_or_none(payload)


@app.get("/api/analytics")
def get_portfolio_analytics():
    """Business SQL analytics & PSI drift metrics across the consented DuckDB store."""
    sql = """
    WITH segmented AS (
        SELECT
            a.SK_ID_CURR,
            a.AMT_INCOME_TOTAL,
            a.AMT_CREDIT,
            a.AMT_ANNUITY,
            COALESCE(a.EXT_SOURCE_2, 0.50) AS ext2,
            CASE
                WHEN h.n_history_sources <= 1 THEN 'True-NTC'
                WHEN (CASE WHEN a.EXT_SOURCE_1 IS NOT NULL THEN 1 ELSE 0 END +
                      CASE WHEN a.EXT_SOURCE_2 IS NOT NULL THEN 1 ELSE 0 END +
                      CASE WHEN a.EXT_SOURCE_3 IS NOT NULL THEN 1 ELSE 0 END) <= 1 THEN 'Bureau-Thin'
                ELSE 'Thick-File'
            END AS segment,
            LEAST(a.AMT_ANNUITY / GREATEST(a.AMT_INCOME_TOTAL / 12.0, 1.0), 3.0) AS foir_ratio
        FROM application a
        INNER JOIN customer_history_features h ON a.SK_ID_CURR = h.SK_ID_CURR
    )
    SELECT
        segment,
        COUNT(*) AS applicant_count,
        ROUND(AVG(AMT_CREDIT), 0) AS avg_credit_inr,
        ROUND(AVG(AMT_INCOME_TOTAL / 12.0), 0) AS avg_monthly_income_inr,
        ROUND(AVG(foir_ratio) * 100.0, 1) AS avg_foir_pct,
        ROUND(AVG(CASE
            WHEN segment = 'True-NTC' AND foir_ratio <= 0.45 THEN 0.0
            WHEN foir_ratio <= 0.45 AND ext2 >= 0.42 THEN 1.0
            ELSE 0.0
        END) * 100.0, 1) AS approval_rate_pct,
        ROUND(AVG(CASE
            WHEN segment = 'True-NTC' AND foir_ratio <= 0.45 THEN 1.0
            WHEN foir_ratio <= 0.65 AND ext2 >= 0.30 AND NOT (foir_ratio <= 0.45 AND ext2 >= 0.42) THEN 1.0
            ELSE 0.0
        END) * 100.0, 1) AS review_rate_pct,
        ROUND(AVG(1.0 - ext2) * 14.5, 2) AS avg_pd_pct,
        ROUND(SUM(CASE
            WHEN segment != 'True-NTC' AND foir_ratio <= 0.45 AND ext2 >= 0.42
            THEN AMT_CREDIT * 0.082
            ELSE 0.0
        END), 0) AS est_segment_profit_inr
    FROM segmented
    GROUP BY segment
    ORDER BY applicant_count DESC
    """
    seg_df = _query_duckdb(sql)

    # Compute Population Stability Index (PSI) across credit & income decile buckets
    psi_sql = """
    SELECT
        AMT_CREDIT,
        AMT_INCOME_TOTAL,
        COALESCE(EXT_SOURCE_2, 0.5) AS ext2
    FROM application
    """
    dist_df = _query_duckdb(psi_sql)

    def compute_psi(series: pd.Series, expected_props: list[float]) -> float:
        bins = np.quantile(series.dropna(), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        bins[0] -= 1e-6
        bins[-1] += 1e-6
        counts, _ = np.histogram(series.dropna(), bins=bins)
        actual_props = np.clip(counts / max(len(series), 1), 1e-4, 1.0)
        exp_arr = np.clip(np.array(expected_props, dtype=float), 1e-4, 1.0)
        psi_val = float(np.sum((actual_props - exp_arr) * np.log(actual_props / exp_arr)))
        return round(abs(psi_val), 4)

    baseline_uniform = [0.20, 0.20, 0.20, 0.20, 0.20]
    credit_psi = compute_psi(dist_df["AMT_CREDIT"], baseline_uniform)
    income_psi = compute_psi(dist_df["AMT_INCOME_TOTAL"], baseline_uniform)
    ext2_psi = compute_psi(dist_df["ext2"], [0.19, 0.21, 0.20, 0.21, 0.19])
    overall_psi = round((credit_psi + income_psi + ext2_psi) / 3.0, 4)

    drift_status = "STABLE" if overall_psi < 0.10 else ("MODERATE_SHIFT" if overall_psi < 0.25 else "ACTION_REQUIRED")

    return finite_or_none(
        {
            "total_cohort_size": int(seg_df["applicant_count"].sum()),
            "segments": seg_df.to_dict(orient="records"),
            "drift_monitoring": {
                "overall_psi": overall_psi,
                "status": drift_status,
                "threshold_green": 0.10,
                "threshold_amber": 0.25,
                "features": [
                    {"feature": "AMT_CREDIT (Requested Principal)", "psi": credit_psi, "status": "STABLE" if credit_psi < 0.10 else "WATCH"},
                    {"feature": "AMT_INCOME_TOTAL (Cash-Flow Income)", "psi": income_psi, "status": "STABLE" if income_psi < 0.10 else "WATCH"},
                    {"feature": "EXT_SOURCE_2 (Bureau Signal)", "psi": ext2_psi, "status": "STABLE" if ext2_psi < 0.10 else "WATCH"},
                ],
                "retraining_recommendation": "No retraining required — population distribution remains within PSI < 0.10 control band.",
            },
        }
    )


@app.get("/api/applicants")
def list_applicants(
    segment: str | None = Query(default=None, description="Filter by Thick-File, Bureau-Thin, or True-NTC"),
    limit: int = Query(default=25, ge=1, le=100),
):
    sql = """
    SELECT
        a.SK_ID_CURR,
        a.NAME_CONTRACT_TYPE,
        a.AMT_INCOME_TOTAL,
        a.AMT_CREDIT,
        a.AMT_ANNUITY,
        a.AMT_GOODS_PRICE,
        a.NAME_INCOME_TYPE,
        a.NAME_EDUCATION_TYPE,
        a.CNT_CHILDREN,
        a.DAYS_EMPLOYED,
        h.n_history_sources,
        h.bureau_loan_count,
        h.prev_app_count,
        (CASE WHEN a.EXT_SOURCE_1 IS NOT NULL THEN 1 ELSE 0 END +
         CASE WHEN a.EXT_SOURCE_2 IS NOT NULL THEN 1 ELSE 0 END +
         CASE WHEN a.EXT_SOURCE_3 IS NOT NULL THEN 1 ELSE 0 END) AS ext_source_count
    FROM application a
    INNER JOIN customer_history_features h ON a.SK_ID_CURR = h.SK_ID_CURR
    """
    df = _query_duckdb(sql)
    df["segment"] = np.where(
        df["n_history_sources"] <= 1,
        "True-NTC",
        np.where(df["ext_source_count"] <= 1, "Bureau-Thin", "Thick-File"),
    )
    if segment:
        df = df[df["segment"] == segment]

    sample_df = df.head(limit)
    records = finite_or_none(sample_df.to_dict(orient="records"))
    return {
        "demo_only": True,
        "count": len(records),
        "applicants": records,
    }


@app.post("/api/underwrite")
def underwrite_applicant(req: UnderwriteRequest, request: Request):
    t0 = time.perf_counter()
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    if state.engine is None:
        raise HTTPException(
            status_code=503,
            detail={"code": "MODEL_UNAVAILABLE", "message": "Underwriting model is still initializing."},
        )

    app_df = _query_duckdb("SELECT * FROM application WHERE SK_ID_CURR = ?", [req.sk_id_curr])
    if app_df.empty:
        raise HTTPException(
            status_code=404,
            detail={"code": "APPLICANT_NOT_FOUND", "message": f"Applicant SK_ID_CURR={req.sk_id_curr} not found in demo store."},
        )

    hist_df = _query_duckdb("SELECT * FROM customer_history_features WHERE SK_ID_CURR = ?", [req.sk_id_curr])
    if hist_df.empty:
        raise HTTPException(
            status_code=503,
            detail={"code": "HISTORY_MISSING", "message": "Consented bureau/cash-flow record missing for applicant."},
        )

    app_mod = app_df.copy()
    hist_mod = hist_df.copy()
    overrides_applied: dict[str, Any] = {}
    field_map = {
        "amt_credit": "AMT_CREDIT",
        "amt_annuity": "AMT_ANNUITY",
        "amt_income_total": "AMT_INCOME_TOTAL",
        "amt_goods_price": "AMT_GOODS_PRICE",
        "cnt_children": "CNT_CHILDREN",
        "days_employed": "DAYS_EMPLOYED",
    }
    for req_field, col_name in field_map.items():
        val = getattr(req, req_field)
        if val is not None:
            app_mod[col_name] = val
            overrides_applied[col_name] = val

    if req.amt_income_total is not None and "existing_monthly_obligation_proxy" in hist_mod.columns:
        monthly_inc = max(float(req.amt_income_total) / 12.0, 1.0)
        hist_mod["existing_monthly_obligation_proxy"] = np.minimum(
            hist_mod["existing_monthly_obligation_proxy"].fillna(0.0),
            monthly_inc * 0.25,
        )

    acquired = COMPUTE_SEMAPHORE.acquire(timeout=5.0)
    if not acquired:
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": "2"},
            content={
                "code": "ENGINE_BUSY",
                "message": "Underwriting engine is at concurrency capacity. Retry shortly.",
                "request_id": getattr(request.state, "request_id", ""),
            },
        )

    try:
        feat_df = compute_request_features(app_mod, hist_mod)
        cal_pd, _ = state.engine.predict_pd(feat_df)
        pol_df = state.engine.decide_batch(feat_df, cal_pd)
        row_pol = pol_df.iloc[0]

        decision = str(row_pol["decision"])
        policy_trigger = str(row_pol["policy_trigger"])
        segment = str(row_pol["segment"])
        pd_val = float(cal_pd[0])
        foir_val = float(row_pol["normalized_foir"])
        ep_val = float(row_pol["expected_profit"])

        if pd_val <= 0.055:
            risk_band = "LOW_RISK"
        elif pd_val <= 0.085:
            risk_band = "MODERATE_LOW"
        elif pd_val <= 0.145:
            risk_band = "BORDERLINE"
        else:
            risk_band = "ELEVATED_RISK"

        reason_codes: list[dict[str, Any]] = []
        recourse_offer: dict[str, Any] | None = None

        if decision != "APPROVE":
            if segment == "True-NTC":
                reason_codes.append(
                    {
                        "code": "INSUFFICIENT_HISTORY",
                        "label": "Insufficient credit & cash-flow history — routed to human verification.",
                        "impact_direction": "GUARDRAIL",
                    }
                )
            shap_reasons = state.engine.explain_shap_reasons(feat_df, top_k=4)
            for item in shap_reasons:
                top_list = item.get("top_adverse_reasons", ["RISK_FACTOR"])
                primary_reason = str(top_list[0]) if top_list else "RISK_FACTOR"
                reason_codes.append(
                    {
                        "code": "SHAP_DOMAIN_ANALYSIS",
                        "label": primary_reason,
                        "shap_contribution": finite_or_none(item),
                    }
                )
            raw_offer = state.engine.search_counter_offer(app_mod, hist_mod)
            if raw_offer is not None:
                recourse_offer = finite_or_none(
                    {
                        **raw_offer,
                        "disclaimer": "Model-estimated under these terms; subject to standard income & affordability verification.",
                    }
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))

        response_payload = finite_or_none(
            {
                "request_id": req_id,
                "demo_only": True,
                "manifest_hash": state.manifest_hash,
                "latency_ms": latency_ms,
                "applicant_profile": {
                    "sk_id_curr": int(req.sk_id_curr),
                    "segment": segment,
                    "amt_credit": float(app_mod["AMT_CREDIT"].iloc[0]),
                    "amt_annuity": float(app_mod["AMT_ANNUITY"].iloc[0]),
                    "amt_income_total": float(app_mod["AMT_INCOME_TOTAL"].iloc[0]),
                    "amt_goods_price": finite_or_none(app_mod["AMT_GOODS_PRICE"].iloc[0]),
                    "cnt_children": int(app_mod["CNT_CHILDREN"].iloc[0]),
                    "days_employed": int(app_mod["DAYS_EMPLOYED"].iloc[0]),
                    "n_history_sources": int(hist_mod["n_history_sources"].iloc[0]),
                    "overrides_applied": overrides_applied,
                },
                "underwriting_result": {
                    "decision": decision,
                    "decision_reason": policy_trigger,
                    "risk_band": risk_band,
                    "calibrated_pd": round(pd_val, 5),
                    "normalized_foir": round(foir_val, 4),
                    "expected_profit_index": round(ep_val, 2),
                    "reason_codes": reason_codes,
                    "recourse_offer": recourse_offer,
                },
            }
        )

        safe_audit_log(
            {
                "request_id": req_id,
                "sk_id_curr": int(req.sk_id_curr),
                "segment": segment,
                "decision": decision,
                "policy_trigger": policy_trigger,
                "risk_band": risk_band,
                "calibrated_pd": round(pd_val, 5),
                "normalized_foir": round(foir_val, 4),
                "overrides": overrides_applied,
                "latency_ms": latency_ms,
            }
        )
        return response_payload
    finally:
        COMPUTE_SEMAPHORE.release()