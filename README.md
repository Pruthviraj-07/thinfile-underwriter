# 🛡️ ThinFile Underwriter v1.0
### Production Credit Risk, Calibration, Policy Guardrails & Recourse Engine for Thin-File & New-to-Credit (NTC) Borrowers

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Platt_Calibrated-2E7D32?style=flat)](https://lightgbm.readthedocs.io/)
[![DuckDB](https://img.shields.io/badge/DuckDB-In--Process_OLAP-FFF000?style=flat&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![React + TypeScript](https://img.shields.io/badge/React_18-TypeScript_Workbench-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev/)

---

## 1. Executive Summary & Business Problem

Traditional retail credit underwriting relies heavily on bureau depth (`EXT_SOURCE` scores and multi-year credit card/loan tradelines). Consequently, **Thin-File** and **True New-to-Credit (NTC)** applicants—despite having verifiable cash-flow stability—suffer from high false-decline rates or miscalibrated risk pricing.

**ThinFile Underwriter** solves this gap by decoupling **statistical default prediction** from **deterministic credit policy & unit-economics optimization**:

* **Segment-Aware Risk Modeling:** Evaluates applicants across three distinct bureau-depth cohorts (`Thick-File`, `Bureau-Thin`, and `True-NTC`) using domain-engineered cash-flow, repayment velocity, and obligation ratios.
* **Probability Calibration:** Applies **Platt Scaling (Sigmoid Calibration)** on top of a 5-Fold LightGBM ensemble so predicted probabilities represent true empirical default rates (`Calibrated PD`) suitable for expected-loss pricing.
* **Actionable Recourse (Counter-Offer Engine):** Rather than issuing dead-end rejections, the engine searches constrained principal and tenure combinations to generate compliant counter-offers that bring FOIR and Calibrated PD inside policy guardrails.
* **Production Observability:** Includes live **DuckDB Business SQL** cohort profitability tracking and **Population Stability Index (PSI)** drift monitoring.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph DataLayer["1. Data & Feature Store Layer"]
        DB[(DuckDB AA Store<br/>aa_store.duckdb)]
        SQL[Historical Aggregation<br/>extract_history.sql]
        REQ[Live Request Transformer<br/>compute_request.py]
        DB --> SQL --> REQ
    end

    subgraph InferenceLayer["2. ML Inference & Explainability Engine"]
        LGBM[5-Fold LightGBM Ensemble<br/>lgbm_raw.joblib]
        CALIB[Platt Sigmoid Calibrator<br/>calibrated_model.joblib]
        SHAP[SHAP TreeExplainer<br/>Domain Log-Odds Attribution]
        REQ --> LGBM --> CALIB
        LGBM --> SHAP
    end

    subgraph PolicyLayer["3. Decision Policy & Recourse Engine"]
        GUARD{Segment Guardrails<br/>FOIR Cap / PD Cap / NTC Rules}
        ECON[Unit Economics Calculator<br/>Expected Net Profit ₹]
        RECO[Counter-Offer Optimizer<br/>Principal & Tenure Search]
        CALIB --> GUARD
        GUARD --> ECON
        GUARD -->|Borderline / High FOIR| RECO
    end

    subgraph PresentationLayer["4. FastAPI & React Underwriting Workbench"]
        API[FastAPI REST Service<br/>/underwrite · /analytics · /governance]
        UI1[Underwriting Workspace & Live What-If Simulator]
        UI2[Portfolio SQL & PSI Drift Monitor]
        UI3[Model Governance & Audit Logs]
        ECON & RECO & SHAP --> API
        API --> UI1 & UI2 & UI3
    end
```

---

## 3. Borrower Segmentation & Policy Guardrails

Underwriting decisions are governed by explicit, auditable risk guardrails defined in `src/policy/engine.py`:

| Borrower Segment | Bureau Depth Profile | Max Auto-Approve PD | FOIR Policy Routing | Mandatory Governance Rule |
| :--- | :--- | :---: | :---: | :--- |
| **Thick-File** | 2+ external bureau signals & established repayment history | `<= 8.50%` | `<= 220%` Auto / `> 320%` Hard Decline | Full automated decisioning with SHAP reason codes |
| **Bureau-Thin** | Single external bureau source or sparse tradeline depth | `<= 7.20%` | `<= 220%` Auto / `> 320%` Hard Decline | Tighter PD threshold to offset signal variance |
| **True-NTC** | Zero external bureau scores (`EXT_SOURCE` missing) | `<= 8.50%` | Routed to Manual Verification | **Human-in-the-Loop (`TRUE_NTC_HUMAN_VERIFY`)** mandatory |

### Unit Economics Formulation
Every loan decision is evaluated against risk-adjusted expected net profit over expected asset life ($L = 0.6 \times \text{Term}_{\text{years}}$):

$$\mathbb{E}[\text{Profit}] = (1 - \text{PD}_{\text{cal}}) \cdot (r_{\text{net}} \cdot L \cdot \text{Credit}) - (\text{PD}_{\text{cal}} \cdot \text{LGD} \cdot \text{EAD} \cdot \text{Credit})$$

---

## 4. Key Workbench Modules

### 1. Underwriting Workspace & Live What-If Simulator
* **Real-Time Sensitivity Sliders:** Underwriters can dynamically adjust **Requested Credit (`AMT_CREDIT`)**, **Monthly Annuity (`AMT_ANNUITY`)**, **Verified Monthly Income**, and **Employment Tenure** to observe sub-50ms shifts in Calibrated PD, Normalized FOIR, and Expected Net Profit.
* **Domain-Grouped SHAP Attribution:** Translates raw feature log-odds into human-readable risk drivers (*Credit File Depth*, *Repayment Track Record*, *Affordability & Debt Burden*, *Bureau Utilization Velocity*).
* **Automated Counter-Offer Recourse:** Computes exact reduced principal and extended tenure terms required to convert a borderline/declined case into a policy-compliant approval.

### 2. Portfolio Analytics & PSI Drift Monitor (`/api/analytics`)
* **Live Business SQL:** Queries `aa_store.duckdb` across 2,500+ consented profiles to aggregate segment conversion rates, human-review queues, and estimated portfolio yield.
* **Population Stability Index (PSI):** Monitors input distribution drift against training deciles across core signals (`AMT_CREDIT`, `AMT_INCOME_TOTAL`, `EXT_SOURCE_2`) with automated retraining thresholds (`Green < 0.10`, `Amber 0.10–0.25`, `Red > 0.25`).

### 3. Model Governance & Policy Audit (`/api/governance`)
* Tracks **ROC-AUC**, **Brier Calibration Score**, **Swap-Set Policy Lift**, and deterministic **Manifest Hashes** (`artifacts/feature_manifest.json`) for regulatory reproducibility.

---

## 5. Repository Structure

```text
thinfile-underwriter/
├── api/
│   └── main.py                      # FastAPI production server (/underwrite, /analytics, /governance)
├── artifacts/
│   ├── calibrated_model.joblib      # Platt-calibrated probability wrapper
│   ├── lgbm_raw.joblib              # 5-fold LightGBM gradient boosted ensemble
│   ├── model_bundle.joblib          # Unified inference artifact & metadata
│   ├── feature_manifest.json        # Deterministic feature schema & hash
│   └── audit_hardened_report.json   # Out-of-time & fair-lending audit metrics
├── data/
│   └── demo/
│       └── aa_store.duckdb          # Consented Account Aggregator & cohort store
├── frontend/
│   └── src/
│       ├── components/
│       │   ├── DecisionCanvas.tsx           # Risk gauge, SHAP drivers & counter-offer card
│       │   ├── WhatIfSimulator.tsx          # Interactive loan term sensitivity controls
│       │   ├── PortfolioAnalyticsView.tsx   # DuckDB SQL funnel & PSI drift monitor
│       │   ├── GovernanceView.tsx           # Calibration & model audit dashboard
│       │   └── PolicyLogsView.tsx           # Live decision audit trail
│       └── services/
│           └── apiClient.ts                 # Typed API client with env-based routing
├── src/
│   ├── features/
│   │   ├── build.py                 # Offline training feature pipeline
│   │   ├── compute_request.py       # Online low-latency feature engineering
│   │   └── extract_history.sql      # DuckDB historical feature extraction
│   ├── policy/
│   │   ├── engine.py                # Guardrails, unit economics & recourse optimizer
│   │   └── evaluate_policy.py       # Swap-set & policy threshold backtesting
│   ├── split.py                     # Stratified cohort splitting
│   └── train.py                     # LightGBM training & Platt calibration
└── requirements.txt                 # Production Python dependencies
```

---

## 6. Local Development Setup

### Prerequisites
* **Python 3.11+** & **Node.js 18+**

### Step 1: Start the FastAPI Inference Engine
```bash
python -m venv venv
# Windows: venv\Scripts\activate | macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

### Step 2: Start the React Underwriting Workbench
```bash
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser.

---

## 7. Cloud Deployment Architecture

* **Backend (Render Web Service):**
  * **Build Command:** `pip install -r requirements.txt`
  * **Start Command:** `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
* **Frontend (Vercel):**
  * **Root Directory:** `frontend`
  * **Environment Variable:** `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`

---

## 8. Author

**Pruthviraj** — Data Science & Credit Risk Engineering  
*Built to demonstrate end-to-end ML system design: from DuckDB feature engineering and Platt-calibrated gradient boosting to deterministic credit policy guardrails and executive React UX.*
