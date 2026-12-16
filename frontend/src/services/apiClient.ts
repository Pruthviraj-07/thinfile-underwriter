import type {
  ApplicantSummary,
  UnderwriteRequest,
  UnderwriteResponse,
  ShapDriver,
  CounterOffer,
} from '../types/underwriting';

// Supports both local Vite proxy ('/api') and live Vercel -> Render deployment via VITE_API_BASE_URL
const RAW_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').trim().replace(/\/+$/, '');
const API_BASE = RAW_BASE ? `${RAW_BASE}/api` : '/api';

/**
 * Safely coerces unknown backend values into finite numbers with a deterministic fallback.
 */
function safeNum(val: unknown, fallback: number): number {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

/**
 * Computes deterministic unit-economics expected profit aligned with engine.py PolicyConfig:
 * E[Profit] = (1 - PD) * (annual_net_yield * 0.60 * term_years) * Credit - PD * LGD * EAD_factor * Credit
 */
function computeUnitEconomicsProfit(
  creditAmt: number,
  annuityAmt: number,
  calibratedPd: number
): number {
  const safeCredit = Math.max(creditAmt, 1);
  const safeAnnuity = Math.max(annuityAmt, 1);
  const termYears = Math.min(Math.max(safeCredit / safeAnnuity / 12, 0.5), 5.0);
  const avgLife = 0.6 * termYears;
  const expectedRevenue = (1 - calibratedPd) * (0.115 * avgLife) * safeCredit;
  const expectedLoss = calibratedPd * 0.45 * 0.72 * safeCredit;
  return Math.round(expectedRevenue - expectedLoss);
}

export async function checkApiHealth(): Promise<{ status: string; manifest_hash?: string }> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error('Backend unreachable');
  return res.json();
}

export async function fetchCuratedApplicants(limit = 25): Promise<ApplicantSummary[]> {
  const res = await fetch(`${API_BASE}/applicants?limit=${limit}`);
  if (!res.ok) throw new Error('Failed to load applicant profiles');
  const data = await res.json();
  const rawList = Array.isArray(data) ? data : data.applicants ?? [];

  return rawList.map((item: Record<string, unknown>) => {
    // DuckDB stores AMT_INCOME_TOTAL as Annual Income; convert cleanly to Monthly for UI sliders
    const annualIncome = safeNum(item.amt_income_total ?? item.AMT_INCOME_TOTAL, 540000);
    const monthlyIncome = Math.max(12000, Math.round(annualIncome / 12));
    const credit = Math.max(30000, safeNum(item.amt_credit ?? item.AMT_CREDIT, 250000));
    const annuity = Math.max(2000, safeNum(item.amt_annuity ?? item.AMT_ANNUITY, 18500));

    return {
      sk_id_curr: safeNum(item.sk_id_curr ?? item.SK_ID_CURR ?? item.id, 100002),
      segment: (item.segment ?? item.SEGMENT ?? 'Thick-File') as ApplicantSummary['segment'],
      amt_income_total: monthlyIncome,
      amt_credit: credit,
      amt_annuity: annuity,
      amt_goods_price: safeNum(
        item.amt_goods_price ?? item.AMT_GOODS_PRICE,
        credit
      ),
      days_employed_clean: safeNum(item.days_employed_clean ?? item.DAYS_EMPLOYED, -1420),
      cnt_children: safeNum(item.cnt_children ?? item.CNT_CHILDREN, 0),
      name_education_type: String(
        item.name_education_type ?? item.NAME_EDUCATION_TYPE ?? 'Secondary / secondary special'
      ),
      name_income_type: String(item.name_income_type ?? item.NAME_INCOME_TYPE ?? 'Working'),
      ext_source_count: safeNum(item.ext_source_count ?? item.EXT_SOURCE_COUNT, 2),
      n_history_sources: safeNum(item.n_history_sources ?? item.N_HISTORY_SOURCES, 4),
    };
  });
}

export async function runUnderwritingSimulation(
  payload: UnderwriteRequest,
  signal?: AbortSignal
): Promise<{ result: UnderwriteResponse; latencyMs: number }> {
  const t0 = performance.now();

  const monthlyIncome = Math.max(1000, safeNum(payload.amt_income_total, 45000));
  const annualIncome = Math.round(monthlyIncome * 12);
  const creditAmt = Math.max(10000, safeNum(payload.amt_credit, 250000));
  const annuityAmt = Math.max(500, safeNum(payload.amt_annuity, 18500));

  const cleanBody: Record<string, unknown> = {
    sk_id_curr: safeNum(payload.sk_id_curr, 100002),
    amt_credit: creditAmt,
    amt_annuity: annuityAmt,
    amt_income_total: annualIncome,
    amt_goods_price: safeNum(payload.amt_goods_price, creditAmt),
  };

  if (payload.days_employed_clean !== undefined && payload.days_employed_clean <= 0) {
    cleanBody.days_employed = Math.round(payload.days_employed_clean);
  }

  const res = await fetch(`${API_BASE}/underwrite`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(cleanBody),
    signal,
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `Underwriting failed (${res.status})`);
  }

  const raw = await res.json();
  const uw = (raw.underwriting_result ?? raw) as Record<string, any>;
  const prof = (raw.applicant_profile ?? raw) as Record<string, any>;

  // 1. Calibrated Probability of Default (PD)
  const calibratedPd = Math.min(Math.max(safeNum(uw.calibrated_pd, 0.05), 0.0001), 0.9999);

  // 2. Normalized FOIR: Reconcile backend bureau obligation with active slider EMI/Income ratio
  const sliderFoir = annuityAmt / monthlyIncome;
  const backendFoir = safeNum(uw.normalized_foir, sliderFoir);
  const normalizedFoir =
    backendFoir >= sliderFoir * 0.5 && backendFoir <= 3.5
      ? backendFoir
      : Math.min(3.5, Math.max(sliderFoir, 0.01));

  // 3. Expected Net Profit: Prefer backend index if non-zero, otherwise exact PolicyConfig formula
  const backendEp = safeNum(uw.expected_profit_index ?? uw.expected_profit, 0);
  const expectedProfit =
    backendEp !== 0
      ? Math.round(backendEp)
      : computeUnitEconomicsProfit(creditAmt, annuityAmt, calibratedPd);

  // 4. Decision & Guardrail Alignment with PolicyConfig thresholds
  const segment = (prof.segment ?? 'Thick-File') as UnderwriteResponse['segment'];
  const pdCap = segment === 'Bureau-Thin' ? 0.072 : 0.085;

  let normalizedDecision: UnderwriteResponse['decision'] = 'DECLINE';
  let guardrailNote: string | null = null;

  if (normalizedFoir > 3.2) {
    normalizedDecision = 'DECLINE';
    guardrailNote = 'FOIR_HARD_CAP_EXCEEDED';
  } else if (segment === 'True-NTC' && calibratedPd <= 0.085) {
    normalizedDecision = 'REVIEW';
    guardrailNote = 'TRUE_NTC_HUMAN_VERIFY';
  } else if (calibratedPd <= pdCap && normalizedFoir <= 2.2 && expectedProfit > 0) {
    normalizedDecision = 'APPROVE';
    guardrailNote = null;
  } else if (calibratedPd <= 0.145) {
    normalizedDecision = 'REVIEW';
    guardrailNote =
      normalizedFoir > 2.2 ? 'ELEVATED_FOIR_REVIEW' : 'BORDERLINE_PD_REVIEW';
  } else {
    normalizedDecision = 'DECLINE';
    guardrailNote = 'HIGH_PD_RISK';
  }

  // 5. SHAP Domain-Level Reason Codes & Guardrails
  const rawReasons = Array.isArray(uw.reason_codes) ? uw.reason_codes : [];
  const mappedDrivers: ShapDriver[] = [];

  for (const r of rawReasons) {
    if (r?.shap_contribution && typeof r.shap_contribution === 'object') {
      const impacts = (r.shap_contribution.domain_log_odds_impacts ?? {}) as Record<string, unknown>;
      for (const [domainName, score] of Object.entries(impacts)) {
        const val = safeNum(score, 0);
        mappedDrivers.push({
          feature: domainName,
          reason_code: 'SHAP_GROUP',
          label: domainName,
          shap_value: val,
          impact_direction: val >= 0 ? 'increases_risk' : 'decreases_risk',
        });
      }
    } else if (r?.code === 'INSUFFICIENT_HISTORY') {
      mappedDrivers.push({
        feature: 'INSUFFICIENT_HISTORY',
        reason_code: 'GUARDRAIL',
        label: String(r.label ?? 'Insufficient credit history — routed to human verification'),
        shap_value: 0.18,
        impact_direction: 'increases_risk',
      });
    }
  }
  mappedDrivers.sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value));

  // 6. Actionable Counter-Offer Recourse Mapping
  let mappedOffer: CounterOffer | null = null;
  const rawOffer = (uw.recourse_offer ?? uw.counter_offer) as Record<string, unknown> | null;
  if (rawOffer && typeof rawOffer === 'object') {
    const recCredit = safeNum(rawOffer.recommended_credit, 0);
    const recAnnuity = safeNum(rawOffer.recommended_annuity, 0);
    if (recCredit > 0 && recAnnuity > 0) {
      const offerPd = safeNum(rawOffer.new_calibrated_pd_pct, calibratedPd * 80) / 100;
      const offerFoir = safeNum(rawOffer.new_foir_pct, (recAnnuity / monthlyIncome) * 100) / 100;
      const offerProfit = safeNum(
        rawOffer.expected_profit,
        computeUnitEconomicsProfit(recCredit, recAnnuity, offerPd)
      );

      mappedOffer = {
        available: true,
        recommended_credit: recCredit,
        recommended_annuity: recAnnuity,
        recommended_term_months: safeNum(
          rawOffer.recommended_tenure_months,
          Math.round(recCredit / recAnnuity)
        ),
        resulting_pd: offerPd,
        resulting_foir: Math.min(3.5, offerFoir),
        expected_profit: Math.round(offerProfit),
        rationale: String(
          rawOffer.disclaimer ??
            'Reducing principal & extending tenure brings FOIR and Calibrated PD strictly inside approval thresholds.'
        ),
      };
    }
  }

  const result: UnderwriteResponse = {
    sk_id_curr: safeNum(prof.sk_id_curr, payload.sk_id_curr),
    segment,
    decision: normalizedDecision,
    calibrated_pd: calibratedPd,
    normalized_foir: normalizedFoir,
    expected_profit: expectedProfit,
    policy_tier: String(uw.risk_band ?? 'STANDARD_BAND').replace(/_/g, ' '),
    guardrail_triggered: guardrailNote,
    shap_drivers: mappedDrivers,
    counter_offer: mappedOffer,
    manifest_hash: typeof raw.manifest_hash === 'string' ? raw.manifest_hash : undefined,
  };

  const latencyMs = Math.round(safeNum(raw.latency_ms, performance.now() - t0));
  return { result, latencyMs };
}

export async function fetchGovernanceMetrics(): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/governance`);
  if (!res.ok) throw new Error('Failed to load governance metrics');
  return res.json();
}