 export type SegmentType = 'Thick-File' | 'Bureau-Thin' | 'True-NTC';
export type DecisionVerdict = 'APPROVE' | 'REVIEW' | 'DECLINE';

export interface ApplicantSummary {
  sk_id_curr: number;
  segment: SegmentType;
  amt_income_total: number;
  amt_credit: number;
  amt_annuity: number;
  amt_goods_price: number;
  days_employed_clean: number;
  cnt_children: number;
  name_education_type: string;
  name_income_type: string;
  ext_source_count: number;
  n_history_sources: number;
}

export interface UnderwriteRequest {
  sk_id_curr: number;
  amt_credit?: number;
  amt_annuity?: number;
  amt_income_total?: number;
  amt_goods_price?: number;
  days_employed_clean?: number;
}

export interface ShapDriver {
  feature: string;
  reason_code: string;
  label: string;
  shap_value: number;
  impact_direction: 'increases_risk' | 'decreases_risk';
}

export interface CounterOffer {
  available: boolean;
  recommended_credit: number;
  recommended_annuity: number;
  recommended_term_months: number;
  resulting_pd: number;
  resulting_foir: number;
  expected_profit: number;
  rationale: string;
}

export interface UnderwriteResponse {
  sk_id_curr: number;
  segment: SegmentType;
  decision: DecisionVerdict;
  calibrated_pd: number;
  normalized_foir: number;
  expected_profit: number;
  policy_tier: string;
  guardrail_triggered: string | null;
  shap_drivers: ShapDriver[];
  counter_offer: CounterOffer | null;
  manifest_hash?: string;
}

export interface AuditLogEntry {
  id: string;
  timestamp: string;
  underwriter: string;
  sk_id_curr: number;
  segment: SegmentType;
  requested_credit: number;
  calibrated_pd: number;
  decision: DecisionVerdict;
  latency_ms: number;
}