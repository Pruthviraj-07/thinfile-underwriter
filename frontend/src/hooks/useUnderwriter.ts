 import { useState, useEffect, useCallback, useRef } from 'react';
import type {
  ApplicantSummary,
  UnderwriteResponse,
  AuditLogEntry,
} from '../types/underwriting';
import {
  checkApiHealth,
  fetchCuratedApplicants,
  runUnderwritingSimulation,
} from '../services/apiClient';

export interface SimulationInputs {
  amt_credit: number;
  amt_annuity: number;
  amt_income_total: number;
  amt_goods_price: number;
  employment_months: number;
}

export function useUnderwriter(activeUser: string) {
  const [apiActive, setApiActive] = useState<boolean>(false);
  const [manifestHash, setManifestHash] = useState<string>('0b43d9027c3e');
  const [applicants, setApplicants] = useState<ApplicantSummary[]>([]);
  const [selectedApplicant, setSelectedApplicant] = useState<ApplicantSummary | null>(null);

  const [inputs, setInputs] = useState<SimulationInputs>({
    amt_credit: 250000,
    amt_annuity: 18500,
    amt_income_total: 42000,
    amt_goods_price: 240000,
    employment_months: 47,
  });

  const [decisionData, setDecisionData] = useState<UnderwriteResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number>(34);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  const debounceRef = useRef<number | null>(null);

  // 1. Initial load: Health ping & curated representative profiles
  useEffect(() => {
    let mounted = true;
    async function init() {
      try {
        const health = await checkApiHealth();
        if (!mounted) return;
        setApiActive(true);
        if (health.manifest_hash) setManifestHash(health.manifest_hash);

        const list = await fetchCuratedApplicants(20);
        if (!mounted) return;
        setApplicants(list);
        if (list.length > 0) {
          selectApplicantProfile(list[0]);
        }
      } catch {
        if (mounted) setApiActive(false);
      }
    }
    init();
    return () => {
      mounted = false;
    };
  }, []);

  const executeUnderwrite = useCallback(
    async (applicant: ApplicantSummary, simInputs: SimulationInputs) => {
      if (abortRef.current) abortRef.current.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setLoading(true);
      setError(null);

      try {
        const { result, latencyMs: ms } = await runUnderwritingSimulation(
          {
            sk_id_curr: applicant.sk_id_curr,
            amt_credit: simInputs.amt_credit,
            amt_annuity: simInputs.amt_annuity,
            amt_income_total: simInputs.amt_income_total,
            amt_goods_price: simInputs.amt_goods_price,
            days_employed_clean: -Math.round(simInputs.employment_months * 30.4),
          },
          controller.signal
        );

        setDecisionData(result);
        setLatencyMs(ms);
        setApiActive(true);

        setAuditLogs((prev) => [
          {
            id: `${Date.now()}-${applicant.sk_id_curr}`,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
            underwriter: activeUser,
            sk_id_curr: applicant.sk_id_curr,
            segment: result.segment || applicant.segment,
            requested_credit: simInputs.amt_credit,
            calibrated_pd: result.calibrated_pd,
            decision: result.decision,
            latency_ms: ms,
          },
          ...prev.slice(0, 29),
        ]);
      } catch (err: unknown) {
        if ((err as Error).name !== 'AbortError') {
          setError((err as Error).message || 'Simulation failed');
        }
      } finally {
        setLoading(false);
      }
    },
    [activeUser]
  );

  const selectApplicantProfile = useCallback(
    (app: ApplicantSummary) => {
      setSelectedApplicant(app);
      const empMonths = Math.max(1, Math.round(Math.abs(app.days_employed_clean || 1420) / 30.4));
      const nextInputs: SimulationInputs = {
        amt_credit: Math.round(app.amt_credit || 250000),
        amt_annuity: Math.round(app.amt_annuity || 18500),
        amt_income_total: Math.round(app.amt_income_total || 42000),
        amt_goods_price: Math.round(app.amt_goods_price || app.amt_credit || 240000),
        employment_months: empMonths,
      };
      setInputs(nextInputs);
      executeUnderwrite(app, nextInputs);
    },
    [executeUnderwrite]
  );

  // Debounced live simulation when user drags What-If sliders
  const updateInput = useCallback(
    <K extends keyof SimulationInputs>(key: K, value: SimulationInputs[K]) => {
      setInputs((prev) => {
        const updated = { ...prev, [key]: value };
        if (selectedApplicant) {
          if (debounceRef.current) window.clearTimeout(debounceRef.current);
          debounceRef.current = window.setTimeout(() => {
            executeUnderwrite(selectedApplicant, updated);
          }, 320);
        }
        return updated;
      });
    },
    [selectedApplicant, executeUnderwrite]
  );

  const resetToBase = useCallback(() => {
    if (selectedApplicant) selectApplicantProfile(selectedApplicant);
  }, [selectedApplicant, selectApplicantProfile]);

  const applyCounterOffer = useCallback(() => {
    if (!selectedApplicant || !decisionData?.counter_offer) return;
    const co = decisionData.counter_offer;
    const updated: SimulationInputs = {
      ...inputs,
      amt_credit: Math.round(co.recommended_credit),
      amt_annuity: Math.round(co.recommended_annuity),
    };
    setInputs(updated);
    executeUnderwrite(selectedApplicant, updated);
  }, [selectedApplicant, decisionData, inputs, executeUnderwrite]);

  return {
    apiActive,
    manifestHash,
    applicants,
    selectedApplicant,
    selectApplicantProfile,
    inputs,
    updateInput,
    resetToBase,
    applyCounterOffer,
    recalculateNow: () => selectedApplicant && executeUnderwrite(selectedApplicant, inputs),
    decisionData,
    loading,
    error,
    latencyMs,
    auditLogs,
  };
}