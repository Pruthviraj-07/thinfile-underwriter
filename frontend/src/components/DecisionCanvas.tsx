 import React from 'react';
import {
  CheckCircle2,
  AlertCircle,
  XCircle,
  Sparkles,
  ArrowRight,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import type { UnderwriteResponse } from '../types/underwriting';

interface DecisionCanvasProps {
  data: UnderwriteResponse | null;
  loading: boolean;
  error: string | null;
  onApplyCounterOffer: () => void;
  onViewLogs: () => void;
}

const formatINR = (val: number) =>
  new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 0,
  }).format(val);

export const DecisionCanvas: React.FC<DecisionCanvasProps> = ({
  data,
  loading,
  error,
  onApplyCounterOffer,
  onViewLogs,
}) => {
  if (error) {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50/70 p-6 text-rose-900">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <XCircle className="h-4 w-4 text-rose-600" />
          Underwriting Engine Error
        </div>
        <p className="mt-1.5 text-xs text-rose-700">{error}</p>
        <p className="mt-2 text-xs text-rose-600">
          Ensure FastAPI backend is running on port 8000.
        </p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="flex h-96 items-center justify-center rounded-2xl border border-slate-200 bg-white p-8">
        <p className="text-sm text-slate-500 animate-pulse">
          Initializing calibrated credit risk engine...
        </p>
      </div>
    );
  }

  const pdPercent = data.calibrated_pd * 100;
  const foirPercent = data.normalized_foir * 100;

  // Gauge needle angle (-90deg to +90deg mapped over 0% to 25% PD)
  const clampedPd = Math.min(Math.max(pdPercent, 0), 25);
  const needleAngle = -90 + (clampedPd / 25) * 180;

  const verdictStyles = {
    APPROVE: {
      banner: 'border-emerald-200 bg-emerald-50/70',
      badge: 'bg-emerald-600 text-white',
      title: 'text-emerald-950',
      subtitle: 'text-emerald-800',
      icon: <CheckCircle2 className="h-6 w-6 text-emerald-600" />,
      headline: 'DECISION: APPROVED (STANDARD TERMS)',
    },
    REVIEW: {
      banner: 'border-amber-200 bg-amber-50/70',
      badge: 'bg-amber-600 text-white',
      title: 'text-amber-950',
      subtitle: 'text-amber-800',
      icon: <AlertCircle className="h-6 w-6 text-amber-600" />,
      headline: 'DECISION: MANUAL REVIEW REQUIRED',
    },
    DECLINE: {
      banner: 'border-rose-200 bg-rose-50/70',
      badge: 'bg-rose-600 text-white',
      title: 'text-rose-950',
      subtitle: 'text-rose-800',
      icon: <XCircle className="h-6 w-6 text-rose-600" />,
      headline: 'DECISION: DECLINE (STANDARD TERMS)',
    },
  }[data.decision];

  const maxAbsShap = Math.max(
    ...(data.shap_drivers?.map((d) => Math.abs(d.shap_value)) || [0.05]),
    0.01
  );

  return (
    <div className={`space-y-5 transition-opacity ${loading ? 'opacity-75' : 'opacity-100'}`}>
      {/* 1. Hero Decision Banner */}
      <section className={`rounded-2xl border p-5 shadow-2xs ${verdictStyles.banner}`}>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3.5">
            <div className="mt-0.5 rounded-xl bg-white p-2 shadow-2xs">
              {verdictStyles.icon}
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className={`text-base font-bold tracking-tight ${verdictStyles.title}`}>
                  {verdictStyles.headline}
                </h2>
                <span className="rounded-md bg-white/90 px-2 py-0.5 text-[11px] font-semibold text-slate-700 border border-slate-200/70">
                  {data.segment}
                </span>
              </div>
              <p className={`mt-1 text-xs font-medium ${verdictStyles.subtitle}`}>
                Policy Tier: {data.policy_tier}
                {data.counter_offer?.available && data.decision !== 'APPROVE'
                  ? ' • Actionable Counter-Offer Recourse Generated'
                  : ''}
              </p>
            </div>
          </div>

          <span
            className={`rounded-lg px-3 py-1 text-xs font-bold tracking-wider uppercase ${verdictStyles.badge}`}
          >
            {data.decision}
          </span>
        </div>

        {data.guardrail_triggered && (
          <div className="mt-3.5 flex items-center gap-2 rounded-xl bg-white/80 px-3.5 py-2 text-xs font-medium text-slate-800 border border-slate-200/80">
            <ShieldAlert className="h-4 w-4 text-amber-600 shrink-0" />
            <span>Guardrail Note: {data.guardrail_triggered}</span>
          </div>
        )}
      </section>

      {/* 2. Risk Diagnostics (SVG Gauge + KPIs) & SHAP Attribution */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-2xs">
        <h3 className="text-sm font-semibold text-slate-900 mb-4">
          Risk Diagnostics & Probability of Default (PD)
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-5 items-center">
          {/* Custom SVG Calibrated PD Gauge */}
          <div className="md:col-span-5 flex flex-col items-center justify-center rounded-xl border border-slate-100 bg-slate-50/60 p-4">
            <svg viewBox="0 0 220 125" className="w-full max-w-[220px] overflow-visible">
              {/* Background Track */}
              <path
                d="M 20 105 A 90 90 0 0 1 200 105"
                fill="none"
                stroke="#e2e8f0"
                strokeWidth="16"
                strokeLinecap="round"
              />
              {/* Emerald Low Risk Segment */}
              <path
                d="M 20 105 A 90 90 0 0 1 82 20"
                fill="none"
                stroke="#10b981"
                strokeWidth="16"
                strokeLinecap="round"
              />
              {/* Amber Review Segment */}
              <path
                d="M 88 18 A 90 90 0 0 1 148 27"
                fill="none"
                stroke="#f59e0b"
                strokeWidth="16"
              />
              {/* Rose High Risk Segment */}
              <path
                d="M 154 31 A 90 90 0 0 1 200 105"
                fill="none"
                stroke="#f43f5e"
                strokeWidth="16"
                strokeLinecap="round"
              />
              {/* Needle */}
              <g transform={`translate(110, 105) rotate(${needleAngle})`}>
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="-72"
                  stroke="#0f172a"
                  strokeWidth="3"
                  strokeLinecap="round"
                />
                <circle cx="0" cy="0" r="6" fill="#0f172a" />
              </g>
            </svg>
            <div className="-mt-2 text-center">
              <p className="text-2xl font-bold text-slate-900 tabular-nums">
                {pdPercent.toFixed(2)}%
              </p>
              <p className="text-[11px] font-medium text-slate-500">
                Platt-Calibrated Default Probability
              </p>
            </div>
          </div>

          {/* 3 Key Financial & Policy Metrics */}
          <div className="md:col-span-7 grid grid-cols-1 sm:grid-cols-3 md:grid-cols-1 gap-2.5">
            <div className="flex items-center justify-between rounded-xl border border-slate-100 bg-slate-50/70 px-4 py-3">
              <div>
                <p className="text-xs font-medium text-slate-500">Normalized FOIR</p>
                <p className="text-[11px] text-slate-400">Policy Cap: 40.0%</p>
              </div>
              <p
                className={`text-base font-bold tabular-nums ${
                  foirPercent > 40 ? 'text-amber-600' : 'text-slate-900'
                }`}
              >
                {foirPercent.toFixed(2)}%
              </p>
            </div>

            <div className="flex items-center justify-between rounded-xl border border-slate-100 bg-slate-50/70 px-4 py-3">
              <div>
                <p className="text-xs font-medium text-slate-500">Expected Net Profit</p>
                <p className="text-[11px] text-slate-400">Risk-adjusted unit economics</p>
              </div>
              <p
                className={`text-base font-bold tabular-nums ${
                  data.expected_profit >= 0 ? 'text-emerald-600' : 'text-rose-600'
                }`}
              >
                {data.expected_profit >= 0 ? '+' : ''}
                {formatINR(data.expected_profit)}
              </p>
            </div>

            <div className="flex items-center justify-between rounded-xl border border-slate-100 bg-slate-50/70 px-4 py-3">
              <div>
                <p className="text-xs font-medium text-slate-500">Decision Confidence</p>
                <p className="text-[11px] text-slate-400">5-Fold LightGBM Ensemble</p>
              </div>
              <p className="text-base font-bold text-slate-900 tabular-nums">
                {(100 - pdPercent * 0.5).toFixed(1)}%
              </p>
            </div>
          </div>
        </div>

        {/* SHAP Feature Attribution Bars */}
        <div className="mt-6 pt-5 border-t border-slate-100">
          <div className="flex items-center justify-between mb-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Risk Attribution (SHAP TreeExplainer Reason Codes)
            </h4>
            <span className="text-[11px] text-slate-400">Log-Odds Contribution</span>
          </div>

          {data.shap_drivers && data.shap_drivers.length > 0 ? (
            <div className="space-y-3">
              {data.shap_drivers.slice(0, 4).map((driver, idx) => {
                const widthPct = Math.min(
                  100,
                  Math.max(8, (Math.abs(driver.shap_value) / maxAbsShap) * 100)
                );
                const increasesRisk = driver.shap_value >= 0;

                return (
                  <div key={`${driver.feature}-${idx}`} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-800">
                        <span className="font-mono text-[11px] text-slate-500 mr-1.5">
                          [{driver.reason_code}]
                        </span>
                        {driver.label || driver.feature}
                      </span>
                      <span
                        className={`font-mono text-xs font-semibold tabular-nums ${
                          increasesRisk ? 'text-rose-600' : 'text-emerald-600'
                        }`}
                      >
                        {increasesRisk ? '+' : ''}
                        {driver.shap_value.toFixed(4)} SHAP
                      </span>
                    </div>
                    <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          increasesRisk ? 'bg-slate-800' : 'bg-emerald-500'
                        }`}
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              All baseline risk factors remain within standard approval tolerance.
            </p>
          )}
        </div>
      </section>

      {/* 3. Actionable Counterfactual Recourse Card */}
      {data.counter_offer && data.counter_offer.available && data.decision !== 'APPROVE' && (
        <section className="rounded-2xl border border-emerald-200 bg-gradient-to-br from-emerald-50/90 via-white to-emerald-50/40 p-5 shadow-xs">
          <div className="flex items-center justify-between gap-2 mb-2.5">
            <div className="flex items-center gap-2">
              <span className="flex h-6 w-6 items-center justify-center rounded-lg bg-emerald-600 text-white">
                <Sparkles className="h-3.5 w-3.5" />
              </span>
              <h3 className="text-sm font-bold text-emerald-950">
                Actionable Counter-Offer (Approved Recourse Terms)
              </h3>
            </div>
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-800">
              <TrendingUp className="h-3 w-3" />
              Pre-Approved Structure
            </span>
          </div>

          <p className="text-xs text-slate-600 mb-4">
            {data.counter_offer.rationale ||
              'Adjusting principal exposure brings FOIR and Calibrated PD strictly inside approval thresholds.'}
          </p>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 mb-4">
            <div className="rounded-xl border border-emerald-200/70 bg-white p-3">
              <p className="text-[11px] text-slate-500">Recourse Credit</p>
              <p className="mt-0.5 text-sm font-bold text-slate-900 tabular-nums">
                {formatINR(data.counter_offer.recommended_credit)}
              </p>
            </div>
            <div className="rounded-xl border border-emerald-200/70 bg-white p-3">
              <p className="text-[11px] text-slate-500">Adjusted Annuity</p>
              <p className="mt-0.5 text-sm font-bold text-slate-900 tabular-nums">
                {formatINR(data.counter_offer.recommended_annuity)}/mo
              </p>
            </div>
            <div className="rounded-xl border border-emerald-200/70 bg-white p-3">
              <p className="text-[11px] text-slate-500">Resulting PD</p>
              <p className="mt-0.5 text-sm font-bold text-emerald-700 tabular-nums">
                {(data.counter_offer.resulting_pd * 100).toFixed(2)}%
              </p>
            </div>
            <div className="rounded-xl border border-emerald-200/70 bg-white p-3">
              <p className="text-[11px] text-slate-500">Expected Profit</p>
              <p className="mt-0.5 text-sm font-bold text-emerald-700 tabular-nums">
                +{formatINR(data.counter_offer.expected_profit)}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={onApplyCounterOffer}
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-xs font-semibold text-white shadow-xs hover:bg-emerald-700 transition cursor-pointer"
            >
              <span>Apply Counter-Offer & Approve</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={onViewLogs}
              className="text-xs font-medium text-slate-600 hover:text-slate-900 underline underline-offset-4"
            >
              View Decision Audit Trail
            </button>
          </div>
        </section>
      )}
    </div>
  );
};