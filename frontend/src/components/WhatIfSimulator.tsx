 import React from 'react';
import { RefreshCw, RotateCcw, AlertTriangle, CheckCircle2 } from 'lucide-react';
import type { ApplicantSummary } from '../types/underwriting';
import type { SimulationInputs } from '../hooks/useUnderwriter';

interface WhatIfSimulatorProps {
  applicants: ApplicantSummary[];
  selectedApplicant: ApplicantSummary | null;
  onSelectApplicant: (app: ApplicantSummary) => void;
  inputs: SimulationInputs;
  onUpdateInput: <K extends keyof SimulationInputs>(key: K, val: SimulationInputs[K]) => void;
  onRecalculate: () => void;
  onReset: () => void;
  loading: boolean;
}

const formatINR = (val: number) =>
  new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 0,
  }).format(val);

export const WhatIfSimulator: React.FC<WhatIfSimulatorProps> = ({
  applicants,
  selectedApplicant,
  onSelectApplicant,
  inputs,
  onUpdateInput,
  onRecalculate,
  onReset,
  loading,
}) => {
  const liveFoir =
    inputs.amt_income_total > 0 ? (inputs.amt_annuity / inputs.amt_income_total) * 100 : 0;
  const isFoirHigh = liveFoir > 40;

  return (
    <div className="space-y-5">
      {/* Card 1: Curated Applicant Profile */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-2xs">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-sm font-semibold text-slate-900">
            1. Applicant Profile & Cash Flow
          </h2>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
            Holdout Cohort
          </span>
        </div>

        <label className="block text-xs font-medium text-slate-500 mb-1.5">
          Select Evaluation Candidate
        </label>
        <select
          value={selectedApplicant?.sk_id_curr ?? ''}
          onChange={(e) => {
            const found = applicants.find((a) => a.sk_id_curr === Number(e.target.value));
            if (found) onSelectApplicant(found);
          }}
          className="w-full rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2.5 text-sm font-medium text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none transition"
        >
          {applicants.map((app) => (
            <option key={app.sk_id_curr} value={app.sk_id_curr}>
              SK_ID_CURR: {app.sk_id_curr} ({app.segment} |{' '}
              {app.ext_source_count === 0
                ? 'No Bureau History'
                : `${app.ext_source_count} Bureau Sources`}
              )
            </option>
          ))}
        </select>

        {selectedApplicant && (
          <div className="mt-4 grid grid-cols-3 gap-2.5">
            <div className="rounded-xl border border-slate-100 bg-slate-50/70 p-3">
              <p className="text-[11px] text-slate-500">Base Income</p>
              <p className="mt-0.5 text-sm font-semibold text-slate-900 tabular-nums">
                {formatINR(selectedApplicant.amt_income_total)}
              </p>
            </div>
            <div className="rounded-xl border border-slate-100 bg-slate-50/70 p-3">
              <p className="text-[11px] text-slate-500">Education</p>
              <p className="mt-0.5 truncate text-sm font-semibold text-slate-900">
                {selectedApplicant.name_education_type || 'Secondary'}
              </p>
            </div>
            <div className="rounded-xl border border-slate-100 bg-slate-50/70 p-3">
              <p className="text-[11px] text-slate-500">Data Sources</p>
              <p className="mt-0.5 text-sm font-semibold text-slate-900 tabular-nums">
                {selectedApplicant.n_history_sources} AA / Hist
              </p>
            </div>
          </div>
        )}
      </section>

      {/* Card 2: Interactive What-If Sliders */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-2xs">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              2. Live What-If Loan Simulator
            </h2>
            <p className="text-xs text-slate-500">
              Adjust terms to test policy guardrails & PD sensitivity
            </p>
          </div>
        </div>

        <div className="space-y-4">
          {/* Slider 1: Credit Amount */}
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">Requested Credit (AMT_CREDIT)</span>
              <span className="font-semibold text-slate-900 tabular-nums">
                {formatINR(inputs.amt_credit)}
              </span>
            </div>
            <input
              type="range"
              min={30000}
              max={1500000}
              step={10000}
              value={inputs.amt_credit}
              onChange={(e) => onUpdateInput('amt_credit', Number(e.target.value))}
              className="w-full accent-slate-900 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-slate-400 tabular-nums">
              <span>₹30k</span>
              <span>₹15L</span>
            </div>
          </div>

          {/* Slider 2: Monthly Annuity */}
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">Monthly Annuity (AMT_ANNUITY)</span>
              <span className="font-semibold text-slate-900 tabular-nums">
                {formatINR(inputs.amt_annuity)}/mo
              </span>
            </div>
            <input
              type="range"
              min={2000}
              max={90000}
              step={500}
              value={inputs.amt_annuity}
              onChange={(e) => onUpdateInput('amt_annuity', Number(e.target.value))}
              className="w-full accent-slate-900 cursor-pointer"
            />
          </div>

          {/* Slider 3: Monthly Income */}
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">
                Verified Monthly Income (AMT_INCOME)
              </span>
              <span className="font-semibold text-slate-900 tabular-nums">
                {formatINR(inputs.amt_income_total)}/mo
              </span>
            </div>
            <input
              type="range"
              min={12000}
              max={300000}
              step={2000}
              value={inputs.amt_income_total}
              onChange={(e) => onUpdateInput('amt_income_total', Number(e.target.value))}
              className="w-full accent-slate-900 cursor-pointer"
            />
          </div>

          {/* Slider 4: Employment Length */}
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">Employment Tenure</span>
              <span className="font-semibold text-slate-900 tabular-nums">
                {inputs.employment_months} months
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={180}
              step={1}
              value={inputs.employment_months}
              onChange={(e) => onUpdateInput('employment_months', Number(e.target.value))}
              className="w-full accent-slate-900 cursor-pointer"
            />
          </div>
        </div>

        {/* Live FOIR Strip + Action Buttons */}
        <div className="mt-5 pt-4 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              onClick={onRecalculate}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white shadow-xs hover:bg-slate-800 disabled:opacity-50 transition"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              Recalculate
            </button>
            <button
              onClick={onReset}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>

          <div
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium tabular-nums ${
              isFoirHigh
                ? 'bg-amber-50 text-amber-800 border border-amber-200/80'
                : 'bg-emerald-50 text-emerald-800 border border-emerald-200/80'
            }`}
          >
            {isFoirHigh ? (
              <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
            ) : (
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
            )}
            <span>Live FOIR: {liveFoir.toFixed(1)}% (Cap: 40%)</span>
          </div>
        </div>
      </section>
    </div>
  );
};