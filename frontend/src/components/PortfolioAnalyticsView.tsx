import { useEffect, useState } from 'react';
import { BarChart3, Activity, CheckCircle2, AlertTriangle, TrendingUp, Database } from 'lucide-react';

interface SegmentMetric {
  segment: string;
  applicant_count: number;
  avg_credit_inr: number;
  avg_monthly_income_inr: number;
  avg_foir_pct: number;
  approval_rate_pct: number;
  review_rate_pct: number;
  avg_pd_pct: number;
  est_segment_profit_inr: number;
}

interface DriftFeature {
  feature: string;
  psi: number;
  status: string;
}

interface AnalyticsPayload {
  total_cohort_size: number;
  segments: SegmentMetric[];
  drift_monitoring: {
    overall_psi: number;
    status: string;
    threshold_green: number;
    threshold_amber: number;
    features: DriftFeature[];
    retraining_recommendation: string;
  };
}

export function PortfolioAnalyticsView() {
  const [data, setData] = useState<AnalyticsPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const rawBase = (import.meta.env.VITE_API_BASE_URL ?? '').trim().replace(/\/+$/, '');
    const apiBase = rawBase ? `${rawBase}/api` : '/api';

    fetch(`${apiBase}/analytics`)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to fetch portfolio analytics');
        return res.json();
      })
      .then((json) => {
        if (active) {
          setData(json);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (active) {
          setError(err.message || 'Analytics unavailable');
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-12 text-center text-sm text-slate-500">
        Querying DuckDB cohort store & computing Population Stability Index (PSI)...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-700">
        Unable to load analytics: {error ?? 'No data returned'}
      </div>
    );
  }

  const totalProfit = data.segments.reduce((acc, s) => acc + (s.est_segment_profit_inr || 0), 0);
  const isStable = data.drift_monitoring.overall_psi < data.drift_monitoring.threshold_green;

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div>
          <div className="flex items-center gap-2">
            <BarChart3 className="h-5 w-5 text-emerald-600" />
            <h2 className="text-lg font-semibold text-slate-900">
              Cohort Business Analytics & PSI Drift Monitor
            </h2>
          </div>
          <p className="mt-1 text-sm text-slate-500">
            Live SQL aggregation across {data.total_cohort_size.toLocaleString('en-IN')} consented DuckDB profiles + production stability tracking
          </p>
        </div>

        <div className="inline-flex items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3.5 py-1.5 text-xs font-medium text-emerald-700">
          <Database className="h-3.5 w-3.5" />
          DuckDB Live SQL • {data.total_cohort_size.toLocaleString('en-IN')} Profiles
        </div>
      </div>

      {/* Top KPI Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Est. Cohort Net Profit</span>
            <TrendingUp className="h-4 w-4 text-emerald-600" />
          </div>
          <div className="mt-2 text-2xl font-bold text-emerald-600">
            +₹{totalProfit.toLocaleString('en-IN')}
          </div>
          <p className="mt-1 text-xs text-slate-400">Risk-adjusted yield across approved segments</p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Population Stability Index (PSI)</span>
            <Activity className="h-4 w-4 text-indigo-600" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-slate-900">
              {data.drift_monitoring.overall_psi.toFixed(4)}
            </span>
            <span
              className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
                isStable ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'
              }`}
            >
              {data.drift_monitoring.status}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Control Limit: PSI &lt; {data.drift_monitoring.threshold_green.toFixed(2)} (No Drift)
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Retraining Governance Status</span>
            {isStable ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            ) : (
              <AlertTriangle className="h-4 w-4 text-amber-600" />
            )}
          </div>
          <div className="mt-2 text-base font-semibold text-slate-900">
            {isStable ? 'Model Weights Healthy' : 'Review Feature Shift'}
          </div>
          <p className="mt-1 text-xs text-slate-500 leading-relaxed">
            {data.drift_monitoring.retraining_recommendation}
          </p>
        </div>
      </div>

      {/* Segment Breakdown SQL Table */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm overflow-x-auto">
        <h3 className="text-base font-semibold text-slate-900">
          Segment-Level Underwriting Funnel & Profitability (Business SQL)
        </h3>
        <p className="mt-0.5 mb-4 text-xs text-slate-500">
          Comparing approval conversion, human-review routing, and expected profit across bureau depth tiers
        </p>

        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
              <th className="py-3 pr-4">Borrower Segment</th>
              <th className="py-3 px-4 text-right">Applicants</th>
              <th className="py-3 px-4 text-right">Avg Credit</th>
              <th className="py-3 px-4 text-right">Avg FOIR</th>
              <th className="py-3 px-4 text-right">Auto-Approve</th>
              <th className="py-3 px-4 text-right">Human Review</th>
              <th className="py-3 px-4 text-right">Avg PD</th>
              <th className="py-3 pl-4 text-right">Est. Net Profit</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {data.segments.map((seg) => (
              <tr key={seg.segment} className="hover:bg-slate-50/70">
                <td className="py-3.5 pr-4 font-semibold text-slate-900">{seg.segment}</td>
                <td className="py-3.5 px-4 text-right text-slate-700">
                  {seg.applicant_count.toLocaleString('en-IN')}
                </td>
                <td className="py-3.5 px-4 text-right text-slate-700">
                  ₹{seg.avg_credit_inr.toLocaleString('en-IN')}
                </td>
                <td className="py-3.5 px-4 text-right text-slate-700">{seg.avg_foir_pct}%</td>
                <td className="py-3.5 px-4 text-right font-medium text-emerald-600">
                  {seg.approval_rate_pct}%
                </td>
                <td className="py-3.5 px-4 text-right font-medium text-amber-600">
                  {seg.review_rate_pct}%
                </td>
                <td className="py-3.5 px-4 text-right text-slate-700">{seg.avg_pd_pct}%</td>
                <td className="py-3.5 pl-4 text-right font-semibold text-emerald-700">
                  +₹{seg.est_segment_profit_inr.toLocaleString('en-IN')}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Feature-Level PSI Drift Bars */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900">
          Feature-Level Population Stability Index (PSI) Breakdown
        </h3>
        <p className="mt-0.5 mb-4 text-xs text-slate-500">
          Measures input distribution shift against training deciles (Green &lt; 0.10 | Amber 0.10–0.25 | Red &gt; 0.25)
        </p>

        <div className="space-y-4">
          {data.drift_monitoring.features.map((f) => {
            const pct = Math.min((f.psi / 0.25) * 100, 100);
            return (
              <div key={f.feature}>
                <div className="flex items-center justify-between text-xs font-medium mb-1.5">
                  <span className="text-slate-800">{f.feature}</span>
                  <span className="font-mono text-emerald-700">
                    PSI = {f.psi.toFixed(4)} ({f.status})
                  </span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-slate-100 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-emerald-500 transition-all"
                    style={{ width: `${Math.max(pct, 6)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}