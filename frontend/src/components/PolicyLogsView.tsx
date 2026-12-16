 import React from 'react';
import { Shield, Clock } from 'lucide-react';
import type { AuditLogEntry } from '../types/underwriting';

interface PolicyLogsViewProps {
  logs: AuditLogEntry[];
}

const formatINR = (val: number) =>
  new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 0,
  }).format(val);

export const PolicyLogsView: React.FC<PolicyLogsViewProps> = ({ logs }) => {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-bold text-slate-900">
          Underwriting Policy Guardrails & Live Audit Trail
        </h1>
        <p className="text-xs text-slate-500">
          Deterministic credit policy rules layered above calibrated PD predictions, plus session decision history
        </p>
      </div>

      {/* Policy Rules Summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-2xs">
          <div className="flex items-center gap-2 text-xs font-semibold text-emerald-700 mb-1.5">
            <Shield className="h-4 w-4" />
            Rule 01 • Auto-Approval Band
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Applicants with Calibrated PD within segment cutoff and Normalized FOIR ≤ 40.0% receive straight-through approval.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-2xs">
          <div className="flex items-center gap-2 text-xs font-semibold text-amber-700 mb-1.5">
            <Shield className="h-4 w-4" />
            Rule 02 • True-NTC Guardrail
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            New-to-Credit profiles (≤1 history source) with elevated FOIR are routed to Manual Review or Counter-Offer Recourse.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-2xs">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-800 mb-1.5">
            <Shield className="h-4 w-4" />
            Rule 03 • Bounded Recourse Search
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Counter-offers search lower principal amounts strictly inside training 1st–99th percentile support bounds.
          </p>
        </div>
      </div>

      {/* Live Session Audit Trail Table */}
      <section className="rounded-2xl border border-slate-200/90 bg-white shadow-2xs overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
          <div className="flex items-center gap-2">
            <Clock className="h-4 w-4 text-slate-500" />
            <h3 className="text-sm font-semibold text-slate-900">
              Session Underwriting Decision Log ({logs.length})
            </h3>
          </div>
          <span className="text-xs text-slate-400">Real-time audit trail</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 font-medium border-b border-slate-100">
              <tr>
                <th className="px-6 py-3">Time</th>
                <th className="px-6 py-3">Underwriter</th>
                <th className="px-6 py-3">Applicant ID</th>
                <th className="px-6 py-3">Segment</th>
                <th className="px-6 py-3">Credit Amount</th>
                <th className="px-6 py-3">Calibrated PD</th>
                <th className="px-6 py-3">Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {logs.map((entry) => (
                <tr key={entry.id} className="hover:bg-slate-50/70">
                  <td className="px-6 py-3 font-mono text-slate-500 tabular-nums">
                    {entry.timestamp}
                  </td>
                  <td className="px-6 py-3 font-medium text-slate-800">{entry.underwriter}</td>
                  <td className="px-6 py-3 font-mono text-slate-700">{entry.sk_id_curr}</td>
                  <td className="px-6 py-3 text-slate-600">{entry.segment}</td>
                  <td className="px-6 py-3 font-semibold text-slate-900 tabular-nums">
                    {formatINR(entry.requested_credit)}
                  </td>
                  <td className="px-6 py-3 font-semibold text-slate-800 tabular-nums">
                    {(entry.calibrated_pd * 100).toFixed(2)}%
                  </td>
                  <td className="px-6 py-3">
                    <span
                      className={`inline-flex rounded-md px-2 py-0.5 text-[11px] font-bold ${
                        entry.decision === 'APPROVE'
                          ? 'bg-emerald-100 text-emerald-800'
                          : entry.decision === 'REVIEW'
                          ? 'bg-amber-100 text-amber-800'
                          : 'bg-rose-100 text-rose-800'
                      }`}
                    >
                      {entry.decision}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};