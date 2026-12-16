import React, { useState } from 'react';
import {
  ShieldCheck,
  SlidersHorizontal,
  BarChart3,
  PieChart,
  FileCheck2,
  UserCheck,
  LogOut,
  ChevronDown,
} from 'lucide-react';

export type ActiveTab = 'workspace' | 'analytics' | 'governance' | 'policy';

interface TopStatusBarProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  apiActive: boolean;
  currentUser: { name: string; role: string };
  onSwitchUser: (user: { name: string; role: string }) => void;
}

const PRESET_ROLES = [
  { name: 'Pruthviraj', role: 'Lead Credit Underwriter' },
  { name: 'Risk Committee', role: 'Model Governance Auditor' },
  { name: 'Guest Reviewer', role: 'Sandbox Evaluator' },
];

export const TopStatusBar: React.FC<TopStatusBarProps> = ({
  activeTab,
  onTabChange,
  apiActive,
  currentUser,
  onSwitchUser,
}) => {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/90 bg-white/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between px-6">
        {/* Brand Identity */}
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-900 text-emerald-400 shadow-xs">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-[15px] font-semibold tracking-tight text-slate-900">
                ThinFile Underwriter
              </span>
              <span className="rounded-md bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium text-slate-600">
                v1.0
              </span>
            </div>
            <p className="text-xs text-slate-500">Credit Risk & Recourse Engine</p>
          </div>
        </div>

        {/* Center Navigation Pills */}
        <nav className="hidden md:flex items-center gap-1 rounded-xl bg-slate-100/80 p-1 border border-slate-200/70">
          <button
            onClick={() => onTabChange('workspace')}
            className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-all ${
              activeTab === 'workspace'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5 text-emerald-600" />
            Underwriting Workspace
          </button>

          <button
            onClick={() => onTabChange('analytics')}
            className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-all ${
              activeTab === 'analytics'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <PieChart className="h-3.5 w-3.5 text-indigo-600" />
            Portfolio & Drift
          </button>

          <button
            onClick={() => onTabChange('governance')}
            className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-all ${
              activeTab === 'governance'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5 text-slate-500" />
            Model Governance & Audit
          </button>

          <button
            onClick={() => onTabChange('policy')}
            className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-all ${
              activeTab === 'policy'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <FileCheck2 className="h-3.5 w-3.5 text-slate-500" />
            Policy Rules & Logs
          </button>
        </nav>

        {/* Right: Minimal Status Dot + Optional Profile Switcher */}
        <div className="flex items-center gap-3">
          <div className="hidden sm:flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600">
            <span
              className={`h-2 w-2 rounded-full ${
                apiActive ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'
              }`}
            />
            <span>{apiActive ? 'Engine Active' : 'Engine Offline'}</span>
          </div>

          <div className="relative">
            <button
              onClick={() => setMenuOpen((o) => !o)}
              className="flex items-center gap-2.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-left transition hover:bg-slate-50"
            >
              <div className="flex h-7 w-7 items-center justify-center rounded-full bg-slate-900 text-xs font-semibold text-white">
                {currentUser.name.charAt(0).toUpperCase()}
              </div>
              <div className="hidden sm:block">
                <p className="text-xs font-semibold text-slate-800 leading-none">
                  {currentUser.name}
                </p>
                <p className="mt-0.5 text-[10px] text-slate-500 leading-none">
                  {currentUser.role}
                </p>
              </div>
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
            </button>

            {menuOpen && (
              <div className="absolute right-0 mt-2 w-60 rounded-xl border border-slate-200 bg-white p-1.5 shadow-lg z-40">
                <div className="px-3 py-2 border-b border-slate-100">
                  <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                    Switch Session Role
                  </p>
                </div>
                {PRESET_ROLES.map((u) => (
                  <button
                    key={u.name}
                    onClick={() => {
                      onSwitchUser(u);
                      setMenuOpen(false);
                    }}
                    className={`mt-1 flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-xs transition ${
                      currentUser.name === u.name
                        ? 'bg-slate-100 font-semibold text-slate-900'
                        : 'text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    <div>
                      <p>{u.name}</p>
                      <p className="text-[10px] text-slate-400">{u.role}</p>
                    </div>
                    {currentUser.name === u.name && (
                      <UserCheck className="h-3.5 w-3.5 text-emerald-600" />
                    )}
                  </button>
                ))}
                <div className="mt-1 border-t border-slate-100 pt-1">
                  <button
                    onClick={() => {
                      onSwitchUser({ name: 'Guest Reviewer', role: 'Read-Only Session' });
                      setMenuOpen(false);
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs text-rose-600 hover:bg-rose-50"
                  >
                    <LogOut className="h-3.5 w-3.5" />
                    Sign out to Guest Mode
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
};