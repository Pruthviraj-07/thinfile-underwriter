import { useState } from 'react';
import { TopStatusBar, type ActiveTab } from './components/TopStatusBar';
import { WhatIfSimulator } from './components/WhatIfSimulator';
import { DecisionCanvas } from './components/DecisionCanvas';
import { GovernanceView } from './components/GovernanceView';
import { PolicyLogsView } from './components/PolicyLogsView';
import { PortfolioAnalyticsView } from './components/PortfolioAnalyticsView';
import { useUnderwriter } from './hooks/useUnderwriter';

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('workspace');
  const [currentUser, setCurrentUser] = useState({
    name: 'Pruthviraj',
    role: 'Lead Credit Underwriter',
  });

  const {
    apiActive,
    applicants,
    selectedApplicant,
    selectApplicantProfile,
    inputs,
    updateInput,
    resetToBase,
    applyCounterOffer,
    recalculateNow,
    decisionData,
    loading,
    error,
    auditLogs,
  } = useUnderwriter(currentUser.name);

  return (
    <div className="min-h-screen bg-[#f8fafc] text-slate-900">
      <TopStatusBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        apiActive={apiActive}
        currentUser={currentUser}
        onSwitchUser={setCurrentUser}
      />

      <main className="mx-auto max-w-[1440px] px-6 py-6">
        {activeTab === 'workspace' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-5">
              <WhatIfSimulator
                applicants={applicants}
                selectedApplicant={selectedApplicant}
                onSelectApplicant={selectApplicantProfile}
                inputs={inputs}
                onUpdateInput={updateInput}
                onRecalculate={recalculateNow}
                onReset={resetToBase}
                loading={loading}
              />
            </div>

            <div className="lg:col-span-7">
              <DecisionCanvas
                data={decisionData}
                loading={loading}
                error={error}
                onApplyCounterOffer={applyCounterOffer}
                onViewLogs={() => setActiveTab('policy')}
              />
            </div>
          </div>
        )}

        {activeTab === 'analytics' && <PortfolioAnalyticsView />}

        {activeTab === 'governance' && <GovernanceView />}

        {activeTab === 'policy' && <PolicyLogsView logs={auditLogs} />}
      </main>
    </div>
  );
}

export default App;