import React, { useState, useEffect } from 'react';
import { ShieldCheck, CheckCircle2, AlertTriangle, Clock, RefreshCw } from 'lucide-react';

export default function HarnessRunsView({ showToast }) {
  const [runs, setRuns] = useState([]);

  const fetchRuns = async () => {
    try {
      const res = await fetch('/api/runs');
      const data = await res.json();
      setRuns(data.runs || []);
    } catch (err) {
      showToast('Failed to load runs history', 'error');
    }
  };

  useEffect(() => {
    fetchRuns();
  }, []);

  return (
    <div className="space-y-6">
      <div className="glass rounded-2xl p-5 border border-white/10 flex justify-between items-center">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-[#3fb950]" />
            Multi-Agent State Machine Verification Audits
          </h3>
          <p className="text-xs text-[#8b9bb4] mt-1 max-w-xl">
            Inspired by the gemma-harness architecture: each execution logs deterministic pre/post checks
            (count bounds, redundancy constraints, opinion grounding) and auto-recovery traces.
          </p>
        </div>
        <button
          onClick={fetchRuns}
          className="px-3.5 py-2 rounded-xl bg-white/5 hover:bg-white/10 text-white border border-white/10 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" /> Refresh Audits
        </button>
      </div>

      <div className="space-y-4">
        {runs.map((run) => {
          let verification = {};
          try {
            verification = JSON.parse(run.verification_json || '{}');
          } catch (e) {}

          const checks = verification.verifications || {};

          return (
            <div
              key={run.run_id}
              className="glass-card rounded-2xl p-5 border border-white/10 space-y-3 hover:border-white/20 transition-colors"
            >
              <div className="flex justify-between items-start gap-4">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-bold text-[#72b0ff] bg-[#72b0ff]/10 px-2.5 py-0.5 rounded-md border border-[#72b0ff]/20">
                      {run.run_id}
                    </span>
                    <span
                      className={`text-[11px] font-bold px-2 py-0.5 rounded-full border ${
                        run.status === 'completed'
                          ? 'bg-[#3fb950]/20 text-[#3fb950] border-[#3fb950]/30'
                          : 'bg-[#d29922]/20 text-[#d29922] border-[#d29922]/30'
                      }`}
                    >
                      {run.status.toUpperCase()}
                    </span>
                  </div>
                  <h4 className="text-sm font-semibold text-white mt-1.5">{run.brief}</h4>
                </div>
                <span className="text-[11px] font-mono text-[#8b9bb4] flex items-center gap-1">
                  <Clock className="w-3 h-3" /> {run.created_at}
                </span>
              </div>

              {/* Verification Checklist Badges */}
              <div className="pt-2 border-t border-white/5 flex flex-wrap gap-2 items-center">
                <span className="text-xs text-[#8b9bb4] font-medium mr-1">Deterministic Checks:</span>
                {Object.entries(checks).map(([checkName, checkData]) => (
                  <span
                    key={checkName}
                    className={`text-xs px-2.5 py-1 rounded-xl flex items-center gap-1.5 border ${
                      checkData.passed
                        ? 'bg-[#3fb950]/10 text-[#3fb950] border-[#3fb950]/20'
                        : 'bg-[#f85149]/10 text-[#f85149] border-[#f85149]/20'
                    }`}
                  >
                    {checkData.passed ? (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    ) : (
                      <AlertTriangle className="w-3.5 h-3.5" />
                    )}
                    <span className="font-mono">{checkName.replace('_', ' ')}</span>
                  </span>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
