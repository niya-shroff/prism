import React, { useState, useEffect } from 'react';
import { ShieldCheck, CheckCircle2, AlertTriangle, Clock, RefreshCw, Activity, ChevronDown, ChevronRight } from 'lucide-react';

export default function HarnessRunsView({ showToast }) {
  const [runs, setRuns] = useState([]);
  const [telemetry, setTelemetry] = useState(null);
  const [expandedRun, setExpandedRun] = useState(null);
  const [tracesByRun, setTracesByRun] = useState({});

  const fetchRuns = async () => {
    try {
      const [runsRes, telRes] = await Promise.all([fetch('/api/runs'), fetch('/api/telemetry')]);
      const runsData = await runsRes.json();
      setRuns(runsData.runs || []);
      if (telRes.ok) {
        const telData = await telRes.json();
        setTelemetry(telData);
      }
    } catch (err) {
      showToast('Failed to load runs history', 'error');
    }
  };

  const toggleTrace = async (runId) => {
    if (expandedRun === runId) {
      setExpandedRun(null);
      return;
    }
    setExpandedRun(runId);
    if (!tracesByRun[runId]) {
      try {
        const res = await fetch(`/api/runs/${runId}/traces`);
        if (res.ok) {
          const data = await res.json();
          setTracesByRun((prev) => ({ ...prev, [runId]: data.spans || [] }));
        }
      } catch (e) {
        showToast('Failed to load trace spans', 'error');
      }
    }
  };

  useEffect(() => {
    fetchRuns();
  }, []);

  const tel = telemetry?.telemetry;

  return (
    <div className="space-y-6">
      <div className="glass rounded-2xl p-5 border border-white/10 flex justify-between items-center">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-[#3fb950]" />
            Multi-Agent State Machine & Trace Inspector
          </h3>
          <p className="text-xs text-[#8b9bb4] mt-1 max-w-xl">
            Per-run execution timelines, deterministic pre/post verification, calibration abstention telemetry,
            and OpenRouter System 2 token/cost breakdowns.
          </p>
        </div>
        <button
          onClick={fetchRuns}
          className="px-3.5 py-2 rounded-xl bg-white/5 hover:bg-white/10 text-white border border-white/10 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" /> Refresh Audits
        </button>
      </div>

      {tel && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="glass-card rounded-xl p-3.5 border border-white/10">
            <div className="text-[11px] text-[#8b9bb4]">Abstention Rate</div>
            <div className="text-lg font-bold text-white mt-0.5">{(tel.abstention_rate * 100).toFixed(1)}%</div>
            <div className="text-[10px] text-[#8b9bb4]">{tel.abstention_count} / {tel.total_opinions} opinions</div>
          </div>
          <div className="glass-card rounded-xl p-3.5 border border-white/10">
            <div className="text-[11px] text-[#8b9bb4]">Recovery Rate</div>
            <div className="text-lg font-bold text-white mt-0.5">{(tel.recovery_rate * 100).toFixed(1)}%</div>
            <div className="text-[10px] text-[#8b9bb4]">{tel.recovery_invocations} / {tel.total_runs} runs</div>
          </div>
          <div className="glass-card rounded-xl p-3.5 border border-white/10">
            <div className="text-[11px] text-[#8b9bb4]">Mean Max Similarity</div>
            <div className="text-lg font-bold text-white mt-0.5">{tel.max_similarity_mean.toFixed(3)}</div>
            <div className="text-[10px] text-[#8b9bb4]">Redundancy ceiling 0.880</div>
          </div>
          <div className="glass-card rounded-xl p-3.5 border border-white/10">
            <div className="text-[11px] text-[#8b9bb4]">OpenRouter System 2</div>
            <div className="text-lg font-bold text-white mt-0.5">{tel.openrouter_tokens} tok</div>
            <div className="text-[10px] text-[#8b9bb4]">${tel.openrouter_cost_usd.toFixed(4)} ({tel.openrouter_calls} calls)</div>
          </div>
        </div>
      )}

      <div className="space-y-4">
        {runs.map((run) => {
          let verification = {};
          try {
            verification = JSON.parse(run.verification_json || '{}');
          } catch (e) {}

          const checks = verification.verifications || {};
          const isExpanded = expandedRun === run.run_id;
          const spans = tracesByRun[run.run_id] || [];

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
                    {verification.duration_ms !== undefined && (
                      <span className="text-[11px] font-mono text-[#8b9bb4]">
                        {verification.duration_ms} ms
                      </span>
                    )}
                  </div>
                  <h4 className="text-sm font-semibold text-white mt-1.5">{run.brief}</h4>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-[11px] font-mono text-[#8b9bb4] flex items-center gap-1">
                    <Clock className="w-3 h-3" /> {run.created_at}
                  </span>
                  <button
                    onClick={() => toggleTrace(run.run_id)}
                    className="px-2.5 py-1 rounded-lg bg-white/5 hover:bg-white/10 text-xs text-[#72b0ff] border border-white/10 flex items-center gap-1 cursor-pointer"
                  >
                    <Activity className="w-3 h-3" />
                    Traces
                    {isExpanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                  </button>
                </div>
              </div>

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

              {isExpanded && (
                <div className="pt-3 border-t border-white/10 space-y-1.5">
                  <div className="text-xs font-semibold text-[#8b9bb4]">Execution Trace Spans</div>
                  {spans.length === 0 ? (
                    <div className="text-xs text-[#8b9bb4]">No trace spans recorded for this run.</div>
                  ) : (
                    <div className="space-y-1">
                      {spans.map((sp) => (
                        <div
                          key={sp.span_id}
                          className="flex items-center justify-between text-xs font-mono bg-black/20 px-3 py-1.5 rounded-lg border border-white/5"
                        >
                          <div className="flex items-center gap-2">
                            <span className={sp.status === 'ok' ? 'text-[#3fb950]' : 'text-[#d29922]'}>
                              [{sp.status}]
                            </span>
                            <span className="text-white">{sp.name}</span>
                            <span className="text-[#8b9bb4]">({sp.kind})</span>
                          </div>
                          <span className="text-[#72b0ff]">{sp.duration_ms.toFixed(2)} ms</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
