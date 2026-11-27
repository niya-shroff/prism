import React, { useState } from 'react';
import { BarChart3, Activity, Cpu, Zap, ShieldCheck } from 'lucide-react';

export default function BenchmarksView({ showToast }) {
  const [phase3Results, setPhase3Results] = useState(null);
  const [researchResults, setResearchResults] = useState(null);
  const [loadingP3, setLoadingP3] = useState(false);
  const [loadingResearch, setLoadingResearch] = useState(false);

  const runPhase3 = async () => {
    setLoadingP3(true);
    try {
      const res = await fetch('/api/benchmark', { method: 'POST' });
      const data = await res.json();
      setPhase3Results(data);
      showToast('Phase 3 calibration benchmark complete', 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
    setLoadingP3(false);
  };

  const runResearch = async () => {
    setLoadingResearch(true);
    try {
      const res = await fetch('/api/research/evaluate', { method: 'POST' });
      const data = await res.json();
      setResearchResults(data);
      showToast(`Architecture A-F research suite complete in ${data.total_suite_time_s}s`, 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
    setLoadingResearch(false);
  };

  return (
    <div className="space-y-6">
      {/* Action Header */}
      <div className="glass rounded-2xl p-5 border border-white/10 flex flex-wrap justify-between items-center gap-4">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-[#72b0ff]" />
            Architecture A-F Empirical Benchmark Suite
          </h3>
          <p className="text-xs text-[#8b9bb4] mt-1 max-w-xl">
            Reproducible empirical evaluation testing whether hybrid small decision heads outperform monolithic
            zero-shot models and raw linear probes on Accuracy, Expected Calibration Error (ECE), and Brier score.
          </p>
        </div>

        <div className="flex gap-2">
          <button
            onClick={runPhase3}
            disabled={loadingP3}
            className="px-4 py-2 rounded-xl bg-white/5 hover:bg-white/10 text-white border border-white/10 text-xs font-semibold cursor-pointer"
          >
            {loadingP3 ? 'Running...' : 'Run Phase 3 Calibration'}
          </button>
          <button
            onClick={runResearch}
            disabled={loadingResearch}
            className="px-5 py-2 rounded-xl bg-[#72b0ff] text-[#090b10] font-semibold text-xs hover:opacity-90 active:scale-95 transition-all shadow-lg shadow-[#72b0ff]/20 cursor-pointer"
          >
            {loadingResearch ? 'Evaluating Architectures A-F...' : 'Run Architecture A-F Suite'}
          </button>
        </div>
      </div>

      {/* Architecture A-F Research Results */}
      {researchResults && (
        <div className="glass rounded-2xl border border-white/10 overflow-hidden animate-fade-in">
          <div className="p-4 border-b border-white/5 font-semibold text-sm text-white flex items-center justify-between">
            <span className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-[#3fb950]" />
              Quantitative Comparison Table (Held-Out Test Set: {researchResults.n_test} Photos)
            </span>
            <span className="text-xs font-mono text-[#8b9bb4]">
              Runtime: {researchResults.total_suite_time_s}s
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-white/5 text-[#8b9bb4] uppercase tracking-wider">
                <tr>
                  <th className="py-3 px-4">Arch</th>
                  <th className="py-3 px-4">Model Architecture</th>
                  <th className="py-3 px-4">Accuracy</th>
                  <th className="py-3 px-4">ECE (Calib Error)</th>
                  <th className="py-3 px-4">Brier Score</th>
                  <th className="py-3 px-4">Latency/Image</th>
                  <th className="py-3 px-4">Peak RAM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 text-white/80">
                {researchResults.architectures?.map((a) => (
                  <tr
                    key={a.id}
                    className={`hover:bg-white/5 transition-colors ${
                      a.id === 'F' ? 'bg-[#72b0ff]/5 font-semibold text-white' : ''
                    }`}
                  >
                    <td className="py-3 px-4 font-mono font-bold text-[#72b0ff]">Arch {a.id}</td>
                    <td className="py-3 px-4">
                      <div className="font-semibold text-white">{a.name}</div>
                      <div className="text-[11px] text-[#8b9bb4]">{a.description}</div>
                    </td>
                    <td className="py-3 px-4 font-mono text-sm text-white font-bold">
                      {(a.accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4 font-mono text-[#8b9bb4]">{a.ece?.toFixed(4)}</td>
                    <td className="py-3 px-4 font-mono text-[#8b9bb4]">{a.brier?.toFixed(4)}</td>
                    <td className="py-3 px-4 font-mono">{a.latency_ms?.toFixed(2)} ms</td>
                    <td className="py-3 px-4 font-mono text-[#8b9bb4]">{a.peak_ram_mb} MB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Phase 3 Calibration Results */}
      {phase3Results && (
        <div className="glass rounded-2xl border border-white/10 overflow-hidden animate-fade-in">
          <div className="p-4 border-b border-white/5 font-semibold text-sm text-white flex items-center gap-2">
            <Zap className="w-4 h-4 text-[#d29922]" />
            Phase 3 Calibration Breakdown
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 p-4">
            {phase3Results.models?.map((m, i) => (
              <div key={i} className="p-3.5 rounded-xl bg-black/40 border border-white/5 space-y-1.5">
                <div className="text-xs font-bold text-white truncate">{m.name}</div>
                <div className="text-lg font-mono font-extrabold text-[#72b0ff]">
                  {(m.accuracy * 100).toFixed(1)}%
                </div>
                <div className="text-[11px] text-[#8b9bb4] flex justify-between">
                  <span>ECE: {m.ece?.toFixed(4)}</span>
                  <span>Brier: {m.brier?.toFixed(4)}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
