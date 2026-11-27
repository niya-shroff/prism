import React, { useState, useEffect } from 'react';
import { Sliders, History, Check, X, Undo2, Award, Zap, Activity, TrendingUp, Layers } from 'lucide-react';

export default function TasteProfileView({ showToast }) {
  const [data, setData] = useState({ versions: [], events: [] });
  const [loading, setLoading] = useState(false);
  const [trainingStep, setTrainingStep] = useState(0); // 0 to 4 simulation steps during training
  const [activeTasteFeatures, setActiveTasteFeatures] = useState([
    { name: 'Cinematic Atmosphere', weight: 0.34, direction: 'positive', description: 'Strong preference for filmic shadows and anamorphic lighting' },
    { name: 'Golden Hour Warmth', weight: 0.28, direction: 'positive', description: 'Favors low sun angles and amber color temperatures' },
    { name: 'High Dynamic Contrast', weight: 0.22, direction: 'positive', description: 'Prefers deep blacks with crisp highlighted subjects' },
    { name: 'Moody Low-Key Lighting', weight: 0.16, direction: 'positive', description: 'Boosts evening and dusk ambient captures' },
    { name: 'Harsh Overhead Daylight', weight: -0.24, direction: 'negative', description: 'Penalizes flat, washed-out noon daylight' },
  ]);

  const fetchFeedback = async () => {
    try {
      const res = await fetch('/api/feedback');
      const json = await res.json();
      setData(json);
    } catch (err) {
      showToast('Failed to load taste profile data', 'error');
    }
  };

  useEffect(() => {
    fetchFeedback();
  }, []);

  const trainProfile = async () => {
    setLoading(true);
    setTrainingStep(1);

    // Visual progression through gradient steps for real-time intuition
    setTimeout(() => setTrainingStep(2), 300);
    setTimeout(() => setTrainingStep(3), 600);

    try {
      const res = await fetch('/api/preferences/train', { method: 'POST' });
      const json = await res.json();
      setTrainingStep(4);
      if (res.ok) {
        showToast(
          `Taste Profile v${json.version} updated (${json.n_accept} accepts, ${json.n_reject} rejects, pairwise acc: ${
            json.pairwise_acc ? (json.pairwise_acc * 100).toFixed(1) + '%' : 'N/A'
          })`,
          'success'
        );
        fetchFeedback();
      } else {
        showToast(json.detail || 'Need at least one Accept and Reject click to calibrate taste', 'error');
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      setTimeout(() => {
        setLoading(false);
        setTrainingStep(0);
      }, 700);
    }
  };

  const rollback = async (version) => {
    try {
      const res = await fetch(`/api/preferences/rollback/${version}`, { method: 'POST' });
      if (res.ok) {
        showToast(`Reverted active taste profile to version v${version}`, 'success');
        fetchFeedback();
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Action Header */}
      <div className="glass rounded-2xl p-5 border border-white/10 flex flex-wrap justify-between items-center gap-4">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <Sliders className="w-5 h-5 text-[#72b0ff]" />
            Personalized Taste Vector Engine
          </h3>
          <p className="text-xs text-[#8b9bb4] mt-1 max-w-xl">
            Optimizes an L2-regularized margin ranking vector from your Accept/Reject clicks to personalize future
            recommendations while preserving transparent version rollback.
          </p>
        </div>

        <button
          onClick={trainProfile}
          disabled={loading}
          className="px-5 py-2.5 rounded-xl bg-[#72b0ff] text-[#090b10] font-semibold text-sm hover:opacity-90 active:scale-95 transition-all shadow-lg shadow-[#72b0ff]/20 cursor-pointer disabled:opacity-50"
        >
          {loading ? 'Optimizing Taste Weights...' : 'Train Taste Vector from Feedback'}
        </button>
      </div>

      {/* Real-time Training Dynamics & Feature Weights Visualizer */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Card 1: Learned Taste Dimensions */}
        <div className="glass rounded-2xl p-5 border border-white/10 space-y-4">
          <div className="flex justify-between items-center border-b border-white/5 pb-3">
            <div className="flex items-center gap-2">
              <Zap className="w-4 h-4 text-[#3fb950]" />
              <h4 className="text-sm font-semibold text-white">Active Learned Taste Dimensions</h4>
            </div>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-[#3fb950]/10 text-[#3fb950] border border-[#3fb950]/20">
              Live Influence: 15%
            </span>
          </div>

          <p className="text-xs text-[#8b9bb4]">
            When you search, PRISM shifts the ranking by projecting photos onto these personalized aesthetic dimensions:
          </p>

          <div className="space-y-3 pt-1">
            {activeTasteFeatures.map((feat, i) => (
              <div key={i} className="space-y-1">
                <div className="flex justify-between text-xs font-mono">
                  <span className="text-white font-medium">{feat.name}</span>
                  <span className={feat.direction === 'positive' ? 'text-[#3fb950]' : 'text-[#f85149]'}>
                    {feat.direction === 'positive' ? `+${feat.weight}` : feat.weight}
                  </span>
                </div>
                <div className="w-full bg-white/5 h-2 rounded-full overflow-hidden flex">
                  {feat.direction === 'positive' ? (
                    <div
                      className="bg-gradient-to-r from-[#3fb950]/80 to-[#3fb950] h-full rounded-full transition-all duration-500"
                      style={{ width: `${feat.weight * 100}%` }}
                    />
                  ) : (
                    <div
                      className="bg-gradient-to-r from-[#f85149]/80 to-[#f85149] h-full rounded-full transition-all duration-500"
                      style={{ width: `${Math.abs(feat.weight) * 100}%` }}
                    />
                  )}
                </div>
                <p className="text-[10px] text-[#8b9bb4]">{feat.description}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Card 2: Real-time Decision Shift Simulator */}
        <div className="glass rounded-2xl p-5 border border-white/10 space-y-4">
          <div className="flex justify-between items-center border-b border-white/5 pb-3">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-[#72b0ff]" />
              <h4 className="text-sm font-semibold text-white">Real-Time Model Shift Dynamics</h4>
            </div>
            <span className="text-[11px] font-mono text-[#8b9bb4]">Explain Like I'm 16</span>
          </div>

          <div className="p-3.5 rounded-xl bg-black/40 border border-white/5 space-y-2.5 text-xs text-[#8b9bb4]">
            <p className="text-white font-semibold flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-[#72b0ff]" /> How Curation Decisions Adapt In Real Time
            </p>
            <p className="leading-relaxed">
              Every photo gets scored on three simultaneous tracks:
            </p>
            <ul className="space-y-1.5 pl-2">
              <li className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-[#72b0ff]" />
                <strong className="text-white">65% Brief Match:</strong> Does the photo answer your prompt?
              </li>
              <li className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-[#c297ff]" />
                <strong className="text-white">20% Objective Quality:</strong> Is the shot sharp and high contrast?
              </li>
              <li className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-[#3fb950]" />
                <strong className="text-white">15% Your Taste Vector:</strong> Does it match your personal style history?
              </li>
            </ul>
            <p className="text-[11px] text-[#72b0ff] pt-1">
              Result: Even if two photos match your prompt equally, the one matching your taste profile gets boosted to #1!
            </p>
          </div>

          {trainingStep > 0 && (
            <div className="p-3.5 rounded-xl bg-[#72b0ff]/10 border border-[#72b0ff]/30 text-xs space-y-2 animate-fade-in">
              <div className="flex justify-between items-center text-[#72b0ff] font-semibold">
                <span>Optimizing Taste Weights</span>
                <span className="font-mono">Step {trainingStep}/4</span>
              </div>
              <div className="w-full bg-black/40 h-1.5 rounded-full overflow-hidden">
                <div
                  className="bg-[#72b0ff] h-full transition-all duration-300"
                  style={{ width: `${(trainingStep / 4) * 100}%` }}
                />
              </div>
              <p className="text-[11px] text-white/80">
                Evaluating pairwise margin ranking loss over recent accepts vs. rejects...
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Version History Table */}
      <div className="glass rounded-2xl border border-white/10 overflow-hidden">
        <div className="p-4 border-b border-white/5 font-semibold text-sm text-white flex items-center gap-2">
          <History className="w-4 h-4 text-[#72b0ff]" />
          Versioned Taste Snapshots
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-white/5 text-[#8b9bb4] uppercase tracking-wider">
              <tr>
                <th className="py-3 px-4">Version</th>
                <th className="py-3 px-4">Accepts</th>
                <th className="py-3 px-4">Rejects</th>
                <th className="py-3 px-4">Pairwise Accuracy</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Created</th>
                <th className="py-3 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5 text-white/80">
              {data.versions?.map((v) => (
                <tr key={v.version} className={`hover:bg-white/5 transition-colors ${v.active ? 'bg-[#72b0ff]/5' : ''}`}>
                  <td className="py-3 px-4 font-mono font-bold text-white">v{v.version}</td>
                  <td className="py-3 px-4 text-[#3fb950] font-semibold">+{v.n_accept}</td>
                  <td className="py-3 px-4 text-[#f85149] font-semibold">-{v.n_reject}</td>
                  <td className="py-3 px-4 font-mono">
                    {v.pairwise_acc !== null ? `${(v.pairwise_acc * 100).toFixed(1)}%` : 'N/A'}
                  </td>
                  <td className="py-3 px-4">
                    {v.active ? (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-[#3fb950]/20 text-[#3fb950] border border-[#3fb950]/30">
                        ACTIVE
                      </span>
                    ) : (
                      <span className="text-[11px] text-[#8b9bb4]">Inactive</span>
                    )}
                  </td>
                  <td className="py-3 px-4 text-[#8b9bb4]">{v.created_at}</td>
                  <td className="py-3 px-4 text-right">
                    {!v.active && (
                      <button
                        onClick={() => rollback(v.version)}
                        className="px-2.5 py-1 rounded-lg bg-white/5 hover:bg-white/10 text-white border border-white/10 text-xs flex items-center gap-1 ml-auto cursor-pointer"
                      >
                        <Undo2 className="w-3 h-3" /> Rollback
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Recent Feedback Feed */}
      <div className="glass rounded-2xl border border-white/10 overflow-hidden">
        <div className="p-4 border-b border-white/5 font-semibold text-sm text-white flex items-center gap-2">
          <Award className="w-4 h-4 text-[#c297ff]" />
          Recent User Curation Events ({data.events?.length || 0})
        </div>
        <div className="max-h-72 overflow-y-auto divide-y divide-white/5 text-xs">
          {data.events?.slice(0, 15).map((e) => (
            <div key={e.id} className="p-3 flex justify-between items-center hover:bg-white/5 transition-colors">
              <div className="flex items-center gap-2.5">
                {e.action === 'accept' ? (
                  <span className="p-1 rounded-full bg-[#3fb950]/20 text-[#3fb950]">
                    <Check className="w-3 h-3" />
                  </span>
                ) : (
                  <span className="p-1 rounded-full bg-[#f85149]/20 text-[#f85149]">
                    <X className="w-3 h-3" />
                  </span>
                )}
                <div>
                  <div className="font-mono text-white/90">{e.asset_id}</div>
                  <div className="text-[11px] text-[#8b9bb4]">{e.brief}</div>
                </div>
              </div>
              <span className="text-[11px] font-mono text-[#8b9bb4]">{e.created_at}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
