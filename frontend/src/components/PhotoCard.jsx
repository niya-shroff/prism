import React, { useState } from 'react';
import { Check, X, Sparkles, AlertTriangle, Eye, Info, Sliders, Zap } from 'lucide-react';

const SPECIALIST_EL16 = {
  LightingSpecialist: { role: 'Lighting Geek', tip: 'Checks shadows, exposure and color warmth' },
  CompositionSpecialist: { role: 'Framing Director', tip: 'Checks framing, symmetry and sharpness' },
  MoodSpecialist: { role: 'Vibe Checker', tip: 'Decodes the emotional atmosphere' },
  SubjectSpecialist: { role: 'Subject Scout', tip: 'Identifies people, nature, cities or animals' },
  ObjectiveAnalyzer: { role: 'Tech Inspector', tip: 'Measures resolution, sharpness and contrast' },
  VisualArtDirector: { role: 'Creative Director', tip: 'Synthesizes the overall critique' },
  ClipSubjectiveTagger: { role: 'Tag Matcher', tip: 'Matches neural visual concepts' },
};

export default function PhotoCard({ item, index, onFeedback, currentStatus, explainMode = true }) {
  const asset = item.asset || {};
  const metrics = asset.metrics || {};
  const opinions = item.opinions || [];
  const breakdown = item.score_breakdown || {};
  const [localStatus, setLocalStatus] = useState(null);
  const [showDetails, setShowDetails] = useState(false);

  // Status priority: parent prop first, then local optimistic status
  const status = currentStatus !== undefined && currentStatus !== null ? currentStatus : localStatus;

  const handleAction = async (action) => {
    setLocalStatus(action);
    if (onFeedback && asset.id) {
      await onFeedback(asset.id, action);
    }
  };

  const getCardStyle = () => {
    if (status === 'accept') {
      return 'border-[#3fb950] ring-2 ring-[#3fb950]/50 shadow-[0_0_25px_rgba(63,185,80,0.35)]';
    }
    if (status === 'reject') {
      return 'border-[#f85149] ring-2 ring-[#f85149]/50 shadow-[0_0_25px_rgba(248,81,73,0.3)] opacity-70';
    }
    return 'border-white/10 hover:border-white/20 hover:shadow-[0_0_20px_rgba(114,176,255,0.15)]';
  };

  return (
    <div
      className={`glass-card rounded-3xl overflow-hidden flex flex-col transition-all duration-300 transform hover:-translate-y-1 ${getCardStyle()}`}
    >
      {/* Image Container with Badges */}
      <div className="relative aspect-[4/3] bg-black/40 overflow-hidden group">
        <img
          src={`/photos/${encodeURI(asset.rel_path || '')}`}
          alt={asset.id}
          className="w-full h-full object-cover transition-transform duration-500 group-hover:scale-105"
          loading="lazy"
        />

        {/* Top Badges Overlay */}
        <div className="absolute top-3.5 left-3.5 right-3.5 flex justify-between items-start pointer-events-none">
          <span className="px-3 py-1 rounded-full text-xs font-mono font-bold bg-black/65 backdrop-blur-md text-[#72b0ff] border border-[#72b0ff]/30 shadow-md">
            #{index + 1}
          </span>
          <div className="flex gap-2 flex-wrap justify-end">
            {status === 'accept' && (
              <span className="px-3 py-1 rounded-full text-xs font-bold bg-[#3fb950] text-black flex items-center gap-1.5 shadow-lg animate-scale-in">
                <Check className="w-4 h-4 stroke-[3]" /> Accepted
              </span>
            )}
            {status === 'reject' && (
              <span className="px-3 py-1 rounded-full text-xs font-bold bg-[#f85149] text-white flex items-center gap-1.5 shadow-lg animate-scale-in">
                <X className="w-4 h-4 stroke-[3]" /> Rejected
              </span>
            )}
            {breakdown.has_taste === 1.0 && breakdown.taste_shift !== undefined && (
              <span
                className={`px-2.5 py-1 rounded-full text-xs font-mono font-bold flex items-center gap-1 shadow-md backdrop-blur-md ${
                  breakdown.taste_shift > 0
                    ? 'bg-[#3fb950]/20 text-[#3fb950] border border-[#3fb950]/40'
                    : 'bg-white/10 text-white/70 border border-white/20'
                }`}
              >
                <Zap className="w-3.5 h-3.5" />
                {breakdown.taste_shift > 0 ? `+${(breakdown.taste_shift * 100).toFixed(0)}% Taste Boost` : 'Taste Neutral'}
              </span>
            )}
            {item.final_score !== undefined && (
              <span className="px-3 py-1 rounded-full text-xs font-mono font-bold bg-black/65 backdrop-blur-md text-white border border-white/20 shadow-md">
                Score: {item.final_score.toFixed(3)}
              </span>
            )}
          </div>
        </div>

        {/* Specialist Uncertainty Badge */}
        {item.abstain_any && (
          <div className="absolute bottom-3.5 left-3.5 flex items-center gap-1.5 px-3 py-1 rounded-full text-xs bg-[#d29922]/95 text-black font-bold backdrop-blur-md shadow-md">
            <AlertTriangle className="w-4 h-4 stroke-[2.5]" /> Specialist Uncertainty
          </div>
        )}
      </div>

      {/* Card Content Body */}
      <div className="p-5 flex flex-col flex-1 gap-3.5">
        <div className="flex justify-between items-center text-sm text-[#8b9bb4]">
          <span className="font-mono font-medium text-white/90 truncate max-w-[210px]" title={asset.rel_path}>
            {asset.rel_path?.split('/').pop()}
          </span>
          <span className="capitalize px-2.5 py-1 rounded-lg bg-white/5 border border-white/10 text-xs font-medium text-white/80">
            {metrics.orientation || asset.gold_category || 'image'}
          </span>
        </div>

        {/* Real-time Decision Scoring Dynamics Bar */}
        {breakdown.semantic !== undefined && (
          <div className="p-3 rounded-2xl bg-black/40 border border-white/5 space-y-1.5 text-xs">
            <div className="flex justify-between text-white/90 font-mono text-xs">
              <span className="font-medium">Real-Time Decision Weights</span>
              <span className="text-[#72b0ff] font-semibold">Match {(breakdown.semantic * 100).toFixed(0)}%</span>
            </div>
            <div className="w-full bg-white/10 h-2 rounded-full overflow-hidden flex gap-0.5">
              <div
                className="bg-[#72b0ff] h-full rounded-l-full"
                style={{ width: `${Math.min(100, (breakdown.semantic || 0) * 100)}%` }}
                title={`Brief Match: ${(breakdown.semantic * 100).toFixed(0)}%`}
              />
              <div
                className="bg-[#c297ff] h-full"
                style={{ width: `${Math.min(100, (breakdown.quality || 0) * 100)}%` }}
                title={`Technical Quality: ${(breakdown.quality * 100).toFixed(0)}%`}
              />
              {breakdown.taste_shift > 0 && (
                <div
                  className="bg-[#3fb950] h-full rounded-r-full"
                  style={{ width: `${Math.min(100, (breakdown.taste_shift || 0) * 100 * 3)}%` }}
                  title={`Taste Shift: +${(breakdown.taste_shift * 100).toFixed(1)}%`}
                />
              )}
            </div>
          </div>
        )}

        {/* Specialist Opinions (EL16 or Technical) */}
        <div className="flex flex-wrap gap-2">
          {opinions.slice(0, 3).map((op, i) => {
            const el16 = SPECIALIST_EL16[op.specialist_name] || { role: op.specialist_name.replace('Specialist', '') };
            return (
              <span
                key={i}
                title={el16.tip || op.summary}
                className={`text-xs px-2.5 py-1 rounded-lg border leading-tight ${
                  op.is_subjective
                    ? 'border-[#c297ff]/30 text-[#c297ff] bg-[#c297ff]/5'
                    : 'border-white/10 text-[#8b9bb4] bg-white/5'
                }`}
              >
                <strong className="text-white/95 font-semibold">
                  {explainMode ? el16.role : op.specialist_name.replace('Specialist', '')}:
                </strong>{' '}
                {op.summary?.split('(')[0]?.trim()}
              </span>
            );
          })}
        </div>

        {/* Expandable Explanation */}
        {showDetails && item.explanation && (
          <div className="mt-1 p-3.5 rounded-2xl bg-black/50 border border-white/5 text-sm text-[#8b9bb4] leading-relaxed animate-fade-in space-y-1">
            <p className="font-semibold text-white/95 flex items-center gap-1.5 text-xs uppercase tracking-wider text-[#72b0ff]">
              <Info className="w-4 h-4 text-[#72b0ff]" /> Grounded Evidence Receipt
            </p>
            <p className="text-xs text-[#8b9bb4] leading-relaxed">{item.explanation}</p>
          </div>
        )}

        {/* Action Buttons: Accept / Reject & Details Toggle */}
        <div className="mt-auto pt-3.5 border-t border-white/5 flex gap-2.5 items-center">
          <button
            type="button"
            onClick={() => handleAction('accept')}
            className={`flex-1 py-2.5 px-4 rounded-xl text-sm font-semibold flex items-center justify-center gap-2 transition-all duration-200 cursor-pointer active:scale-95 ${
              status === 'accept'
                ? 'bg-[#3fb950] text-black shadow-lg shadow-[#3fb950]/30 scale-[1.02] ring-1 ring-[#3fb950]'
                : 'bg-[#3fb950]/10 text-[#3fb950] border border-[#3fb950]/30 hover:bg-[#3fb950]/20 hover:scale-[1.02]'
            }`}
          >
            <Check className="w-4 h-4 stroke-[2.5]" />
            {status === 'accept' ? 'Accepted' : 'Accept'}
          </button>

          <button
            type="button"
            onClick={() => handleAction('reject')}
            className={`flex-1 py-2.5 px-4 rounded-xl text-sm font-semibold flex items-center justify-center gap-2 transition-all duration-200 cursor-pointer active:scale-95 ${
              status === 'reject'
                ? 'bg-[#f85149] text-white shadow-lg shadow-[#f85149]/30 scale-[1.02] ring-1 ring-[#f85149]'
                : 'bg-[#f85149]/10 text-[#f85149] border border-[#f85149]/30 hover:bg-[#f85149]/20 hover:scale-[1.02]'
            }`}
          >
            <X className="w-4 h-4 stroke-[2.5]" />
            {status === 'reject' ? 'Rejected' : 'Reject'}
          </button>

          <button
            type="button"
            onClick={() => setShowDetails(!showDetails)}
            className="p-2.5 rounded-xl text-[#8b9bb4] hover:text-white hover:bg-white/5 border border-transparent hover:border-white/10 transition-colors cursor-pointer"
            title="Inspect Specialist Breakdown"
          >
            <Eye className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
