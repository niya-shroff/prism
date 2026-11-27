import React, { useState } from 'react';
import { Sparkles, Wand2, Music2, Layers } from 'lucide-react';
import AudioPlayer from './AudioPlayer';

export default function MoodboardView({ showToast }) {
  const [brief, setBrief] = useState('Tranquil forest waterfalls and atmospheric moody nature');
  const [topK, setTopK] = useState(6);
  const [loading, setLoading] = useState(false);
  const [moodboard, setMoodboard] = useState(null);

  const generateMoodboard = async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/moodboard', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ brief, top_k: parseInt(topK, 10) || 6 }),
      });
      const data = await res.json();
      if (res.ok) {
        setMoodboard(data);
        showToast(`Audiovisual moodboard curated! Harmony score: ${data.harmony_score.toFixed(2)}`, 'success');
      } else {
        showToast(data.detail || 'Failed to curate moodboard', 'error');
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
    setLoading(false);
  };

  return (
    <div className="space-y-6">
      {/* Search & Control Bar */}
      <div className="glass rounded-2xl p-4 flex flex-wrap gap-3 items-center border border-white/10">
        <div className="flex-1 min-w-[280px]">
          <input
            type="text"
            value={brief}
            onChange={(e) => setBrief(e.target.value)}
            placeholder="Describe visual atmosphere & soundscape..."
            className="w-full px-4 py-2.5 rounded-xl bg-[#090b10] border border-white/10 text-white placeholder-white/40 text-sm focus:outline-none focus:border-[#72b0ff] transition-colors"
          />
        </div>

        <div className="flex items-center gap-2">
          <label className="text-xs text-[#8b9bb4]">Photos:</label>
          <select
            value={topK}
            onChange={(e) => setTopK(e.target.value)}
            className="px-3 py-2.5 rounded-xl bg-[#090b10] border border-white/10 text-white text-sm focus:outline-none focus:border-[#72b0ff]"
          >
            <option value="4">4 photos</option>
            <option value="6">6 photos</option>
            <option value="8">8 photos</option>
            <option value="10">10 photos</option>
          </select>
        </div>

        <button
          onClick={generateMoodboard}
          disabled={loading}
          className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-[#72b0ff] to-[#91bfff] text-[#090b10] font-semibold text-sm flex items-center gap-2 shadow-lg shadow-[#72b0ff]/20 hover:opacity-95 active:scale-95 transition-all cursor-pointer"
        >
          <Wand2 className="w-4 h-4" />
          {loading ? 'Curating Atmosphere...' : 'Generate Moodboard'}
        </button>
      </div>

      {/* Moodboard Results Presentation */}
      {moodboard && (
        <div className="space-y-6 animate-fade-in">
          {/* Audio Player and Cross-Modal Harmony Banner */}
          <AudioPlayer
            src={`/${moodboard.selected_audio?.rel_path}`}
            title={moodboard.selected_audio?.rel_path?.split('/').pop()}
            mood={moodboard.selected_audio?.mood_tag}
            harmonyScore={moodboard.harmony_score}
          />

          {/* Aesthetic Narrative Banner */}
          <div className="glass rounded-2xl p-5 border border-white/10 flex flex-col md:flex-row gap-6 justify-between items-start md:items-center">
            <div className="space-y-1 max-w-2xl">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-[#72b0ff]" />
                Director's Audiovisual Narrative
              </h3>
              <p className="text-xs text-[#8b9bb4] leading-relaxed">{moodboard.narrative}</p>
            </div>

            {/* Visual Mood Distribution Breakdown */}
            <div className="flex flex-col gap-1.5 min-w-[200px]">
              <span className="text-[11px] font-semibold text-white/70 uppercase tracking-wider">
                Visual Emotion Distribution
              </span>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(moodboard.visual_mood_distribution || {}).map(([m, p]) => (
                  <span
                    key={m}
                    className="text-[11px] font-mono px-2 py-0.5 rounded-lg bg-white/5 border border-white/10 text-white/80"
                  >
                    {m.replace('_', ' ')}: {(p * 100).toFixed(0)}%
                  </span>
                ))}
              </div>
            </div>
          </div>

          {/* Curated Photos Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {moodboard.curated_photos?.map((item, idx) => (
              <div
                key={idx}
                className="glass-card rounded-2xl overflow-hidden border border-white/10 group hover:border-[#72b0ff]/40 transition-all duration-300 transform hover:-translate-y-1"
              >
                <div className="relative aspect-[4/3] bg-black/40 overflow-hidden">
                  <img
                    src={`/photos/${encodeURI(item.rel_path)}`}
                    alt={item.id}
                    className="w-full h-full object-cover transition-transform duration-500 group-hover:scale-105"
                  />
                  <div className="absolute top-3 left-3 px-2.5 py-1 rounded-full text-xs font-mono font-bold bg-black/60 backdrop-blur-md text-[#72b0ff] border border-[#72b0ff]/30">
                    Scene #{idx + 1}
                  </div>
                  <div className="absolute top-3 right-3 px-2 py-0.5 rounded-full text-xs font-mono font-semibold bg-black/60 backdrop-blur-md text-white border border-white/20">
                    {item.score?.toFixed(3)}
                  </div>
                </div>
                <div className="p-3.5 space-y-2">
                  <div className="text-xs font-mono text-white/90 truncate">{item.rel_path?.split('/').pop()}</div>
                  <p className="text-[11px] text-[#8b9bb4] line-clamp-2 leading-relaxed">{item.explanation}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
