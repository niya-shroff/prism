import React, { useState, useEffect } from 'react';
import {
  Compass,
  Sparkles,
  Image as ImageIcon,
  Music,
  Sliders,
  BarChart3,
  ShieldCheck,
  Search,
  Filter,
  Check,
  X,
  Layers,
  Wand2,
  BookOpen,
} from 'lucide-react';
import DropZone from './components/DropZone';
import PhotoCard from './components/PhotoCard';
import MoodboardView from './components/MoodboardView';
import AudioLibraryView from './components/AudioLibraryView';
import TasteProfileView from './components/TasteProfileView';
import BenchmarksView from './components/BenchmarksView';
import HarnessRunsView from './components/HarnessRunsView';
import MathModal from './components/MathModal';
import Toast from './components/Toast';

export default function App() {
  const [activeTab, setActiveTab] = useState('curate');
  const [toast, setToast] = useState({ message: '', type: 'info' });
  const [explainMode, setExplainMode] = useState(true);
  const [showMathModal, setShowMathModal] = useState(false);

  // Curation State
  const [brief, setBrief] = useState(
    'Find photographs that feel cinematic, atmospheric and melancholic. Prioritize interesting lighting and strong composition.'
  );
  const [diversityLambda, setDiversityLambda] = useState(0.78);
  const [usePreferences, setUsePreferences] = useState(true);
  const [curatedItems, setCuratedItems] = useState([]);
  const [curating, setCurating] = useState(false);

  // Gallery State
  const [galleryItems, setGalleryItems] = useState([]);
  const [filterCategory, setFilterCategory] = useState('');
  const [filterOrientation, setFilterOrientation] = useState('');
  const [galleryLoading, setGalleryLoading] = useState(false);

  // Feedback State Map: asset_id -> 'accept' | 'reject'
  const [feedbackMap, setFeedbackMap] = useState({});
  const [stats, setStats] = useState({ assets: 0, audio: 0, feedback: 0 });

  const showToast = (message, type = 'info') => {
    setToast({ message, type });
    setTimeout(() => setToast({ message: '', type: 'info' }), 4000);
  };

  const fetchHealth = async () => {
    try {
      const res = await fetch('/api/health');
      const data = await res.json();
      setStats({
        assets: data.assets || 0,
        audio: data.audio_tracks || 0,
        feedback: data.feedback || 0,
      });
    } catch (e) {}
  };

  const loadGallery = async () => {
    setGalleryLoading(true);
    try {
      const qs = new URLSearchParams();
      if (filterCategory) qs.set('category', filterCategory);
      if (filterOrientation) qs.set('orientation', filterOrientation);
      const res = await fetch('/api/assets?' + qs.toString());
      const data = await res.json();
      setGalleryItems(data.items || []);
    } catch (err) {
      showToast('Failed to load photo collection', 'error');
    }
    setGalleryLoading(false);
  };

  useEffect(() => {
    fetchHealth();
    loadGallery();
  }, []);

  const handleCurate = async () => {
    if (!brief.trim()) {
      showToast('Please enter a creative brief description', 'error');
      return;
    }
    setCurating(true);
    try {
      const res = await fetch('/api/curate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          brief,
          diversity_lambda: parseFloat(diversityLambda),
          use_preferences: usePreferences,
        }),
      });
      const data = await res.json();
      if (res.ok) {
        setCuratedItems(data.results || []);
        showToast(`Analyzed and ranked ${data.count} candidate photographs`, 'success');
      } else {
        showToast(data.detail || 'Curation failed', 'error');
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
    setCurating(false);
  };

  const handleFeedback = async (assetId, action) => {
    try {
      // Optimistic visual update
      setFeedbackMap((prev) => ({
        ...prev,
        [assetId]: action,
      }));

      const res = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          asset_id: assetId,
          brief,
          action,
        }),
      });

      if (res.ok) {
        showToast(`Recorded ${action.toUpperCase()} feedback for ${assetId.split('/').pop()}`, 'success');
        setStats((prev) => ({ ...prev, feedback: prev.feedback + 1 }));
      } else {
        showToast('Failed to save feedback on server', 'error');
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  return (
    <div className="min-h-screen flex flex-col font-sans bg-[#090b10] text-[#f0f4f8]">
      {/* Top Header */}
      <header className="sticky top-0 z-40 border-b border-white/10 glass px-6 py-4.5 flex flex-wrap justify-between items-center gap-4">
        <div className="flex items-center gap-3.5">
          <div className="w-11 h-11 rounded-2xl bg-gradient-to-tr from-[#72b0ff] to-[#c297ff] flex items-center justify-center text-black font-extrabold text-xl shadow-lg shadow-[#72b0ff]/20">
            P
          </div>
          <div>
            <h1 className="text-xl font-extrabold tracking-tight text-white flex items-center gap-2.5">
              PRISM <span className="text-xs font-mono font-medium text-[#72b0ff] px-2.5 py-0.5 rounded-full bg-[#72b0ff]/10 border border-[#72b0ff]/20">Studio 0.4</span>
            </h1>
            <p className="text-xs text-[#8b9bb4] mt-0.5">Local Multi-Agent Creative Intelligence &amp; Decision Heads</p>
          </div>
        </div>

        {/* Navigation Tabs & EL16 Toggle */}
        <div className="flex items-center gap-3">
          <button
            onClick={() => setShowMathModal(true)}
            className="px-4 py-2 rounded-xl text-sm font-semibold flex items-center gap-2 transition-all border bg-white/5 text-[#8b9bb4] border-white/10 hover:text-white cursor-pointer hover:bg-white/10"
            title="Inspect mathematical formulations behind PRISM"
          >
            <BookOpen className="w-4 h-4 text-[#72b0ff]" />
            <span>Math &amp; Principles</span>
          </button>

          <button
            onClick={() => setExplainMode(!explainMode)}
            className={`px-4 py-2 rounded-xl text-sm font-semibold flex items-center gap-2 transition-all border cursor-pointer ${
              explainMode
                ? 'bg-[#72b0ff]/20 text-[#72b0ff] border-[#72b0ff]/40 shadow-sm'
                : 'bg-white/5 text-[#8b9bb4] border-white/10 hover:text-white'
            }`}
            title="Toggle plain-English Crew descriptions"
          >
            <Sparkles className="w-4 h-4" />
            <span>Crew Mode: {explainMode ? 'EL16' : 'Pro'}</span>
          </button>

          <nav className="flex items-center gap-1.5 p-1 rounded-2xl bg-black/40 border border-white/5">
          {[
            { id: 'curate', label: 'Curate Brief', icon: Compass },
            { id: 'moodboard', label: 'Moodboard', icon: Sparkles },
            { id: 'collection', label: 'Photos', icon: ImageIcon, count: stats.assets },
            { id: 'audio', label: 'Audio', icon: Music, count: stats.audio },
            { id: 'preferences', label: 'Taste Profile', icon: Sliders, count: stats.feedback },
            { id: 'benchmarks', label: 'Benchmarks', icon: BarChart3 },
            { id: 'runs', label: 'Harness', icon: ShieldCheck },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => {
                  setActiveTab(tab.id);
                  if (tab.id === 'collection') loadGallery();
                }}
                className={`flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold transition-all duration-200 cursor-pointer ${
                  active
                    ? 'bg-[#72b0ff] text-[#090b10] shadow-md shadow-[#72b0ff]/20 font-bold'
                    : 'text-[#8b9bb4] hover:text-white hover:bg-white/5'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{tab.label}</span>
                {tab.count !== undefined && tab.count > 0 && (
                  <span
                    className={`text-xs px-2 py-0.5 rounded-full font-mono ${
                      active ? 'bg-black/20 text-[#090b10]' : 'bg-white/10 text-white/70'
                    }`}
                  >
                    {tab.count}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>
    </header>

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 md:p-8 space-y-6">
        {/* Global Drag & Drop Ingestion Zone */}
        <DropZone
          onUploadComplete={() => {
            fetchHealth();
            loadGallery();
          }}
          showToast={showToast}
        />

        {/* Tab 1: Curate Brief */}
        {activeTab === 'curate' && (
          <div className="space-y-6 animate-fade-in">
            {/* Explain Like I'm 16 Crew Guide Banner */}
            {explainMode && (
              <div className="glass rounded-3xl p-5 border border-[#72b0ff]/20 bg-gradient-to-r from-[#72b0ff]/5 via-transparent to-[#c297ff]/5 space-y-3">
                <div className="flex justify-between items-center text-sm">
                  <span className="font-bold text-white flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-[#72b0ff]" /> The Creative Crew (Explain Like I'm 16)
                  </span>
                  <span className="text-[#8b9bb4] text-xs font-mono">5 Autonomous Specialists + Director</span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 text-xs pt-1">
                  <div className="p-3 rounded-2xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#72b0ff] block text-xs font-bold">Lighting Geek</strong>
                    <span className="text-[#8b9bb4] leading-relaxed block text-xs">Analyzes shadows, exposure, highlights &amp; warmth</span>
                  </div>
                  <div className="p-3 rounded-2xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#72b0ff] block text-xs font-bold">Framing Director</strong>
                    <span className="text-[#8b9bb4] leading-relaxed block text-xs">Checks rule of thirds, orientation &amp; edge sharpness</span>
                  </div>
                  <div className="p-3 rounded-2xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#c297ff] block text-xs font-bold">Vibe Checker</strong>
                    <span className="text-[#8b9bb4] leading-relaxed block text-xs">Decodes aesthetic atmosphere &amp; emotional mood</span>
                  </div>
                  <div className="p-3 rounded-2xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#c297ff] block text-xs font-bold">Sound Producer</strong>
                    <span className="text-[#8b9bb4] leading-relaxed block text-xs">Pairs visual vibes with aligned CLAP soundtrack</span>
                  </div>
                  <div className="p-3 rounded-2xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#3fb950] block text-xs font-bold">Your Taste Vector</strong>
                    <span className="text-[#8b9bb4] leading-relaxed block text-xs">Shifts recommendations to match your style history</span>
                  </div>
                </div>
              </div>
            )}

            {/* Brief Query Bar */}
            <div className="glass rounded-3xl p-6 border border-white/10 space-y-4">
              <div className="flex flex-col md:flex-row gap-3.5">
                <div className="flex-1 relative">
                  <Search className="w-5 h-5 absolute left-4 top-4 text-[#8b9bb4]" />
                  <input
                    type="text"
                    value={brief}
                    onChange={(e) => setBrief(e.target.value)}
                    placeholder="Describe your creative brief in natural language..."
                    className="w-full pl-12 pr-4 py-3.5 rounded-2xl bg-[#090b10] border border-white/10 text-white placeholder-white/40 text-base focus:outline-none focus:border-[#72b0ff] transition-colors"
                  />
                </div>
                <button
                  onClick={handleCurate}
                  disabled={curating}
                  className="px-7 py-3.5 rounded-2xl bg-gradient-to-r from-[#72b0ff] to-[#91bfff] text-[#090b10] font-bold text-base flex items-center justify-center gap-2 shadow-lg shadow-[#72b0ff]/20 hover:opacity-95 active:scale-95 transition-all cursor-pointer"
                >
                  <Wand2 className="w-5 h-5" />
                  {curating ? 'Multi-Agent Curation...' : 'Curate Collection'}
                </button>
              </div>

              {/* Advanced Curation Knobs (Count removed - auto threshold at 0.80) */}
              <div className="flex flex-wrap items-center gap-8 pt-4 border-t border-white/5 text-sm text-[#8b9bb4]">
                <div className="flex items-center gap-2.5">
                  <span className="font-medium text-white/90">MMR Diversity ({diversityLambda}):</span>
                  <input
                    type="range"
                    min="0.4"
                    max="1.0"
                    step="0.05"
                    value={diversityLambda}
                    onChange={(e) => setDiversityLambda(e.target.value)}
                    className="w-32 accent-[#72b0ff] cursor-pointer"
                  />
                </div>

                <label className="flex items-center gap-2.5 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={usePreferences}
                    onChange={(e) => setUsePreferences(e.target.checked)}
                    className="w-4 h-4 accent-[#72b0ff] rounded cursor-pointer"
                  />
                  <span className="text-white/95 font-medium">Apply Active Taste Vector</span>
                </label>

                <span className="text-xs text-[#8b9bb4] ml-auto">
                  Automatic Filtering: High Confidence (&gt;= 0.80) &amp; Potential Candidates
                </span>
              </div>
            </div>

            {/* Curated Photographs Partitioned by Confidence */}
            {curatedItems.length > 0 && (() => {
              const highConfidence = curatedItems.filter((item) => (item.final_score || 0) >= 0.80);
              const potentialMatches = curatedItems.filter((item) => (item.final_score || 0) < 0.80);

              return (
                <div className="space-y-8 animate-fade-in">
                  {/* Tier 1: Verified Matches (>= 0.80) */}
                  <div className="space-y-4">
                    <div className="flex flex-wrap justify-between items-center gap-2 p-3.5 rounded-2xl bg-[#3fb950]/10 border border-[#3fb950]/30 text-xs">
                      <div className="flex items-center gap-2.5">
                        <span className="w-2.5 h-2.5 rounded-full bg-[#3fb950] animate-pulse" />
                        <span className="font-bold text-white text-sm">Verified Matches (Confidence &gt;= 0.80)</span>
                        <span className="font-mono px-2 py-0.5 rounded-full bg-[#3fb950]/20 text-[#3fb950] font-bold text-xs">
                          {highConfidence.length} {highConfidence.length === 1 ? 'photo' : 'photos'}
                        </span>
                      </div>
                      <span className="text-[#8b9bb4] text-[11px]">Met the strict creative and technical aesthetic threshold</span>
                    </div>

                    {highConfidence.length > 0 ? (
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
                        {highConfidence.map((item, idx) => (
                          <PhotoCard
                            key={item.asset?.id || idx}
                            item={item}
                            index={idx}
                            onFeedback={handleFeedback}
                            currentStatus={feedbackMap[item.asset?.id]}
                            explainMode={explainMode}
                          />
                        ))}
                      </div>
                    ) : (
                      <div className="glass rounded-2xl p-6 text-center border border-white/5 space-y-1.5">
                        <p className="text-sm font-semibold text-white">No photographs reached the strict &gt;= 0.80 bar for this specific brief</p>
                        <p className="text-xs text-[#8b9bb4]">Review the closest potential candidate matches discovered below or try expanding your brief description.</p>
                      </div>
                    )}
                  </div>

                  {/* Tier 2: Potential Matches (< 0.80) */}
                  {potentialMatches.length > 0 && (
                    <div className="space-y-4 pt-6 border-t border-white/10">
                      <div className="flex flex-wrap justify-between items-center gap-2 p-3.5 rounded-2xl bg-white/5 border border-white/10 text-xs">
                        <div className="flex items-center gap-2.5">
                          <span className="w-2.5 h-2.5 rounded-full bg-[#d29922]" />
                          <span className="font-bold text-white text-sm">Potential Matches (Lower Confidence &lt; 0.80)</span>
                          <span className="font-mono px-2 py-0.5 rounded-full bg-[#d29922]/20 text-[#d29922] font-bold text-xs">
                            {potentialMatches.length} {potentialMatches.length === 1 ? 'photo' : 'photos'}
                          </span>
                        </div>
                        <span className="text-[#8b9bb4] text-[11px]">Partial conceptual alignment or secondary aesthetic overlap</span>
                      </div>

                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
                        {potentialMatches.map((item, idx) => (
                          <PhotoCard
                            key={item.asset?.id || `pot_${idx}`}
                            item={item}
                            index={highConfidence.length + idx}
                            onFeedback={handleFeedback}
                            currentStatus={feedbackMap[item.asset?.id]}
                            explainMode={explainMode}
                          />
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              );
            })()}
          </div>
        )}

        {/* Tab 2: Multimodal Moodboard */}
        {activeTab === 'moodboard' && <MoodboardView showToast={showToast} />}

        {/* Tab 3: Photos Collection */}
        {activeTab === 'collection' && (
          <div className="space-y-6 animate-fade-in">
            {/* Filter Bar */}
            <div className="glass rounded-2xl p-4 flex flex-wrap gap-3 items-center border border-white/10">
              <div className="flex items-center gap-2">
                <Filter className="w-4 h-4 text-[#8b9bb4]" />
                <span className="text-xs text-[#8b9bb4]">Filter:</span>
              </div>

              <select
                value={filterCategory}
                onChange={(e) => {
                  setFilterCategory(e.target.value);
                  setTimeout(loadGallery, 50);
                }}
                className="px-3 py-2 rounded-xl bg-[#090b10] border border-white/10 text-white text-xs focus:outline-none focus:border-[#72b0ff]"
              >
                <option value="">All Categories</option>
                <option value="abstract">Abstract</option>
                <option value="animals">Animals</option>
                <option value="cities">Cities & Architecture</option>
                <option value="nature">Nature & Landscapes</option>
                <option value="people">People & Portraits</option>
              </select>

              <select
                value={filterOrientation}
                onChange={(e) => {
                  setFilterOrientation(e.target.value);
                  setTimeout(loadGallery, 50);
                }}
                className="px-3 py-2 rounded-xl bg-[#090b10] border border-white/10 text-white text-xs focus:outline-none focus:border-[#72b0ff]"
              >
                <option value="">All Orientations</option>
                <option value="landscape">Landscape</option>
                <option value="portrait">Portrait</option>
              </select>

              <button
                onClick={loadGallery}
                className="px-3.5 py-2 rounded-xl bg-white/5 hover:bg-white/10 text-white border border-white/10 text-xs font-semibold ml-auto cursor-pointer"
              >
                Refresh Gallery ({galleryItems.length})
              </button>
            </div>

            {/* Gallery Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
              {galleryItems.map((entry, idx) => (
                <PhotoCard
                  key={entry.asset?.id || idx}
                  item={{ asset: entry.asset, opinions: entry.opinions }}
                  index={idx}
                  onFeedback={handleFeedback}
                  currentStatus={feedbackMap[entry.asset?.id]}
                  explainMode={explainMode}
                />
              ))}
            </div>
          </div>
        )}

        {/* Tab 4: Audio Library */}
        {activeTab === 'audio' && <AudioLibraryView showToast={showToast} />}

        {/* Tab 5: Personal Taste Profile */}
        {activeTab === 'preferences' && <TasteProfileView showToast={showToast} />}

        {/* Tab 6: Benchmarks */}
        {activeTab === 'benchmarks' && <BenchmarksView showToast={showToast} />}

        {/* Tab 7: Harness Runs */}
        {activeTab === 'runs' && <HarnessRunsView showToast={showToast} />}
      </main>

      {/* Floating Glass Toast Notification */}
      <Toast message={toast.message} type={toast.type} onClose={() => setToast({ message: '', type: 'info' })} />

      {/* Mathematical Principles & Science Modal */}
      <MathModal isOpen={showMathModal} onClose={() => setShowMathModal(false)} />
    </div>
  );
}
