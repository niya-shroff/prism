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
} from 'lucide-react';
import DropZone from './components/DropZone';
import PhotoCard from './components/PhotoCard';
import MoodboardView from './components/MoodboardView';
import AudioLibraryView from './components/AudioLibraryView';
import TasteProfileView from './components/TasteProfileView';
import BenchmarksView from './components/BenchmarksView';
import HarnessRunsView from './components/HarnessRunsView';
import Toast from './components/Toast';

export default function App() {
  const [activeTab, setActiveTab] = useState('curate');
  const [toast, setToast] = useState({ message: '', type: 'info' });
  const [explainMode, setExplainMode] = useState(true);

  // Curation State
  const [brief, setBrief] = useState(
    'Find 10 photographs that feel cinematic, atmospheric and melancholic. Prioritize interesting lighting and strong composition.'
  );
  const [topK, setTopK] = useState(10);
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
          top_k: parseInt(topK, 10) || 10,
          diversity_lambda: parseFloat(diversityLambda),
          use_preferences: usePreferences,
        }),
      });
      const data = await res.json();
      if (res.ok) {
        setCuratedItems(data.results || []);
        showToast(`Curated ${data.count} photographs satisfying creative brief`, 'success');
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
      <header className="sticky top-0 z-40 border-b border-white/10 glass px-6 py-4 flex flex-wrap justify-between items-center gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-[#72b0ff] to-[#c297ff] flex items-center justify-center text-black font-extrabold text-lg shadow-lg shadow-[#72b0ff]/20">
            P
          </div>
          <div>
            <h1 className="text-lg font-extrabold tracking-tight text-white flex items-center gap-2">
              PRISM <span className="text-xs font-mono font-medium text-[#72b0ff] px-2 py-0.5 rounded-full bg-[#72b0ff]/10 border border-[#72b0ff]/20">Studio 0.4</span>
            </h1>
            <p className="text-[11px] text-[#8b9bb4]">Local Multi-Agent Creative Intelligence & Decision Heads</p>
          </div>
        </div>

        {/* Navigation Tabs & EL16 Toggle */}
        <div className="flex items-center gap-3">
          <button
            onClick={() => setExplainMode(!explainMode)}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-all border cursor-pointer ${
              explainMode
                ? 'bg-[#72b0ff]/20 text-[#72b0ff] border-[#72b0ff]/40 shadow-sm'
                : 'bg-white/5 text-[#8b9bb4] border-white/10 hover:text-white'
            }`}
            title="Toggle plain-English Crew descriptions"
          >
            <Sparkles className="w-3.5 h-3.5" />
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
                className={`flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-xs font-semibold transition-all duration-200 cursor-pointer ${
                  active
                    ? 'bg-[#72b0ff] text-[#090b10] shadow-md shadow-[#72b0ff]/20 font-bold'
                    : 'text-[#8b9bb4] hover:text-white hover:bg-white/5'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
                {tab.count !== undefined && tab.count > 0 && (
                  <span
                    className={`text-[10px] px-1.5 py-0.2 rounded-full font-mono ${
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
              <div className="glass rounded-2xl p-4 border border-[#72b0ff]/20 bg-gradient-to-r from-[#72b0ff]/5 via-transparent to-[#c297ff]/5 space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-bold text-white flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-[#72b0ff]" /> The Creative Crew (Explain Like I'm 16)
                  </span>
                  <span className="text-[#8b9bb4] text-[11px] font-mono">5 Autonomous Specialists + Director</span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5 text-[11px] pt-1">
                  <div className="p-2.5 rounded-xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#72b0ff] block">Lighting Geek</strong>
                    <span className="text-[#8b9bb4] leading-tight block">Analyzes shadows, exposure, highlights & warmth</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#72b0ff] block">Framing Director</strong>
                    <span className="text-[#8b9bb4] leading-tight block">Checks rule of thirds, orientation & edge sharpness</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#c297ff] block">Vibe Checker</strong>
                    <span className="text-[#8b9bb4] leading-tight block">Decodes aesthetic atmosphere & emotional mood</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#c297ff] block">Sound Producer</strong>
                    <span className="text-[#8b9bb4] leading-tight block">Pairs visual vibes with aligned CLAP soundtrack</span>
                  </div>
                  <div className="p-2.5 rounded-xl bg-black/40 border border-white/5 space-y-1">
                    <strong className="text-[#3fb950] block">Your Taste Vector</strong>
                    <span className="text-[#8b9bb4] leading-tight block">Shifts recommendations to match your style history</span>
                  </div>
                </div>
              </div>
            )}

            {/* Brief Query Bar */}
            <div className="glass rounded-2xl p-5 border border-white/10 space-y-4">
              <div className="flex flex-col md:flex-row gap-3">
                <div className="flex-1 relative">
                  <Search className="w-4 h-4 absolute left-3.5 top-3.5 text-[#8b9bb4]" />
                  <input
                    type="text"
                    value={brief}
                    onChange={(e) => setBrief(e.target.value)}
                    placeholder="Describe your creative brief in natural language..."
                    className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-[#090b10] border border-white/10 text-white placeholder-white/40 text-sm focus:outline-none focus:border-[#72b0ff] transition-colors"
                  />
                </div>
                <button
                  onClick={handleCurate}
                  disabled={curating}
                  className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-[#72b0ff] to-[#91bfff] text-[#090b10] font-bold text-sm flex items-center justify-center gap-2 shadow-lg shadow-[#72b0ff]/20 hover:opacity-95 active:scale-95 transition-all cursor-pointer"
                >
                  <Wand2 className="w-4 h-4" />
                  {curating ? 'Multi-Agent Curation...' : 'Curate Collection'}
                </button>
              </div>

              {/* Advanced Curation Knobs */}
              <div className="flex flex-wrap items-center gap-6 pt-3 border-t border-white/5 text-xs text-[#8b9bb4]">
                <div className="flex items-center gap-2">
                  <span>Count:</span>
                  <input
                    type="number"
                    min="1"
                    max="30"
                    value={topK}
                    onChange={(e) => setTopK(e.target.value)}
                    className="w-16 px-2.5 py-1 rounded-lg bg-[#090b10] border border-white/10 text-white font-mono focus:outline-none focus:border-[#72b0ff]"
                  />
                </div>

                <div className="flex items-center gap-2">
                  <span>MMR Diversity ({diversityLambda}):</span>
                  <input
                    type="range"
                    min="0.4"
                    max="1.0"
                    step="0.05"
                    value={diversityLambda}
                    onChange={(e) => setDiversityLambda(e.target.value)}
                    className="w-28 accent-[#72b0ff] cursor-pointer"
                  />
                </div>

                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={usePreferences}
                    onChange={(e) => setUsePreferences(e.target.checked)}
                    className="accent-[#72b0ff] rounded cursor-pointer"
                  />
                  <span className="text-white/90">Apply Active Taste Vector</span>
                </label>
              </div>
            </div>

            {/* Curated Photographs Grid */}
            {curatedItems.length > 0 && (
              <div className="space-y-4">
                <div className="flex justify-between items-center text-xs text-[#8b9bb4]">
                  <span>Curated {curatedItems.length} candidate photographs satisfying brief</span>
                  <span>Click Accept or Reject on any photo to calibrate your taste model</span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
                  {curatedItems.map((item, idx) => (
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
              </div>
            )}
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
    </div>
  );
}
