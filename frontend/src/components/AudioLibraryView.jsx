import React, { useState, useEffect } from 'react';
import { Music, Play, Pause, Tag, Clock } from 'lucide-react';

export default function AudioLibraryView({ showToast }) {
  const [tracks, setTracks] = useState([]);
  const [currentPlaying, setCurrentPlaying] = useState(null);

  const fetchAudio = async () => {
    try {
      const res = await fetch('/api/audio');
      const data = await res.json();
      setTracks(data.tracks || []);
    } catch (err) {
      showToast('Failed to load audio library', 'error');
    }
  };

  useEffect(() => {
    fetchAudio();
  }, []);

  return (
    <div className="space-y-6">
      <div className="glass rounded-2xl p-5 border border-white/10 flex justify-between items-center">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <Music className="w-5 h-5 text-[#c297ff]" />
            Audio Library & Zero-Shot Soundtracks
          </h3>
          <p className="text-xs text-[#8b9bb4] mt-1">
            Soundscapes indexed and classified using local Hugging Face CLAP (Contrastive Language-Audio Pretraining).
          </p>
        </div>
        <button
          onClick={fetchAudio}
          className="px-4 py-2 rounded-xl bg-white/5 hover:bg-white/10 text-white border border-white/10 text-xs font-semibold cursor-pointer"
        >
          Refresh Library
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {tracks.map((track) => (
          <div
            key={track.id}
            className="glass-card rounded-2xl p-4 border border-white/10 hover:border-white/20 transition-all flex flex-col justify-between gap-3"
          >
            <div className="flex justify-between items-start">
              <div>
                <h4 className="text-sm font-bold text-white truncate max-w-[240px]">
                  {track.rel_path?.split('/').pop()}
                </h4>
                <div className="flex items-center gap-3 text-xs text-[#8b9bb4] mt-1">
                  <span className="flex items-center gap-1">
                    <Clock className="w-3 h-3" /> {track.duration_s?.toFixed(1)}s
                  </span>
                  <span>{track.sample_rate} Hz</span>
                  <span>RMS: {track.rms_energy?.toFixed(3)}</span>
                </div>
              </div>
              <span className="px-2.5 py-1 rounded-full text-xs font-medium bg-[#c297ff]/20 text-[#c297ff] border border-[#c297ff]/30 capitalize">
                {track.mood_tag || 'ambient'}
              </span>
            </div>

            <audio controls src={`/${track.rel_path}`} className="w-full h-8 mt-2" />
          </div>
        ))}
      </div>
    </div>
  );
}
