import React, { useState, useRef, useEffect } from 'react';
import { Play, Pause, Volume2, VolumeX, RotateCcw } from 'lucide-react';

export default function AudioPlayer({ src, title, mood, harmonyScore }) {
  const audioRef = useRef(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [muted, setMuted] = useState(false);

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    if (audioRef.current) {
      audioRef.current.load();
    }
  }, [src]);

  const togglePlay = () => {
    if (!audioRef.current) return;
    if (isPlaying) {
      audioRef.current.pause();
    } else {
      audioRef.current.play();
    }
    setIsPlaying(!isPlaying);
  };

  const onTimeUpdate = () => {
    if (audioRef.current) {
      setCurrentTime(audioRef.current.currentTime);
      setDuration(audioRef.current.duration || 0);
    }
  };

  const handleSeek = (e) => {
    const time = parseFloat(e.target.value);
    setCurrentTime(time);
    if (audioRef.current) {
      audioRef.current.currentTime = time;
    }
  };

  const formatTime = (secs) => {
    const m = Math.floor(secs / 60);
    const s = Math.floor(secs % 60);
    return `${m}:${s < 10 ? '0' : ''}${s}`;
  };

  return (
    <div className="glass rounded-2xl p-5 border border-white/10 glow-accent">
      <audio
        ref={audioRef}
        src={src}
        onTimeUpdate={onTimeUpdate}
        onEnded={() => setIsPlaying(false)}
        onLoadedMetadata={onTimeUpdate}
      />

      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        {/* Track Metadata and Visualizer Bars */}
        <div className="flex items-center gap-4">
          <button
            onClick={togglePlay}
            className="w-12 h-12 rounded-2xl bg-[#72b0ff] text-[#090b10] flex items-center justify-center hover:scale-105 active:scale-95 transition-all shadow-lg shadow-[#72b0ff]/30 cursor-pointer"
          >
            {isPlaying ? <Pause className="w-5 h-5 fill-current" /> : <Play className="w-5 h-5 fill-current ml-0.5" />}
          </button>

          <div>
            <div className="flex items-center gap-2">
              <h4 className="text-sm font-bold text-white tracking-wide truncate max-w-[260px]">
                {title || 'Synchronized Soundtrack'}
              </h4>
              {mood && (
                <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-[#c297ff]/20 text-[#c297ff] border border-[#c297ff]/30">
                  {mood}
                </span>
              )}
            </div>
            <p className="text-xs text-[#8b9bb4] mt-0.5">
              Hugging Face CLAP Audio Alignment {harmonyScore ? `· Harmony ${(harmonyScore * 100).toFixed(0)}%` : ''}
            </p>
          </div>
        </div>

        {/* Animated Equalizer Wave Bars */}
        <div className="flex items-center gap-1 h-6 px-3 py-1 rounded-xl bg-white/5 border border-white/10">
          {[0.6, 1.0, 0.4, 0.8, 0.5, 0.9, 0.3, 0.7].map((height, i) => (
            <div
              key={i}
              className={`w-1 rounded-full bg-[#72b0ff] transition-all duration-300 ${
                isPlaying ? 'animate-pulse' : 'opacity-30'
              }`}
              style={{
                height: isPlaying ? `${Math.max(20, height * 100)}%` : '20%',
                animationDelay: `${i * 120}ms`,
              }}
            />
          ))}
        </div>

        {/* Progress Bar and Scrub Controls */}
        <div className="flex items-center gap-3 flex-1 max-w-md">
          <span className="text-xs font-mono text-[#8b9bb4] min-w-[36px]">{formatTime(currentTime)}</span>
          <input
            type="range"
            min="0"
            max={duration || 100}
            value={currentTime}
            onChange={handleSeek}
            className="flex-1 h-1.5 bg-white/10 rounded-lg appearance-none cursor-pointer accent-[#72b0ff]"
          />
          <span className="text-xs font-mono text-[#8b9bb4] min-w-[36px]">{formatTime(duration)}</span>

          <button
            onClick={() => {
              setMuted(!muted);
              if (audioRef.current) audioRef.current.muted = !muted;
            }}
            className="text-[#8b9bb4] hover:text-white transition-colors"
          >
            {muted ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
          </button>
        </div>
      </div>
    </div>
  );
}
