import React, { useState, useRef } from 'react';
import { Upload, Image as ImageIcon, Music, CheckCircle2, AlertCircle } from 'lucide-react';

export default function DropZone({ onUploadComplete, showToast }) {
  const [isDragOver, setIsDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState({ current: 0, total: 0, filename: '' });
  const fileInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    const files = e.dataTransfer.files;
    if (files.length) uploadFiles(files);
  };

  const handleFileChange = (e) => {
    const files = e.target.files;
    if (files.length) uploadFiles(files);
  };

  const uploadFiles = async (files) => {
    setUploading(true);
    let successCount = 0;

    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      setProgress({ current: i + 1, total: files.length, filename: file.name });
      try {
        const res = await fetch(`/api/upload?filename=${encodeURIComponent(file.name)}`, {
          method: 'POST',
          body: file,
        });
        const data = await res.json();
        if (res.ok) {
          successCount++;
        } else {
          showToast(`Error uploading ${file.name}: ${data.detail}`, 'error');
        }
      } catch (err) {
        showToast(`Failed uploading ${file.name}: ${err.message}`, 'error');
      }
    }

    setUploading(false);
    showToast(`Successfully indexed ${successCount} asset(s)`, 'success');
    if (onUploadComplete) onUploadComplete();
  };

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      onClick={() => fileInputRef.current && fileInputRef.current.click()}
      className={`relative overflow-hidden rounded-3xl border-2 transition-all duration-300 cursor-pointer p-8 mb-8 text-center glass ${
        isDragOver
          ? 'border-[#72b0ff] bg-[#72b0ff]/10 scale-[1.01] glow-accent'
          : 'border-white/10 hover:border-white/20 hover:bg-[#11151e]/80'
      }`}
    >
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileChange}
        multiple
        accept="image/*,audio/*"
        className="hidden"
      />

      <div className="flex flex-col items-center justify-center gap-3.5">
        <div className="flex items-center justify-center w-14 h-14 rounded-2xl bg-[#72b0ff]/10 text-[#72b0ff] border border-[#72b0ff]/20">
          <Upload className={`w-7 h-7 transition-transform duration-300 ${isDragOver ? '-translate-y-1' : ''}`} />
        </div>

        {uploading ? (
          <div className="space-y-3 w-full max-w-lg mx-auto">
            <p className="text-base font-semibold text-white">
              Processing [{progress.current}/{progress.total}]: {progress.filename}
            </p>
            <div className="w-full bg-white/10 h-2 rounded-full overflow-hidden">
              <div
                className="bg-[#72b0ff] h-full transition-all duration-300 rounded-full"
                style={{ width: `${(progress.current / progress.total) * 100}%` }}
              />
            </div>
            <p className="text-sm text-[#8b9bb4]">Extracting feature embeddings and executing specialist agents...</p>
          </div>
        ) : (
          <>
            <div>
              <h3 className="text-lg font-bold text-white tracking-tight">
                Drag and drop photographs or audio tracks here
              </h3>
              <p className="text-sm text-[#8b9bb4] mt-1.5">
                Supports JPG, PNG, WebP, HEIC images and WAV, MP3, OGG, FLAC soundtracks
              </p>
            </div>
            <div className="flex items-center gap-6 text-sm text-[#8b9bb4] pt-1">
              <span className="flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-[#72b0ff]" /> Auto-analyzed by 5 specialist agents
              </span>
              <span className="flex items-center gap-2">
                <Music className="w-4 h-4 text-[#c297ff]" /> Zero-shot CLAP audio mood tags
              </span>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
