import React from 'react';
import { CheckCircle2, AlertCircle, Info, X } from 'lucide-react';

export default function Toast({ message, type = 'info', onClose }) {
  if (!message) return null;

  const getStyle = () => {
    switch (type) {
      case 'success':
        return 'border-[#3fb950]/40 bg-[#15231b]/90 text-[#3fb950] glow-green';
      case 'error':
        return 'border-[#f85149]/40 bg-[#281717]/90 text-[#f85149] glow-red';
      default:
        return 'border-[#72b0ff]/40 bg-[#131c2a]/90 text-[#72b0ff] glow-accent';
    }
  };

  const getIcon = () => {
    switch (type) {
      case 'success':
        return <CheckCircle2 className="w-4 h-4 shrink-0 text-[#3fb950]" />;
      case 'error':
        return <AlertCircle className="w-4 h-4 shrink-0 text-[#f85149]" />;
      default:
        return <Info className="w-4 h-4 shrink-0 text-[#72b0ff]" />;
    }
  };

  return (
    <div className="fixed bottom-6 right-6 z-50 animate-scale-in">
      <div className={`flex items-center gap-3 px-4 py-3 rounded-2xl border backdrop-blur-xl shadow-2xl ${getStyle()}`}>
        {getIcon()}
        <span className="text-xs font-semibold text-white tracking-wide">{message}</span>
        {onClose && (
          <button onClick={onClose} className="text-white/40 hover:text-white ml-2 transition-colors">
            <X className="w-3.5 h-3.5" />
          </button>
        )}
      </div>
    </div>
  );
}
