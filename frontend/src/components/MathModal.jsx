import React from 'react';
import { X, BookOpen, Layers, Sparkles, Scale, Sliders, ShieldCheck } from 'lucide-react';

export default function MathModal({ isOpen, onClose }) {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md animate-fade-in">
      <div className="glass rounded-3xl max-w-4xl w-full max-h-[90vh] overflow-hidden flex flex-col border border-white/10 shadow-2xl">
        {/* Modal Header */}
        <div className="p-6 border-b border-white/10 flex justify-between items-center bg-[#11151e]/80">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-[#72b0ff]/20 text-[#72b0ff] border border-[#72b0ff]/30 flex items-center justify-center">
              <BookOpen className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-lg font-bold text-white">The Mathematical Principles Behind PRISM</h3>
              <p className="text-sm text-[#8b9bb4]">Transparent formulation of perception, decision calibration, and preference learning</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-2 rounded-xl text-[#8b9bb4] hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-6 overflow-y-auto space-y-6 text-sm text-[#8b9bb4] leading-relaxed">
          {/* Section 1: Semantic Cosine Alignment */}
          <div className="p-5 rounded-2xl bg-black/40 border border-white/5 space-y-2.5">
            <div className="flex items-center gap-2 text-white font-bold text-base">
              <span className="w-2.5 h-2.5 rounded-full bg-[#72b0ff]" />
              1. Semantic Cosine Alignment (OpenCLIP ViT-B-32)
            </div>
            <div className="font-mono bg-[#090b10] p-3.5 rounded-xl border border-white/10 text-[#72b0ff] text-sm">
              sim(x_i, q) = (x_i . q) / (||x_i|| * ||q||) = x_i . q
            </div>
            <p>
              Both photograph embeddings (x_i in R^512) and natural language brief queries (q in R^512) are projected into
              OpenCLIP's shared unit hypersphere (||x_i|| = 1, ||q|| = 1). The dot product directly computes the cosine of the angle
              between them, measuring semantic conceptual relevance.
            </p>
          </div>

          {/* Section 2: Objective Technical Quality Scoring */}
          <div className="p-5 rounded-2xl bg-black/40 border border-white/5 space-y-2.5">
            <div className="flex items-center gap-2 text-white font-bold text-base">
              <span className="w-2.5 h-2.5 rounded-full bg-[#c297ff]" />
              2. Objective Technical Quality Normalization
            </div>
            <div className="font-mono bg-[#090b10] p-3.5 rounded-xl border border-white/10 text-[#c297ff] text-sm">
              tech(x_i) = 0.60 * norm(Var(Laplacian(I_i))) + 0.40 * norm(Std(Luminance(I_i)))
            </div>
            <p>
              Unlike generative LLMs that invent subjective claims, PRISM measures sharpness deterministically via the variance of
              the 2D Laplacian convolution kernel over the pixel grid (detecting crisp focus edges) and dynamic range via the standard
              deviation of luminance across the collection.
            </p>
          </div>

          {/* Section 3: Convex Score Combination */}
          <div className="p-5 rounded-2xl bg-black/40 border border-white/5 space-y-2.5">
            <div className="flex items-center gap-2 text-white font-bold text-base">
              <span className="w-2.5 h-2.5 rounded-full bg-[#3fb950]" />
              3. Blended Base Scoring &amp; Taste Shift
            </div>
            <div className="font-mono bg-[#090b10] p-3.5 rounded-xl border border-white/10 text-[#3fb950] text-sm">
              S_i = (0.80 - w_t) * norm(sim_i) + 0.20 * norm(tech_i) + w_t * norm(x_i . w_taste)
            </div>
            <p>
              Linear convex combination guaranteeing that pure prompt relevance drives 65% to 80% of candidate ranking, technical
              sharpness guarantees 20% baseline quality, and your learned personal taste vector (w_taste) contributes up to 15% (w_t = 0.15).
            </p>
          </div>

          {/* Section 4: Maximal Marginal Relevance (MMR) */}
          <div className="p-5 rounded-2xl bg-black/40 border border-white/5 space-y-2.5">
            <div className="flex items-center gap-2 text-white font-bold text-base">
              <span className="w-2.5 h-2.5 rounded-full bg-[#72b0ff]" />
              4. Submodular Diversity Optimization (MMR)
            </div>
            <div className="font-mono bg-[#090b10] p-3.5 rounded-xl border border-white/10 text-[#72b0ff] text-sm">
              i* = argmax_{'{i in Remaining}'} [ lambda * S_i - (1 - lambda) * max_{'{j in Selected}'} (x_i . x_j) ]
            </div>
            <p>
              Carbonell &amp; Goldstein's (1998) Maximal Marginal Relevance balances candidate utility (S_i) against inter-photo visual
              redundancy. When lambda = 0.78, photos that are nearly identical to already chosen shots receive a heavy penalty, eliminating
              repetitive duplicates.
            </p>
          </div>

          {/* Section 5: Preference Learning (Margin Ranking Loss) */}
          <div className="p-5 rounded-2xl bg-black/40 border border-white/5 space-y-2.5">
            <div className="flex items-center gap-2 text-white font-bold text-base">
              <span className="w-2.5 h-2.5 rounded-full bg-[#c297ff]" />
              5. Personal Taste Vector Optimization (Bradley-Terry / Margin Rank)
            </div>
            <div className="font-mono bg-[#090b10] p-3.5 rounded-xl border border-white/10 text-[#c297ff] text-sm">
              L(w) = (1 / (|Pos| * |Neg|)) * sum_{'{i in Pos, j in Neg}'} max(0, margin - (x_i . w - x_j . w)) + (alpha / 2) * ||w||_2^2
            </div>
            <p>
              When you click Accept (+1) or Reject (-1), PRISM constructs pairwise ranking inequalities. Adam optimizer minimizes
              the hinge loss ensuring every accepted photograph scores higher than rejected ones by at least margin = 0.5 with L2 regularization.
            </p>
          </div>

          {/* Section 6: WiSE-FT Weight Ensembling & Temperature Calibration */}
          <div className="p-5 rounded-2xl bg-black/40 border border-white/5 space-y-2.5">
            <div className="flex items-center gap-2 text-white font-bold text-base">
              <span className="w-2.5 h-2.5 rounded-full bg-[#3fb950]" />
              6. WiSE-FT Ensembling &amp; Temperature Calibration (Architecture D &amp; E)
            </div>
            <div className="font-mono bg-[#090b10] p-3.5 rounded-xl border border-white/10 text-[#3fb950] text-sm">
              theta_WiSE = (1 - alpha) * theta_zero + alpha * theta_probe
              <br />
              p_k = exp(z_k / T) / sum_j exp(z_j / T)
            </div>
            <p>
              Mitchell et al.'s Weight-Space Ensembling linearly interpolates zero-shot prompt projection weights with trained linear probe
              weights. Post-hoc Platt temperature scaling (T = 0.66) aligns unnormalized logits with empirical accuracy, allowing PRISM's
              agents to reliably abstain when confidence falls below margin &lt; 0.10.
            </p>
          </div>
        </div>

        {/* Modal Footer */}
        <div className="p-5 border-t border-white/10 bg-[#11151e]/80 flex justify-between items-center text-sm">
          <span className="text-[#8b9bb4]">Local Execution: OpenCLIP ViT-B-32 + CLAP on Apple Silicon</span>
          <button
            onClick={onClose}
            className="px-4 py-2 rounded-xl bg-white/10 hover:bg-white/15 text-white font-semibold transition-colors cursor-pointer"
          >
            Close Formula Guide
          </button>
        </div>
      </div>
    </div>
  );
}
