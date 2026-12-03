# PRISM Agents & Engineering Best Practices

This document defines the architectural principles, agent responsibilities, and engineering best practices for working on and extending PRISM Studio.

---

## 1. Core Epistemic & Engineering Principles

1. **Multimodal Model Stack (VLMs, Audio-Language Models & Decision Heads — Not Just an LLM):**
   * **Vision-Language Model (VLM):** `OpenCLIP ViT-B-32` encodes both photographs and text briefs into a shared 512-dimensional embedding space.
   * **Audio-Language Model:** `CLAP` (`laion/clap-htsat-unfused`) encodes audio waveforms for acoustic mood tagging and cross-modal moodboarding.
   * **Lightweight Decision Heads:** `WiSE-FT ResidualDecisionEngine` and `Laya` (`vegaml` / ModernBERT) output calibrated probabilities with abstention instead of fragile LLM JSON generation.
   * **Deterministic Analyzers:** Pure OpenCV/NumPy/PIL/Wave math for resolution, sharpness, luminance, warmth, and audio energy.

2. **Strict Separation of Objective vs. Subjective Signals:**
   * **Objective Analyzers** compute deterministic, reproducible measurements directly from raw bytes (e.g., aspect ratio, EXIF dimensions, Laplacian focus sharpness, luminance mean, contrast std, audio peak amplitude, RMS energy, sample rate). These never use LLM guesswork.
   * **Subjective Specialists** emit calibrated probability distributions over semantic/aesthetic concepts (e.g., `cinematic_melancholic`, `warm_golden`, `moody_low_light`). Subjective claims must always carry confidence scores and an explicit `abstain` flag when the margin between top candidates is below threshold (`margin < 0.10`).

2. **No Emojis Anywhere:**
   * Never use emojis in source code, comments, UI components, markdown documentation, or API responses. Use crisp typography, color-coded badges, and Lucide vector icons in the UI.

3. **Python Environment Management with `uv`:**
   * Always use `uv` (`uv run --no-sync ...`) for running Python scripts, servers, and test suites. Never invoke `python -m` directly.

4. **Two-Folder Separation (`frontend/` and `backend/`):**
   * `frontend/`: React + Vite + Tailwind CSS application (`frontend/src/`), compiled to `frontend/dist/`.
   * `backend/`: FastAPI server entry point (`backend/main.py`) wrapping `prism.studio.api:app` with static serving and CORS.
   * `prism/`: Core domain engine (`perception/`, `decision/`, `agents/`, `aggregator/`, `memory/`, `orchestrator/`, `evaluation/`).

---

## 2. Multi-Agent Roster & Responsibilities

| Agent / Module | Role (EL16) | Modality | Responsibility |
| :--- | :--- | :--- | :--- |
| `ObjectiveAnalyzer` | Tech Inspector | Image | Deterministic resolution, orientation, brightness, warmth, Laplacian sharpness, and contrast. |
| `CompositionSpecialist` | Framing Director | Image | Evaluates aspect ratio, framing classification (portrait/landscape/square), and focus crispness. |
| `LightingSpecialist` | Lighting Geek | Image | Classifies exposure (`low-key`, `balanced`, `high-key`), color tone, and dynamic contrast. |
| `SubjectSpecialist` | Subject Scout | Image | Zero-shot + calibrated residual classification across subject categories (`nature`, `people`, `cities`, `animals`, `abstract`). |
| `MoodSpecialist` | Vibe Checker | Image | Calibrated aesthetic/mood probability distribution with explicit abstention on ambiguous shots. |
| `VisualArtDirector` | Creative Director | Image | Synthesizes all specialist opinions into a grounded narrative receipt without inventing unverified facts. |
| `ClapAudioEmbedder` | Sound Producer | Audio | Encodes WAV/MP3/FLAC audio via CLAP and predicts acoustic mood tags for cross-modal moodboard alignment. |
| `HarnessOrchestrator` | Pipeline Guard | System | Executes the deterministic state machine (`Plan -> Late Checks -> Execute -> Verify -> Recover -> Remember`). |

---

## 3. Decision & Ranking Contracts

1. **WiSE-FT Residual Decision Heads (`prism/decision/residual_engine.py`):**
   * Never replace zero-shot anchors outright with small linear probes (which causes catastrophic forgetting on out-of-distribution inputs).
   * Always blend zero-shot projection weights with learned residual deltas (`W_comb = W_zs + W_delta`) and apply post-hoc Platt temperature scaling (`T`).

2. **Uncapped Confidence-Tiered Curation (`prism/aggregator/ranker.py`):**
   * When `top_k` is omitted (`None`), rank all candidates using submodular Maximal Marginal Relevance (MMR) to prevent visually redundant duplicates.
   * Partition results cleanly in the UI:
     * **Verified Matches:** `final_score >= 0.80`
     * **Potential Matches:** `final_score < 0.80`

3. **Versioned Preference Learning (`prism/memory/preferences.py`):**
   * User `accept` and `reject` events are stored immutably in SQLite (`data/prism.db`).
   * Training runs optimize an L2-regularized pairwise margin ranking vector (`margin = 0.5`) and create a new versioned snapshot, supporting instant rollback to any prior version.

---

## 4. Development & Verification Checklist

Before committing or pushing changes:

1. **Rebuild Frontend (if `frontend/src/` changed):**
   ```bash
   make build_frontend
   ```
2. **Run Full Automated Test Suite:**
   ```bash
   make test
   ```
   Verifies `tests/test_mvp_smoke.py` and `tests/test_phases_3_to_6.py` (ingestion, specialist tagging, Phase 3 benchmarks, Phase 5 preference training, Phase 6 audio inspection, and FastAPI routes).
3. **Launch Both Services Together:**
   ```bash
   make start_app
   ```
   Starts the FastAPI backend on `http://127.0.0.1:8000` and Vite dev server on `http://localhost:5173`.
